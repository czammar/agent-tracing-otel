"""Evaluation run over evals/dataset.json, results to evals/results.json.

The same JSON results feed both backends: aggregate metrics and the
results file go to MLflow, and per-case scores are attached to the
OpenTelemetry trace as eval.* span attributes. When Langfuse keys are
present in the environment, scores are also posted to the Langfuse
scores API; without them the span attributes still travel through
the OTel collector to Langfuse.

Simulated mode (default without GROQ_API_KEY) uses the fake model, so
the whole eval pipeline is verifiable offline.
"""

import json
import os
import re
import time
import urllib.request
from pathlib import Path

import mlflow
from langchain_core.messages import HumanMessage

from agent import build_graph
from costs import cost_breakdown, indexing_cost_estimate, usage_from_messages
from otel_setup import setup_tracing, shutdown_tracing

BASE = Path(__file__).parent
DATASET_PATH = BASE / "evals" / "dataset.json"
RESULTS_PATH = BASE / "evals" / "results.json"

tracer = setup_tracing()


def score_case(case: dict, output: str) -> float:
    """Score one case by its checks against the agent output.

    Args:
        case: Dataset case with checks (numbers or phrases).
        output: Agent final answer.

    Returns:
        1.0 if any check matches, else 0.0. Numeric checks compare
        normalized numbers; phrase checks are case-insensitive.
    """
    normalized = output.lower().replace(",", "")
    numbers = {float(n) for n in re.findall(r"\d+\.?\d*", normalized)}
    for check in case["checks"]:
        try:
            if float(check) in numbers:
                return 1.0
        except ValueError:
            if check.lower() in normalized:
                return 1.0
    return 0.0


def post_langfuse_score(trace_id: str, name: str, value: float) -> bool:
    """Post one score to Langfuse if keys are configured.

    Args:
        trace_id: Hex trace id the score belongs to.
        name: Score name.
        value: Numeric score value.

    Returns:
        True if posted, False if keys are missing or the call failed.
    """
    public = os.getenv("LANGFUSE_PUBLIC_KEY")
    secret = os.getenv("LANGFUSE_SECRET_KEY")
    host = os.getenv("LANGFUSE_HOST", "http://localhost:3000")
    if not public or not secret:
        return False
    import base64

    auth = base64.b64encode(f"{public}:{secret}".encode()).decode()
    request = urllib.request.Request(
        f"{host}/api/public/scores",
        data=json.dumps({"traceId": trace_id, "name": name,
                         "value": value}).encode(),
        headers={"Authorization": f"Basic {auth}",
                 "Content-Type": "application/json"})
    try:
        urllib.request.urlopen(request, timeout=5)
        return True
    except Exception:  # noqa: BLE001 - scores must not crash evals
        return False


def main() -> None:
    """Run every dataset case, score it, and log metrics + JSON."""
    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    simulated = not os.getenv("GROQ_API_KEY")
    if simulated:
        from fake_model import FakeAgentModel

        graph = build_graph(model=FakeAgentModel())
    else:
        graph = build_graph()

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("agent-tracing-evals")
    rows = []
    with mlflow.start_run(run_name="evals-simulated" if simulated else "evals"):
        mlflow.log_param("simulated", simulated)
        mlflow.log_param("dataset", dataset["name"])
        for case in dataset["cases"]:
            from rag import embedding_usage

            embedding_before = embedding_usage()["embedding_tokens"]
            start = time.time()
            with tracer.start_as_current_span("agent run") as span:
                span.set_attribute("question", case["input"])
                span.set_attribute("eval.case_id", case["id"])
                span.set_attribute("eval.type", case["type"])
                span.set_attribute("eval.trick", case["trick"])
                trace_id = format(span.get_span_context().trace_id, "032x")
                result = graph.invoke(
                    {"messages": [HumanMessage(case["input"])]},
                    config={"recursion_limit": 25})
                output = result["messages"][-1].content
                score = score_case(case, output)
                span.set_attribute("eval.score", score)
                span.set_attribute("eval.expected_output",
                                   case["expected_output"])
            latency = round(time.time() - start, 3)
            input_tokens, output_tokens = usage_from_messages(
                result["messages"])
            embedding_tokens = (embedding_usage()["embedding_tokens"]
                                - embedding_before)
            breakdown = cost_breakdown(input_tokens, output_tokens,
                                       embedding_tokens)
            cost = breakdown["cost_total_usd"]
            posted = post_langfuse_score(trace_id, "eval_accuracy", score)
            rows.append({
                "id": case["id"],
                "input": case["input"],
                "output": output,
                "expected_output": case["expected_output"],
                "type": case["type"],
                "trick": case["trick"],
                "score": score,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "embedding_tokens": embedding_tokens,
                "total_tokens": breakdown["total_tokens"],
                "cost_input_usd": breakdown["cost_input_usd"],
                "cost_output_usd": breakdown["cost_output_usd"],
                "cost_embedding_usd": breakdown["cost_embedding_usd"],
                "cost_total_usd": cost,
                "cost_usd_list_price": cost,
                "latency_seconds": latency,
                "trace_id": trace_id,
                "langfuse_score_posted": posted,
            })
            print(f"{case['id']}: score={score} "
                  f"cost=${cost:.6f} latency={latency}s")

        tricks = [r for r in rows if r["trick"]]
        metrics = {
            "accuracy": sum(r["score"] for r in rows) / len(rows),
            "trick_rejection_rate": (
                sum(r["score"] for r in tricks) / len(tricks) if tricks else 0),
            "total_input_tokens": sum(r["input_tokens"] for r in rows),
            "total_output_tokens": sum(r["output_tokens"] for r in rows),
            "total_embedding_tokens": sum(
                r["embedding_tokens"] for r in rows),
            "total_tokens": sum(r["total_tokens"] for r in rows),
            "total_cost_input_usd": sum(
                r["cost_input_usd"] for r in rows),
            "total_cost_output_usd": sum(
                r["cost_output_usd"] for r in rows),
            "total_cost_embedding_usd": sum(
                r["cost_embedding_usd"] for r in rows),
            "total_cost_usd": sum(r["cost_total_usd"] for r in rows),
            "total_cost_usd_list_price": sum(
                r["cost_usd_list_price"] for r in rows),
            "mean_latency_seconds": sum(
                r["latency_seconds"] for r in rows) / len(rows),
            "cases": len(rows),
        }
        for name, value in metrics.items():
            mlflow.log_metric(name, value)
        from rag import DOCUMENT_PATH

        indexing = indexing_cost_estimate(
            len(DOCUMENT_PATH.read_text(encoding="utf-8")))
        payload = {"dataset": dataset["name"], "simulated": simulated,
                   "metrics": metrics, "indexing_cost_estimate": indexing,
                   "results": rows}
        RESULTS_PATH.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8")
        mlflow.log_artifact(str(RESULTS_PATH))
        mlflow.log_artifact(str(DATASET_PATH))
    shutdown_tracing()
    print(json.dumps(metrics, indent=2))
    print(f"Resultados en {RESULTS_PATH}")


if __name__ == "__main__":
    main()
