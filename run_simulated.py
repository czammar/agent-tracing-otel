"""Simulated run: fake model, full OTel traces, no API key needed."""

import json
import time

import mlflow
from langchain_core.messages import HumanMessage

from agent import build_graph
from costs import estimate_cost_usd, usage_from_messages
from fake_model import FakeAgentModel
from otel_setup import setup_tracing, shutdown_tracing
from questions import QUESTIONS

tracer = setup_tracing()


def main() -> None:
    """Run all questions with the fake model and log metrics to MLflow."""
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("agent-tracing")
    graph = build_graph(model=FakeAgentModel())
    results = []
    with mlflow.start_run(run_name="simulated-fake-model"):
        mlflow.log_param("model", "fake-agent (simulated)")
        for question in QUESTIONS:
            start = time.time()
            with tracer.start_as_current_span("agent run") as span:
                span.set_attribute("question", question)
                span.set_attribute("simulated", True)
                result = graph.invoke(
                    {"messages": [HumanMessage(question)]},
                    config={"recursion_limit": 25})
            input_tokens, output_tokens = usage_from_messages(result["messages"])
            row = {
                "question": question,
                "answer": result["messages"][-1].content,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "cost_usd_list_price": estimate_cost_usd(input_tokens, output_tokens),
                "seconds": round(time.time() - start, 2),
            }
            results.append(row)
            print(f"\nP: {row['question']}\nR: {row['answer']}")
        mlflow.log_metric("total_cost_usd_list_price",
                          sum(r["cost_usd_list_price"] for r in results))
        mlflow.log_dict({"results": results}, "results-simulated.json")
    with open("results-simulated.json", "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=2)
    shutdown_tracing()
    print("\nTrazas en traces.jsonl y, si el collector está arriba, "
          "en Langfuse (:3000) y MLflow (:5000).")


if __name__ == "__main__":
    main()
