"""Run all test questions, traced by Langfuse and MLflow, with cost report."""

import json
import time

import mlflow
from langchain_core.messages import HumanMessage

from agent import MODEL_ID, build_graph
from costs import estimate_cost_usd, usage_from_messages
from otel_setup import setup_tracing, shutdown_tracing
from questions import QUESTIONS

tracer = setup_tracing()


def run_question(graph, question: str, callbacks: list) -> dict:
    """Run one question and collect answer, tokens, cost, and latency.

    Args:
        graph: Compiled agent graph.
        question: User question in Spanish.
        callbacks: Tracing callbacks for this run.

    Returns:
        Result dict with answer, tokens, estimated cost, and seconds.
    """
    start = time.time()
    with tracer.start_as_current_span("agent run") as span:
        span.set_attribute("question", question)
        result = graph.invoke(
            {"messages": [HumanMessage(question)]},
            config={"callbacks": callbacks, "recursion_limit": 25},
        )
    input_tokens, output_tokens = usage_from_messages(result["messages"])
    return {
        "question": question,
        "answer": result["messages"][-1].content,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cost_usd_list_price": estimate_cost_usd(input_tokens, output_tokens),
        "seconds": round(time.time() - start, 2),
    }


def main() -> None:
    """Run the full experiment and write results.json."""
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("agent-tracing")
    callbacks = []
    graph = build_graph()
    results = []
    with mlflow.start_run(run_name="langgraph-agent-groq"):
        mlflow.log_param("model", MODEL_ID)
        mlflow.log_param("tracing", "opentelemetry->collector->langfuse+mlflow")
        for question in QUESTIONS:
            row = run_question(graph, question, callbacks)
            results.append(row)
            print(f"\nP: {row['question']}\nR: {row['answer']}")
            print(f"tokens {row['input_tokens']}+{row['output_tokens']} "
                  f"costo lista ${row['cost_usd_list_price']:.6f} "
                  f"({row['seconds']}s)")
        mlflow.log_metric("total_input_tokens", sum(r["input_tokens"] for r in results))
        mlflow.log_metric("total_output_tokens", sum(r["output_tokens"] for r in results))
        mlflow.log_metric("total_cost_usd_list_price",
                          sum(r["cost_usd_list_price"] for r in results))
        mlflow.log_dict({"results": results}, "results.json")
    with open("results.json", "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=2)
    shutdown_tracing()
    print("\nResultados en results.json; trazas en Langfuse y MLflow.")


if __name__ == "__main__":
    main()
