"""Smoke test without API keys: tools, graph compile, MLflow fake run."""

import mlflow
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, HumanMessage

from agent import build_graph
from costs import estimate_cost_usd
from tools import calculator, judge_answer, search_document


def check_tools() -> None:
    """Verify the three tools return sane results."""
    assert "1,860" in search_document.invoke({"query": "paneles 2025"})
    assert calculator.invoke({"expression": "1860 * 410"}) == "762600.0"
    ok = judge_answer.invoke({"answer": "Fueron 1,860 paneles",
                              "evidence": "instaló 1,860 paneles en 2025"})
    assert ok.startswith("APROBADA"), ok
    bad = judge_answer.invoke({"answer": "Fueron 9,999 paneles",
                               "evidence": "instaló 1,860 paneles en 2025"})
    assert bad.startswith("RECHAZADA"), bad
    print("herramientas ok")


def check_graph_and_mlflow() -> None:
    """Compile the graph with a fake model and log one MLflow run."""
    fake = FakeMessagesListChatModel(responses=[
        AIMessage(content="", tool_calls=[{
            "name": "search_document", "args": {"query": "paneles 2025"},
            "id": "call-1", "type": "tool_call"}]),
        AIMessage(content="La cooperativa instaló 1,860 paneles en 2025."),
    ])
    graph = build_graph(model=fake)
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("agent-tracing-smoke")
    with mlflow.start_run(run_name="smoke-fake-model"):
        result = graph.invoke(
            {"messages": [HumanMessage("¿Cuántos paneles en 2025?")]},
            config={"recursion_limit": 10})
        answer = result["messages"][-1].content
        assert "1,860" in answer, answer
        mlflow.log_param("model", "fake")
        mlflow.log_metric("cost_usd_list_price", estimate_cost_usd(1000, 200))
        mlflow.log_text(answer, "answer.txt")
    print("grafo compila, corrida falsa ok, MLflow registró la corrida")


def main() -> None:
    """Run all smoke checks."""
    check_tools()
    check_graph_and_mlflow()
    print("smoke test completo")


if __name__ == "__main__":
    main()
