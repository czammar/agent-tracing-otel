"""LangGraph agent with search, calculator, and judge tools."""

import os
from typing import Annotated, TypedDict

from langchain_core.messages import SystemMessage
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

from costs import cost_breakdown
from otel_setup import setup_tracing
from tools import TOOLS

tracer = setup_tracing()

SYSTEM_PROMPT = (
    "Eres un agente que responde preguntas sobre un documento público. "
    "Busca primero con search_document, usa calculator para cualquier "
    "operación aritmética y antes de responder pasa tu borrador por "
    "judge_answer con la evidencia que encontraste. Si el documento no "
    "tiene la respuesta, dilo claramente y no inventes cifras."
)

MODEL_ID = "openai/gpt-oss-120b"


class AgentState(TypedDict):
    """Graph state: the conversation messages."""

    messages: Annotated[list, add_messages]


def build_model():
    """Create the Groq chat model with tools bound.

    Returns:
        Chat model ready for tool calling.

    Raises:
        RuntimeError: If GROQ_API_KEY is not set.
    """
    if not os.getenv("GROQ_API_KEY"):
        raise RuntimeError("Falta GROQ_API_KEY en el entorno")
    from langchain_openai import ChatOpenAI

    model = ChatOpenAI(
        model=MODEL_ID,
        base_url="https://api.groq.com/openai/v1",
        api_key=os.environ["GROQ_API_KEY"],
        temperature=0,
    )
    return model.bind_tools(TOOLS)


def build_graph(model=None):
    """Build and compile the agent graph.

    Args:
        model: Optional chat model with tools bound; defaults to Groq.

    Returns:
        Compiled LangGraph runnable.
    """
    model = model or build_model()

    def call_model(state: AgentState) -> dict:
        """Invoke the model on the current messages.

        Args:
            state: Current graph state.

        Returns:
            State update with the model response.
        """
        messages = [SystemMessage(SYSTEM_PROMPT), *state["messages"]]
        with tracer.start_as_current_span("chat " + MODEL_ID) as span:
            span.set_attribute("gen_ai.system", "groq")
            span.set_attribute("gen_ai.request.model", MODEL_ID)
            span.set_attribute("gen_ai.operation.name", "chat")
            response = model.invoke(messages)
            usage = getattr(response, "usage_metadata", None) or {}
            span.set_attribute("gen_ai.usage.input_tokens",
                               usage.get("input_tokens", 0))
            span.set_attribute("gen_ai.usage.output_tokens",
                               usage.get("output_tokens", 0))
            breakdown = cost_breakdown(usage.get("input_tokens", 0),
                                       usage.get("output_tokens", 0))
            span.set_attribute("gen_ai.usage.total_tokens",
                               breakdown["total_tokens"])
            span.set_attribute("cost.input_usd",
                               breakdown["cost_input_usd"])
            span.set_attribute("cost.output_usd",
                               breakdown["cost_output_usd"])
            span.set_attribute("cost.total_usd",
                               breakdown["cost_total_usd"])
            span.set_attribute("cost.usd_list_price",
                               breakdown["cost_total_usd"])
            if getattr(response, "tool_calls", None):
                span.set_attribute(
                    "gen_ai.tool_calls",
                    ",".join(tc["name"] for tc in response.tool_calls))
            return {"messages": [response]}

    graph = StateGraph(AgentState)
    graph.add_node("agent", call_model)
    tool_node = ToolNode(TOOLS)

    def call_tools(state: AgentState) -> dict:
        """Run requested tools inside a span per tool.

        Args:
            state: Current graph state.

        Returns:
            State update with tool results.
        """
        last = state["messages"][-1]
        names = [tc["name"] for tc in getattr(last, "tool_calls", [])]
        with tracer.start_as_current_span("tools " + ",".join(names)) as span:
            span.set_attribute("gen_ai.tool.names", ",".join(names))
            return tool_node.invoke(state)

    graph.add_node("tools", call_tools)
    graph.set_entry_point("agent")
    graph.add_conditional_edges("agent", tools_condition, {"tools": "tools", END: END})
    graph.add_edge("tools", "agent")
    return graph.compile()
