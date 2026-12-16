"""Tools for the agent: RAG document search, calculator, and judge."""

import ast
import operator
import re

from langchain_core.tools import tool

_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
}


def _eval(node):
    """Evaluate an arithmetic AST node safely. Args: node. Returns: float."""
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.left), _eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand))
    raise ValueError(f"Unsupported expression: {ast.dump(node)}")


@tool
def search_document(query: str) -> str:
    """Search the public document with local RAG (embeddings, top chunks).

    Args:
        query: Natural-language question or keywords.

    Returns:
        Top retrieved chunks with similarity scores, or a not-found
        message when every score is too low to trust.
    """
    import json

    from costs import EMBEDDING_REFERENCE_MODEL, cost_breakdown, estimate_tokens
    from otel_setup import setup_tracing
    from rag import EMBEDDING_MODEL, retrieve

    tracer = setup_tracing()
    with tracer.start_as_current_span("retrieval search_document") as span:
        span.set_attribute("rag.embedding_model", EMBEDDING_MODEL)
        span.set_attribute("rag.query", query)
        query_tokens = estimate_tokens(query)
        span.set_attribute("rag.embedding_query_chars", len(query))
        span.set_attribute("rag.embedding_tokens", query_tokens)
        span.set_attribute("cost.embedding_reference_model",
                           EMBEDDING_REFERENCE_MODEL)
        span.set_attribute(
            "cost.embedding_usd",
            cost_breakdown(0, 0, query_tokens)["cost_embedding_usd"])
        hits = retrieve(query, top_k=5)
        span.set_attribute("rag.top_k", len(hits))
        span.set_attribute("rag.scores", json.dumps([h["score"] for h in hits]))
        span.set_attribute("rag.chunks", json.dumps(
            [h["chunk"] for h in hits], ensure_ascii=False))
        if not hits or hits[0]["score"] < 0.10:
            span.set_attribute("rag.found", False)
            return "No se encontró información sobre eso en el documento."
        span.set_attribute("rag.found", True)
        return "\n".join(f"[{h['score']:.2f}] {h['chunk']}" for h in hits)


@tool
def calculator(expression: str) -> str:
    """Evaluate an arithmetic expression, e.g. "1860 * 410".

    Args:
        expression: Arithmetic with + - * / ** and parentheses.

    Returns:
        The numeric result as text, or an error message.
    """
    try:
        return str(_eval(ast.parse(expression, mode="eval").body))
    except Exception as exc:  # noqa: BLE001 - tool must report, not crash
        return f"Error de cálculo: {exc}"


@tool
def judge_answer(answer: str, evidence: str) -> str:
    """Check that every number in the answer appears in the evidence.

    Args:
        answer: Draft answer to review.
        evidence: Text retrieved from the document or calculator output.

    Returns:
        "APROBADA" or a list of numbers in the answer missing from evidence.
    """
    def numbers(text):
        """Extract normalized numbers. Args: text. Returns: set of floats."""
        return {float(n.replace(",", "")) for n in re.findall(r"\d[\d,]*\.?\d*", text)}

    missing = numbers(answer) - numbers(evidence)
    if missing:
        return f"RECHAZADA: cifras sin respaldo en la evidencia: {sorted(missing)}"
    return "APROBADA: todas las cifras aparecen en la evidencia."


TOOLS = [search_document, calculator, judge_answer]
