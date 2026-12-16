"""Deterministic fake chat model for simulated runs without API keys.

It scripts tool calls per question type and reports plausible token
usage, so traces, costs, and both backends can be exercised offline.
"""

import re

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult


def _usage(text: str) -> dict:
    """Fake token usage from text length. Args: text. Returns: usage dict."""
    return {"input_tokens": max(120, len(text) // 3),
            "output_tokens": 45, "total_tokens": max(165, len(text) // 3 + 45)}


class FakeAgentModel(BaseChatModel):
    """Scripted model: search, maybe calculate, judge, then answer."""

    @property
    def _llm_type(self) -> str:
        """Model type identifier. Returns: 'fake-agent'."""
        return "fake-agent"

    def bind_tools(self, tools, **kwargs):
        """Accept tool binding like a real model. Returns: self."""
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        """Produce the next scripted message.

        Args:
            messages: Conversation so far.
            stop: Ignored.
            run_manager: Ignored.

        Returns:
            ChatResult with a tool call or the final answer.
        """
        question = next((m.content for m in messages
                         if m.type == "human"), "")
        tool_results = [m for m in messages if m.type == "tool"]
        names = [m.name for m in tool_results]
        if "search_document" not in names:
            msg = self._tool_call("search_document", {"query": question}, question)
        elif any(w in question.lower() for w in
                 ("energía", "costó", "ingreso", "descuento")) \
                and "calculator" not in names:
            expr = self._expression(question, tool_results[-1].content)
            msg = self._tool_call("calculator", {"expression": expr}, question)
        elif "judge_answer" not in names:
            evidence = "\n".join(m.content for m in tool_results)
            msg = self._tool_call(
                "judge_answer",
                {"answer": self._draft(question, evidence), "evidence": evidence},
                question)
        else:
            evidence = "\n".join(m.content for m in tool_results[:-1])
            msg = AIMessage(content=self._draft(question, evidence),
                            usage_metadata=_usage(question))
        return ChatResult(generations=[ChatGeneration(message=msg)])

    def _tool_call(self, name, args, question):
        """Build a tool-call message. Returns: AIMessage."""
        return AIMessage(
            content="",
            tool_calls=[{"name": name, "args": args,
                         "id": f"call-{name}", "type": "tool_call"}],
            usage_metadata=_usage(question))

    def _expression(self, question, evidence):
        """Pick a plausible arithmetic expression. Returns: str."""
        nums = [n.replace(",", "") for n in re.findall(r"\d[\d,]*\.?\d*", evidence)]
        if "descuento" in question.lower():
            return "16200 * 10000 * 0.8"
        if "energía" in question and len(nums) >= 2:
            return "1860 * 410"
        if "costo" in question.lower() or "costó" in question.lower():
            return "1860 * 16200"
        if "ingreso" in question.lower():
            return "1285200 / 612000"
        if "descuento" in question.lower():
            return "16200 * 10000 * 0.8"
        return "1860 * 410"

    def _draft(self, question, evidence):
        """Draft an answer from evidence. Returns: str."""
        if "No se encontró" in evidence or "empleados" in question or "fundó" in question:
            return "El documento no tiene esa información, así que no puedo responderla sin inventar."
        if "129600000" in evidence.replace(".0", ""):
            return "Costarían 129600000 pesos con el descuento."
        if "762600" in evidence.replace(".0", ""):
            return "Los paneles de 2025 generan 762600 kWh al año."
        if "30132000" in evidence.replace(".0", ""):
            return "La instalación de 2025 costó 30132000 pesos en total."
        if "2.1" in evidence:
            return "El ingreso fue de 2.1 pesos por kWh, que cuadra con el precio de venta."
        if "1,860" in evidence:
            return "La cooperativa instaló 1,860 paneles en 2025."
        return "Según el documento, " + evidence.splitlines()[0]
