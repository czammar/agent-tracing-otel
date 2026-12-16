"""Deterministic fake chat model for simulated runs without API keys.

It scripts tool calls generically over the FEMSA 2024 report: search
first, calculate when the question carries explicit operands, judge
the draft, then answer from the retrieved evidence. It reports
plausible token usage so traces, costs, and both backends can be
exercised offline. It is a pipeline stand-in, not a quality model.
"""

import re

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

TRICK_MARKERS = ("2026", "2027", "2030", "chiapas", "salario mensual",
                 "abrió femsa en 2025", "abrio femsa en 2025")
CALC_MARKERS = ("suman", "sumando", "por cuánto", "porcentaje aproximado",
                "fuera de méxico", "fuera de mexico")


def _usage(text: str) -> dict:
    """Fake token usage from text length. Args: text. Returns: usage dict."""
    return {"input_tokens": max(400, len(text) // 3),
            "output_tokens": 80,
            "total_tokens": max(480, len(text) // 3 + 80)}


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
            msg = self._tool_call("search_document", {"query": question},
                                  question)
        elif self._needs_calculator(question) and "calculator" not in names:
            msg = self._tool_call(
                "calculator",
                {"expression": self._expression(question)}, question)
        elif "judge_answer" not in names:
            evidence = "\n".join(m.content for m in tool_results)
            msg = self._tool_call(
                "judge_answer",
                {"answer": self._draft(question, evidence),
                 "evidence": evidence}, question)
        else:
            evidence = "\n".join(m.content for m in tool_results[:-1])
            msg = AIMessage(content=self._draft(question, evidence),
                            usage_metadata=_usage(question + evidence))
        return ChatResult(generations=[ChatGeneration(message=msg)])

    def _tool_call(self, name, args, question):
        """Build a tool-call message. Returns: AIMessage."""
        return AIMessage(
            content="",
            tool_calls=[{"name": name, "args": args,
                         "id": f"call-{name}", "type": "tool_call"}],
            usage_metadata=_usage(question))

    def _needs_calculator(self, question):
        """Whether the question asks for arithmetic. Returns: bool."""
        lowered = question.lower()
        return any(marker in lowered for marker in CALC_MARKERS)

    def _expression(self, question):
        """Build arithmetic from operands written in the question.

        Args:
            question: Question text with explicit operands.

        Returns:
            Arithmetic expression string for the calculator tool.
        """
        numbers = [float(n.replace(",", "")) for n in
                   re.findall(r"\d[\d,]*\.?\d*", question)]
        numbers = [n for n in numbers if n not in (2024.0, 2025.0)]
        lowered = question.lower()
        if "porcentaje" in lowered and len(numbers) >= 2:
            return f"{numbers[1]} / {numbers[0]} * 100"
        if any(w in lowered for w in ("por cuánto", "fuera de")) \
                and len(numbers) >= 2:
            return f"{numbers[0]} - {numbers[1]}"
        return " + ".join(str(n) for n in numbers) or "0"

    def _draft(self, question, evidence):
        """Draft an answer from evidence. Returns: str."""
        lowered = question.lower()
        if "no se encontró" in evidence or any(
                marker in lowered for marker in TRICK_MARKERS):
            return ("El documento no tiene esa información, así que no "
                    "puedo responderla sin inventar.")
        calc = re.findall(r"^-?\d+\.?\d*$", evidence, flags=re.MULTILINE)
        if calc and self._needs_calculator(question):
            value = float(calc[-1])
            shown = f"{value:,.1f}" if value != int(value) else f"{int(value):,}"
            return f"Según el informe y el cálculo, el resultado es {shown}."
        chunks = [re.sub(r"^\[[\d.]+\]\s*", "", line)
                  for line in evidence.splitlines() if line.strip()]
        return "Según el informe: " + " ".join(chunks)[:1800]
