"""Token accounting and list-price cost estimation."""

# Groq list prices for openai/gpt-oss-120b, USD per 1M tokens,
# read from Groq's models page in December 2026. Update before publishing.
PRICE_INPUT_PER_M = 0.33
PRICE_OUTPUT_PER_M = 0.71


def estimate_cost_usd(input_tokens: int, output_tokens: int) -> float:
    """Estimate list-price cost in USD from token counts.

    Args:
        input_tokens: Prompt tokens across all model calls.
        output_tokens: Completion tokens across all model calls.

    Returns:
        Estimated cost in USD at list prices, even on the free tier.
    """
    return (input_tokens * PRICE_INPUT_PER_M
            + output_tokens * PRICE_OUTPUT_PER_M) / 1_000_000


def usage_from_messages(messages) -> tuple[int, int]:
    """Sum token usage reported by the model across messages.

    Args:
        messages: LangChain messages from a finished run.

    Returns:
        Tuple (input_tokens, output_tokens).
    """
    input_tokens = output_tokens = 0
    for msg in messages:
        usage = getattr(msg, "usage_metadata", None) or {}
        input_tokens += usage.get("input_tokens", 0)
        output_tokens += usage.get("output_tokens", 0)
    return input_tokens, output_tokens
