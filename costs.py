"""Token accounting and list-price cost estimation, broken down by step.

LLM prices are Groq list prices for openai/gpt-oss-120b (USD per 1M
tokens, read from Groq's models page in December 2026), even though
the experiment runs on the free tier. Embeddings run locally with
model2vec at zero marginal cost; for comparability they are also
priced at the list price of a reference embedding model, OpenAI
text-embedding-3-small at $0.02 per 1M tokens (OpenAI pricing page,
verified December 2026). Embedding token counts are estimated as
characters / 4, the usual rough conversion.
"""

PRICE_INPUT_PER_M = 0.33
PRICE_OUTPUT_PER_M = 0.71
EMBEDDING_REFERENCE_MODEL = "openai/text-embedding-3-small"
PRICE_EMBEDDING_PER_M = 0.02
CHARS_PER_TOKEN = 4


def estimate_tokens(text: str) -> int:
    """Estimate token count from text length. Args: text. Returns: int."""
    return max(1, len(text) // CHARS_PER_TOKEN)


def cost_breakdown(input_tokens: int, output_tokens: int,
                   embedding_tokens: int = 0) -> dict:
    """Break list-price cost into input, output, embedding, and total.

    Args:
        input_tokens: LLM prompt tokens.
        output_tokens: LLM completion tokens.
        embedding_tokens: Tokens embedded for retrieval queries.

    Returns:
        Dict with token counts and USD costs per component.
    """
    input_cost = input_tokens * PRICE_INPUT_PER_M / 1_000_000
    output_cost = output_tokens * PRICE_OUTPUT_PER_M / 1_000_000
    embedding_cost = embedding_tokens * PRICE_EMBEDDING_PER_M / 1_000_000
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "embedding_tokens": embedding_tokens,
        "total_tokens": input_tokens + output_tokens + embedding_tokens,
        "cost_input_usd": input_cost,
        "cost_output_usd": output_cost,
        "cost_embedding_usd": embedding_cost,
        "cost_total_usd": input_cost + output_cost + embedding_cost,
    }


def estimate_cost_usd(input_tokens: int, output_tokens: int) -> float:
    """Estimate total LLM list-price cost in USD from token counts.

    Args:
        input_tokens: Prompt tokens across all model calls.
        output_tokens: Completion tokens across all model calls.

    Returns:
        Estimated cost in USD at list prices, even on the free tier.
    """
    return cost_breakdown(input_tokens, output_tokens)["cost_total_usd"]


def indexing_cost_estimate(document_chars: int) -> dict:
    """Estimate the one-time cost of embedding the whole document.

    Args:
        document_chars: Characters in the converted document.

    Returns:
        Dict with estimated tokens and reference-model cost in USD.
        Locally with model2vec the actual cost is zero.
    """
    tokens = document_chars // CHARS_PER_TOKEN
    return {"document_chars": document_chars,
            "estimated_tokens": tokens,
            "reference_model": EMBEDDING_REFERENCE_MODEL,
            "cost_usd": tokens * PRICE_EMBEDDING_PER_M / 1_000_000}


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
