from dataclasses import dataclass

from dme.config import Price

TOKENS_PER_MTOK = 1_000_000


@dataclass(frozen=True)
class TokenUsage:
    # input_tokens includes cache-creation tokens: config has no cache-write price.
    input_tokens: int
    output_tokens: int
    cache_read_tokens: int


def cost_usd(usage: TokenUsage, price: Price) -> float:
    return (
        usage.input_tokens * price.input
        + usage.output_tokens * price.output
        + usage.cache_read_tokens * price.cache_read
    ) / TOKENS_PER_MTOK


def worst_case_cost_usd(request_bytes: int, max_tokens: int, price: Price) -> float:
    # A token is never shorter than one byte, so the byte length bounds the input token count.
    return (request_bytes * price.input + max_tokens * price.output) / TOKENS_PER_MTOK


def highest_price(prices: list[Price]) -> Price:
    return Price(
        input=max(price.input for price in prices),
        output=max(price.output for price in prices),
        cache_read=max(price.cache_read for price in prices),
    )
