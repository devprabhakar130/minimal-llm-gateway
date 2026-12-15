from __future__ import annotations

from dataclasses import dataclass

MICRO_INR_PER_INR = 1_000_000


@dataclass(frozen=True)
class ModelRateUSD:
    input_per_1m: float
    output_per_1m: float


# Published USD prices per 1M tokens. Unlisted models fall back to a
# conservative default so the gateway never silently bills ₹0.
MODEL_PRICING_USD: dict[str, ModelRateUSD] = {
    # Groq
    "llama-3.1-8b-instant": ModelRateUSD(0.05, 0.08),
    "llama-3.3-70b-versatile": ModelRateUSD(0.59, 0.79),
    "mixtral-8x7b-32768": ModelRateUSD(0.24, 0.24),
    # OpenAI
    "gpt-4o-mini": ModelRateUSD(0.15, 0.60),
    "gpt-4o": ModelRateUSD(2.50, 10.00),
    "gpt-4.1-mini": ModelRateUSD(0.40, 1.60),
    # Google Gemini (OpenAI-compat endpoint)
    "gemini-2.0-flash": ModelRateUSD(0.10, 0.40),
    "gemini-2.0-flash-lite": ModelRateUSD(0.075, 0.30),
    "gemini-1.5-flash": ModelRateUSD(0.075, 0.30),
    # OpenRouter prefixed aliases
    "openai/gpt-4o-mini": ModelRateUSD(0.15, 0.60),
    "google/gemini-2.0-flash-001": ModelRateUSD(0.10, 0.40),
    "meta-llama/llama-3.1-8b-instruct": ModelRateUSD(0.05, 0.08),
    # Local / Mock (synthetic non-zero rate for mock so budget caps are testable)
    "mock-fallback-v1": ModelRateUSD(0.10, 0.30),
    "ollama-local": ModelRateUSD(0.01, 0.01),
}

DEFAULT_MODEL_RATE_USD = ModelRateUSD(input_per_1m=1.00, output_per_1m=3.00)


def inr_to_micro_inr(amount_inr: float) -> int:
    return int(round(amount_inr * MICRO_INR_PER_INR))


def micro_inr_to_inr(amount_micro_inr: int) -> float:
    return round(amount_micro_inr / MICRO_INR_PER_INR, 6)


def get_model_rate(model: str) -> ModelRateUSD:
    return MODEL_PRICING_USD.get(model, DEFAULT_MODEL_RATE_USD)


def calculate_cost_micro_inr(
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
    usd_to_inr: float = 85.0,
) -> int:
    rate = get_model_rate(model)
    cost_usd = (prompt_tokens * rate.input_per_1m + completion_tokens * rate.output_per_1m) / 1_000_000.0
    cost_inr = cost_usd * usd_to_inr
    return max(0, int(round(cost_inr * MICRO_INR_PER_INR)))


def estimate_prompt_tokens(messages: list[dict[str, str]]) -> int:
    total_chars = sum(len(m.get("content", "")) + len(m.get("role", "")) for m in messages)
    return max(1, (total_chars // 4) + 16)


def estimate_reservation_micro_inr(
    model: str,
    messages: list[dict[str, str]],
    max_tokens: int | None,
    default_max_tokens: int = 512,
    usd_to_inr: float = 85.0,
) -> int:
    est_prompt = estimate_prompt_tokens(messages)
    est_completion = max_tokens if max_tokens is not None else default_max_tokens
    estimated = calculate_cost_micro_inr(model, est_prompt, est_completion, usd_to_inr)
    return max(1, estimated)
