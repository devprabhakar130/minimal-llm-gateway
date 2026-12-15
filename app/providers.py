from __future__ import annotations

import asyncio
import random
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx

from app.config import ProviderName, Settings
from app.pricing import estimate_prompt_tokens


class ProviderError(Exception):
    def __init__(
        self,
        *,
        provider: str,
        message: str,
        status_code: int = 502,
        retryable: bool = False,
        allow_fallback: bool = True,
        is_timeout: bool = False,
    ) -> None:
        self.provider = provider
        self.message = message
        self.status_code = status_code
        self.retryable = retryable
        self.allow_fallback = allow_fallback
        self.is_timeout = is_timeout
        super().__init__(f"[{provider}] {message}")


class AllProvidersFailedError(Exception):
    def __init__(self, errors: list[ProviderError]) -> None:
        self.errors = errors
        self.is_timeout = all(e.is_timeout for e in errors) if errors else False
        summary = "; ".join(f"{e.provider}: {e.message}" for e in errors)
        super().__init__(f"All providers failed ({summary})")


@dataclass
class ProviderResult:
    provider: str
    resolved_model: str
    response_body: dict[str, Any]
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    fallback_used: bool = False
    attempts: int = 1


class ProviderAdapter(Protocol):
    name: str

    async def complete(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        max_tokens: int | None,
        temperature: float | None,
    ) -> ProviderResult: ...


class CircuitBreaker:
    """In-memory consecutive-failure circuit breaker per provider."""

    def __init__(self, failure_threshold: int = 3, cooldown_seconds: float = 30.0) -> None:
        self.failure_threshold = failure_threshold
        self.cooldown_seconds = cooldown_seconds
        self._failures: dict[str, int] = {}
        self._opened_until: dict[str, float] = {}

    def is_open(self, provider: str) -> bool:
        until = self._opened_until.get(provider, 0.0)
        if until <= 0.0:
            return False
        if time.monotonic() < until:
            return True
        # Cooldown elapsed -> allow a half-open probe
        self._opened_until.pop(provider, None)
        self._failures[provider] = max(0, self.failure_threshold - 1)
        return False

    def record_success(self, provider: str) -> None:
        self._failures[provider] = 0
        self._opened_until.pop(provider, None)

    def record_failure(self, provider: str) -> None:
        count = self._failures.get(provider, 0) + 1
        self._failures[provider] = count
        if count >= self.failure_threshold:
            self._opened_until[provider] = time.monotonic() + self.cooldown_seconds

    def state(self, provider: str) -> str:
        return "open" if self.is_open(provider) else "closed"


class OpenAICompatibleAdapter:
    """Adapter for any provider exposing /chat/completions (Groq, OpenAI, Gemini, OpenRouter, Ollama)."""

    def __init__(
        self,
        *,
        name: str,
        base_url: str,
        api_key: str,
        timeout_seconds: float,
        require_api_key: bool = True,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.name = name
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout_seconds = timeout_seconds
        self.require_api_key = require_api_key
        self._external_client = client

    async def complete(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        max_tokens: int | None,
        temperature: float | None,
    ) -> ProviderResult:
        if self.require_api_key and not self.api_key:
            raise ProviderError(
                provider=self.name,
                message="Provider API key is not configured on server",
                status_code=503,
                retryable=False,
                allow_fallback=True,
            )

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": False,
        }
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if temperature is not None:
            payload["temperature"] = temperature

        url = f"{self.base_url}/chat/completions"
        try:
            if self._external_client is not None:
                resp = await self._external_client.post(
                    url,
                    json=payload,
                    headers=headers,
                    timeout=self.timeout_seconds,
                )
            else:
                async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
                    resp = await client.post(url, json=payload, headers=headers)
        except httpx.TimeoutException as exc:
            raise ProviderError(
                provider=self.name,
                message=f"Upstream request timed out after {self.timeout_seconds}s",
                status_code=504,
                retryable=True,
                allow_fallback=True,
                is_timeout=True,
            ) from exc
        except httpx.HTTPError as exc:
            raise ProviderError(
                provider=self.name,
                message=f"Upstream connection error: {type(exc).__name__}",
                status_code=502,
                retryable=True,
                allow_fallback=True,
            ) from exc

        if resp.status_code >= 400:
            err_detail = _extract_safe_error(resp)
            if resp.status_code in (429, 500, 502, 503, 504):
                raise ProviderError(
                    provider=self.name,
                    message=f"Upstream HTTP {resp.status_code}: {err_detail}",
                    status_code=resp.status_code,
                    retryable=True,
                    allow_fallback=True,
                )
            if resp.status_code in (401, 403):
                raise ProviderError(
                    provider=self.name,
                    message=f"Upstream authentication failed (HTTP {resp.status_code})",
                    status_code=502,
                    retryable=False,
                    allow_fallback=True,
                )
            # 400 / 404 / 422 caller payload error -> fail fast, do not fallback
            raise ProviderError(
                provider=self.name,
                message=f"Upstream rejected request (HTTP {resp.status_code}): {err_detail}",
                status_code=400,
                retryable=False,
                allow_fallback=False,
            )

        try:
            data = resp.json()
        except ValueError as exc:
            raise ProviderError(
                provider=self.name,
                message="Upstream returned invalid JSON",
                status_code=502,
                retryable=True,
                allow_fallback=True,
            ) from exc

        usage = data.get("usage") or {}
        prompt_tokens = int(usage.get("prompt_tokens") or estimate_prompt_tokens(messages))
        completion_tokens = int(usage.get("completion_tokens") or _estimate_completion_tokens(data))
        total_tokens = int(usage.get("total_tokens") or (prompt_tokens + completion_tokens))
        resolved_model = str(data.get("model") or model)

        return ProviderResult(
            provider=self.name,
            resolved_model=resolved_model,
            response_body=data,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
        )


class MockProviderAdapter:
    """Deterministic in-process provider for local testing and graceful fallback."""

    def __init__(self, name: str = "mock") -> None:
        self.name = name

    async def complete(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        max_tokens: int | None,
        temperature: float | None,
    ) -> ProviderResult:
        last_user = next(
            (m["content"] for m in reversed(messages) if m.get("role") == "user"),
            messages[-1]["content"],
        )
        snippet = last_user.strip()[:120]
        reply = f"[mock-provider:{model}] Received prompt: '{snippet}'. Fallback response generated locally."
        if max_tokens is not None:
            reply = reply[: max(24, max_tokens * 4)]

        prompt_tokens = estimate_prompt_tokens(messages)
        completion_tokens = max(1, len(reply) // 4)
        total_tokens = prompt_tokens + completion_tokens

        body = {
            "id": f"chatcmpl-mock-{uuid.uuid4().hex[:12]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": reply},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": total_tokens,
            },
        }
        return ProviderResult(
            provider=self.name,
            resolved_model=model,
            response_body=body,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
        )


def _extract_safe_error(resp: httpx.Response) -> str:
    try:
        body = resp.json()
        if isinstance(body, dict):
            err = body.get("error")
            if isinstance(err, dict) and err.get("message"):
                return str(err["message"])[:200]
            if isinstance(err, str):
                return err[:200]
    except ValueError:
        pass
    return resp.text[:200] if resp.text else "empty error body"


def _estimate_completion_tokens(data: dict[str, Any]) -> int:
    choices = data.get("choices") or []
    if not choices:
        return 1
    content = (choices[0].get("message") or {}).get("content") or ""
    return max(1, len(str(content)) // 4)


def build_adapter(
    provider: ProviderName,
    settings: Settings,
    client: httpx.AsyncClient | None = None,
) -> ProviderAdapter:
    if provider == "mock":
        return MockProviderAdapter(name="mock")
    if provider == "groq":
        return OpenAICompatibleAdapter(
            name="groq",
            base_url=settings.groq_base_url,
            api_key=settings.groq_api_key,
            timeout_seconds=settings.provider_timeout_seconds,
            client=client,
        )
    if provider == "openai":
        return OpenAICompatibleAdapter(
            name="openai",
            base_url=settings.openai_base_url,
            api_key=settings.openai_api_key,
            timeout_seconds=settings.provider_timeout_seconds,
            client=client,
        )
    if provider == "gemini":
        return OpenAICompatibleAdapter(
            name="gemini",
            base_url=settings.gemini_base_url,
            api_key=settings.gemini_api_key,
            timeout_seconds=settings.provider_timeout_seconds,
            client=client,
        )
    if provider == "openrouter":
        return OpenAICompatibleAdapter(
            name="openrouter",
            base_url=settings.openrouter_base_url,
            api_key=settings.openrouter_api_key,
            timeout_seconds=settings.provider_timeout_seconds,
            client=client,
        )
    if provider == "ollama":
        return OpenAICompatibleAdapter(
            name="ollama",
            base_url=settings.ollama_base_url,
            api_key="",
            timeout_seconds=settings.provider_timeout_seconds,
            require_api_key=False,
            client=client,
        )
    raise ValueError(f"Unsupported provider: {provider}")


@dataclass
class ProviderRouter:
    primary: ProviderAdapter
    primary_model: str
    fallback: ProviderAdapter | None
    fallback_model: str | None
    max_retries: int = 1
    retry_backoff_seconds: float = 0.5
    circuit_breaker: CircuitBreaker = field(default_factory=CircuitBreaker)

    async def route(
        self,
        *,
        requested_model: str | None,
        messages: list[dict[str, str]],
        max_tokens: int | None,
        temperature: float | None,
    ) -> ProviderResult:
        errors: list[ProviderError] = []
        attempts = 0
        primary_target_model = requested_model or self.primary_model

        if self.circuit_breaker.is_open(self.primary.name):
            errors.append(
                ProviderError(
                    provider=self.primary.name,
                    message="Circuit breaker open; skipping primary provider",
                    status_code=503,
                    retryable=False,
                    allow_fallback=True,
                )
            )
        else:
            for retry_idx in range(self.max_retries + 1):
                attempts += 1
                try:
                    result = await self.primary.complete(
                        model=primary_target_model,
                        messages=messages,
                        max_tokens=max_tokens,
                        temperature=temperature,
                    )
                    self.circuit_breaker.record_success(self.primary.name)
                    result.fallback_used = False
                    result.attempts = attempts
                    return result
                except ProviderError as exc:
                    errors.append(exc)
                    if not exc.allow_fallback:
                        # Caller error (400/422) -> do not trip CB, fail fast
                        raise
                    self.circuit_breaker.record_failure(self.primary.name)
                    if exc.retryable and retry_idx < self.max_retries:
                        jitter = random.uniform(0.0, 0.15)
                        await asyncio.sleep(self.retry_backoff_seconds + jitter)
                        continue
                    break

        if self.fallback is None:
            raise AllProvidersFailedError(errors)

        attempts += 1
        fallback_target_model = self.fallback_model or primary_target_model
        try:
            result = await self.fallback.complete(
                model=fallback_target_model,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
            )
            self.circuit_breaker.record_success(self.fallback.name)
            result.fallback_used = True
            result.attempts = attempts
            return result
        except ProviderError as exc:
            self.circuit_breaker.record_failure(self.fallback.name)
            errors.append(exc)
            raise AllProvidersFailedError(errors) from exc
