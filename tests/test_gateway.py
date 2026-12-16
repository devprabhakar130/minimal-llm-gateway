from __future__ import annotations

import asyncio
import sqlite3
from pathlib import Path

import httpx
import pytest
import pytest_asyncio

from app.config import Settings
from app.main import create_app
from app.providers import (
    CircuitBreaker,
    MockProviderAdapter,
    OpenAICompatibleAdapter,
    ProviderError,
    ProviderResult,
    ProviderRouter,
)

ADMIN_KEY = "test-admin-secret-key"


def _make_settings(tmp_path: Path, **overrides) -> Settings:
    defaults = dict(
        admin_api_key=ADMIN_KEY,
        database_path=str(tmp_path / "test_gateway.db"),
        usd_to_inr_rate=85.0,
        default_reservation_max_tokens=100,
        primary_provider="mock",
        primary_model="mock-fallback-v1",
        fallback_provider="mock",
        fallback_model="mock-fallback-v1",
        primary_max_retries=1,
        retry_backoff_seconds=0.01,
        cb_failure_threshold=2,
        cb_cooldown_seconds=30.0,
    )
    defaults.update(overrides)
    return Settings(**defaults)


async def _create_virtual_key(
    client: httpx.AsyncClient, name: str = "test-caller", budget_inr: float = 10.0
) -> tuple[str, dict]:
    resp = await client.post(
        "/admin/keys",
        headers={"Authorization": f"Bearer {ADMIN_KEY}"},
        json={"name": name, "budget_inr": budget_inr},
    )
    assert resp.status_code == 201, resp.text
    data = resp.json()
    return data["api_key"], data["key"]


class ScriptedAdapter:
    """Test double that plays back scripted successes, delays, or ProviderErrors."""

    def __init__(self, name: str, script: list) -> None:
        self.name = name
        self.script = list(script)
        self.calls: int = 0

    async def complete(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        max_tokens: int | None,
        temperature: float | None,
    ) -> ProviderResult:
        self.calls += 1
        action = self.script.pop(0) if self.script else "ok"
        if isinstance(action, tuple) and action[0] == "delay":
            await asyncio.sleep(action[1])
            action = "ok"
        if isinstance(action, Exception):
            raise action
        return ProviderResult(
            provider=self.name,
            resolved_model=model,
            response_body={
                "id": f"chatcmpl-{self.name}-{self.calls}",
                "object": "chat.completion",
                "created": 1700000000,
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": f"reply from {self.name}"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 20,
                    "completion_tokens": 10,
                    "total_tokens": 30,
                },
            },
            prompt_tokens=20,
            completion_tokens=10,
            total_tokens=30,
        )


@pytest_asyncio.fixture
async def basic_client(tmp_path: Path):
    settings = _make_settings(tmp_path)
    app = create_app(settings=settings)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            yield client, settings


@pytest.mark.asyncio
async def test_health_never_leaks_secrets(tmp_path: Path):
    secret_val = "sk-super-secret-provider-key-99999"
    settings = _make_settings(
        tmp_path,
        primary_provider="groq",
        groq_api_key=secret_val,
    )
    app = create_app(settings=settings)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.get("/health")
    assert resp.status_code == 200
    assert secret_val not in resp.text
    assert ADMIN_KEY not in resp.text
    body = resp.json()
    assert body["database"] == "ok"
    assert body["primary_provider"]["configured"] is True


@pytest.mark.asyncio
async def test_root_returns_service_links(basic_client):
    client, _ = basic_client

    resp = await client.get("/")

    assert resp.status_code == 200
    assert resp.json() == {
        "service": "Minimal LLM Gateway",
        "docs": "/docs",
        "health": "/health",
    }


@pytest.mark.asyncio
async def test_virtual_key_lifecycle_and_hashing(basic_client):
    client, settings = basic_client

    # Unauthorized admin call rejected
    r_no_auth = await client.post("/admin/keys", json={"name": "x", "budget_inr": 1.0})
    assert r_no_auth.status_code == 401
    r_bad_auth = await client.post(
        "/admin/keys",
        headers={"Authorization": "Bearer wrong-admin-key"},
        json={"name": "x", "budget_inr": 1.0},
    )
    assert r_bad_auth.status_code == 403

    raw_key, key_meta = await _create_virtual_key(client, name="intern-key", budget_inr=5.0)
    assert raw_key.startswith("lgw_")
    assert key_meta["budget_inr"] == 5.0
    assert key_meta["spent_inr"] == 0.0

    # Verify raw key is NEVER stored in SQLite
    conn = sqlite3.connect(settings.database_path)
    rows = conn.execute("SELECT key_hash, key_prefix FROM virtual_keys WHERE id = ?", (key_meta["id"],)).fetchall()
    conn.close()
    assert len(rows) == 1
    assert rows[0][0] != raw_key
    assert raw_key not in str(rows)

    # Revoke key and verify 403 on proxy
    rev = await client.patch(
        f"/admin/keys/{key_meta['id']}",
        headers={"Authorization": f"Bearer {ADMIN_KEY}"},
        json={"is_active": False},
    )
    assert rev.status_code == 200
    assert rev.json()["key"]["is_active"] is False

    chat = await client.post(
        "/v1/chat/completions",
        headers={"Authorization": f"Bearer {raw_key}"},
        json={"messages": [{"role": "user", "content": "hello"}]},
    )
    assert chat.status_code == 403


@pytest.mark.asyncio
async def test_proxy_usage_logging_and_stream_rejection(basic_client):
    client, _ = basic_client
    raw_key, key_meta = await _create_virtual_key(client, name="dev-team", budget_inr=2.0)

    # Invalid virtual key rejected
    bad = await client.post(
        "/v1/chat/completions",
        headers={"Authorization": "Bearer lgw_doesnotexist"},
        json={"messages": [{"role": "user", "content": "hi"}]},
    )
    assert bad.status_code == 401

    # Streaming explicitly rejected
    stream_resp = await client.post(
        "/v1/chat/completions",
        headers={"Authorization": f"Bearer {raw_key}"},
        json={"messages": [{"role": "user", "content": "hi"}], "stream": True},
    )
    assert stream_resp.status_code == 400

    # Valid non-streaming proxy call
    ok = await client.post(
        "/v1/chat/completions",
        headers={"Authorization": f"Bearer {raw_key}"},
        json={"messages": [{"role": "user", "content": "Explain virtual API keys briefly."}]},
    )
    assert ok.status_code == 200, ok.text
    assert ok.headers["X-Gateway-Provider"] == "mock"
    assert ok.headers["X-Gateway-Fallback"] == "false"
    assert float(ok.headers["X-Gateway-Cost-INR"]) > 0

    body = ok.json()
    assert body["choices"][0]["message"]["role"] == "assistant"
    assert body["usage"]["total_tokens"] > 0

    # Check /usage (caller self-service) and /admin/usage?key_prefix=...
    usage = await client.get("/usage", headers={"Authorization": f"Bearer {raw_key}"})
    assert usage.status_code == 200
    u = usage.json()
    assert u["summary"]["total_requests"] == 1
    assert u["summary"]["successful_requests"] == 1
    assert u["summary"]["total_cost_inr"] > 0
    assert u["key"]["reserved_inr"] == 0.0
    assert u["key"]["spent_inr"] == u["summary"]["total_cost_inr"]

    admin_u = await client.get(
        f"/admin/usage?key_prefix={key_meta['key_prefix']}",
        headers={"Authorization": f"Bearer {ADMIN_KEY}"},
    )
    assert admin_u.status_code == 200
    assert admin_u.json()["summary"]["total_requests"] == 1


@pytest.mark.asyncio
async def test_budget_enforcement_blocks_over_cap(tmp_path: Path):
    primary = ScriptedAdapter("primary-llm", ["ok", "ok"])
    settings = _make_settings(tmp_path)
    router = ProviderRouter(
        primary=primary,
        primary_model="gpt-4o",
        fallback=None,
        fallback_model=None,
        max_retries=0,
    )
    app = create_app(settings=settings, router_override=router)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            # Zero-budget key is blocked before upstream is ever called
            zero_key, _ = await _create_virtual_key(client, name="zero", budget_inr=0.0)
            r0 = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {zero_key}"},
                json={"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 50},
            )
            assert r0.status_code == 402
            assert r0.json()["error"]["type"] == "budget_exceeded"
            assert primary.calls == 0

            # Tight budget key: enough for 1 call, not 2
            # gpt-4o: 20 in ($2.5/1M) + 50 out ($10/1M) * 85 INR ~= ₹0.04675 reservation;
            # actual 20 in + 10 out ~= ₹0.01275. Give ₹0.055 so 1st fits, 2nd (spent 0.01275 + est 0.04675 = 0.0595 > 0.055) is blocked!
            tight_key, _ = await _create_virtual_key(client, name="tight", budget_inr=0.055)
            r1 = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {tight_key}"},
                json={"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 50},
            )
            assert r1.status_code == 200
            assert primary.calls == 1

            r2 = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {tight_key}"},
                json={"model": "gpt-4o", "messages": [{"role": "user", "content": "hi again"}], "max_tokens": 50},
            )
            assert r2.status_code == 402
            assert primary.calls == 1  # Blocked at gateway; provider untouched


@pytest.mark.asyncio
async def test_concurrent_requests_on_near_exhausted_key_do_not_overspend(tmp_path: Path):
    primary = ScriptedAdapter("slow-primary", [("delay", 0.12), ("delay", 0.12)])
    settings = _make_settings(tmp_path)
    router = ProviderRouter(
        primary=primary,
        primary_model="gpt-4o",
        fallback=None,
        fallback_model=None,
        max_retries=0,
    )
    app = create_app(settings=settings, router_override=router)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            # Budget allows exactly ONE reservation (~₹0.047) at a time, not two (~₹0.094)
            raw_key, _ = await _create_virtual_key(client, name="race-key", budget_inr=0.07)

            async def fire():
                return await client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": f"Bearer {raw_key}"},
                    json={"model": "gpt-4o", "messages": [{"role": "user", "content": "race"}], "max_tokens": 50},
                )

            r1, r2 = await asyncio.gather(fire(), fire())
            codes = sorted([r1.status_code, r2.status_code])
            assert codes == [200, 402], f"Expected one 200 and one 402, got {codes}"
            assert primary.calls == 1

            usage = (await client.get("/usage", headers={"Authorization": f"Bearer {raw_key}"})).json()
            assert usage["key"]["reserved_inr"] == 0.0
            assert usage["key"]["spent_inr"] <= 0.07


@pytest.mark.asyncio
async def test_retry_then_fallback_and_circuit_breaker(tmp_path: Path):
    transient_503 = ProviderError(
        provider="primary",
        message="Upstream HTTP 503: overloaded",
        status_code=503,
        retryable=True,
        allow_fallback=True,
    )
    primary = ScriptedAdapter(
        "primary",
        [
            # Request 1: fails once, succeeds on retry
            transient_503,
            "ok",
            # Request 2: fails both attempts -> trips circuit breaker (threshold=2) -> fallback handles it
            transient_503,
            transient_503,
            # Request 3: circuit breaker is open -> primary should NOT even be called!
            "ok",
        ],
    )
    fallback = MockProviderAdapter(name="mock-backup")
    cb = CircuitBreaker(failure_threshold=2, cooldown_seconds=60.0)
    settings = _make_settings(tmp_path)
    router = ProviderRouter(
        primary=primary,
        primary_model="llama-3.1-8b-instant",
        fallback=fallback,
        fallback_model="mock-fallback-v1",
        max_retries=1,
        retry_backoff_seconds=0.01,
        circuit_breaker=cb,
    )
    app = create_app(settings=settings, router_override=router)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            raw_key, _ = await _create_virtual_key(client, name="resilience", budget_inr=5.0)

            # Request 1: primary recovers on retry
            r1 = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {raw_key}"},
                json={"messages": [{"role": "user", "content": "req 1"}]},
            )
            assert r1.status_code == 200
            assert r1.headers["X-Gateway-Provider"] == "primary"
            assert r1.headers["X-Gateway-Fallback"] == "false"
            assert primary.calls == 2

            # Request 2: primary fails 2x -> fallback serves it, CB opens
            r2 = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {raw_key}"},
                json={"messages": [{"role": "user", "content": "req 2"}]},
            )
            assert r2.status_code == 200
            assert r2.headers["X-Gateway-Provider"] == "mock-backup"
            assert r2.headers["X-Gateway-Fallback"] == "true"
            assert primary.calls == 4
            assert cb.state("primary") == "open"

            # Request 3: CB is open -> primary skipped completely (still 4 calls)
            r3 = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {raw_key}"},
                json={"messages": [{"role": "user", "content": "req 3"}]},
            )
            assert r3.status_code == 200
            assert r3.headers["X-Gateway-Provider"] == "mock-backup"
            assert r3.headers["X-Gateway-Fallback"] == "true"
            assert primary.calls == 4


@pytest.mark.asyncio
async def test_caller_400_fails_fast_and_releases_reservation(tmp_path: Path):
    bad_req = ProviderError(
        provider="primary",
        message="Unsupported model parameter",
        status_code=400,
        retryable=False,
        allow_fallback=False,
    )
    primary = ScriptedAdapter("primary", [bad_req])
    fallback = ScriptedAdapter("fallback", ["ok"])
    settings = _make_settings(tmp_path)
    router = ProviderRouter(
        primary=primary,
        primary_model="llama-3.1-8b-instant",
        fallback=fallback,
        fallback_model="mock-fallback-v1",
        max_retries=1,
    )
    app = create_app(settings=settings, router_override=router)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            raw_key, _ = await _create_virtual_key(client, name="failfast", budget_inr=5.0)
            resp = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {raw_key}"},
                json={"messages": [{"role": "user", "content": "bad"}]},
            )
            assert resp.status_code == 400
            assert primary.calls == 1
            assert fallback.calls == 0  # Did NOT waste fallback on caller 400

            usage = (await client.get("/usage", headers={"Authorization": f"Bearer {raw_key}"})).json()
            assert usage["key"]["reserved_inr"] == 0.0
            assert usage["key"]["spent_inr"] == 0.0


@pytest.mark.asyncio
async def test_all_providers_timeout_returns_504_and_releases_reservation(tmp_path: Path):
    timeout_err = ProviderError(
        provider="primary",
        message="Upstream request timed out after 15.0s",
        status_code=504,
        retryable=False,
        allow_fallback=True,
        is_timeout=True,
    )
    primary = ScriptedAdapter("primary", [timeout_err])
    settings = _make_settings(tmp_path, fallback_provider=None)
    router = ProviderRouter(
        primary=primary,
        primary_model="llama-3.1-8b-instant",
        fallback=None,
        fallback_model=None,
        max_retries=0,
    )
    app = create_app(settings=settings, router_override=router)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            raw_key, _ = await _create_virtual_key(client, name="timeout-key", budget_inr=5.0)
            resp = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {raw_key}"},
                json={"messages": [{"role": "user", "content": "slow"}]},
            )
            assert resp.status_code == 504
            usage = (await client.get("/usage", headers={"Authorization": f"Bearer {raw_key}"})).json()
            assert usage["key"]["reserved_inr"] == 0.0
            assert usage["key"]["spent_inr"] == 0.0


@pytest.mark.asyncio
async def test_openai_compatible_adapter_http_roundtrip():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/chat/completions")
        assert request.headers["Authorization"] == "Bearer real-provider-secret"
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-real-1",
                "object": "chat.completion",
                "model": "llama-3.1-8b-instant",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "pong"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 4, "total_tokens": 16},
            },
        )

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        adapter = OpenAICompatibleAdapter(
            name="groq",
            base_url="https://api.groq.com/openai/v1",
            api_key="real-provider-secret",
            timeout_seconds=5.0,
            client=client,
        )
        res = await adapter.complete(
            model="llama-3.1-8b-instant",
            messages=[{"role": "user", "content": "ping"}],
            max_tokens=32,
            temperature=0.0,
        )
    assert res.provider == "groq"
    assert res.total_tokens == 16
    assert res.response_body["choices"][0]["message"]["content"] == "pong"
