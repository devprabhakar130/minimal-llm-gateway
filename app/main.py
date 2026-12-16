import hmac
import time
from contextlib import asynccontextmanager
from typing import Annotated

import httpx
from fastapi import Depends, FastAPI, Header, HTTPException, Query, Response, status
from fastapi.responses import JSONResponse

from app.config import Settings, get_settings
from app.db import (
    BudgetExceededError,
    GatewayDB,
    InvalidKeyError,
    KeyDisabledError,
    VirtualKeyRecord,
)
from app.pricing import (
    calculate_cost_micro_inr,
    estimate_reservation_micro_inr,
    micro_inr_to_inr,
)
from app.providers import (
    AllProvidersFailedError,
    CircuitBreaker,
    ProviderError,
    ProviderRouter,
    build_adapter,
)
from app.schemas import ChatCompletionRequest, CreateKeyRequest, UpdateKeyRequest


def _extract_bearer(authorization: str | None) -> str:
    if not authorization:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing Authorization header (expected 'Bearer <key>')",
        )
    parts = authorization.split(" ", 1)
    if len(parts) != 2 or parts[0].lower() != "bearer" or not parts[1].strip():
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Malformed Authorization header (expected 'Bearer <key>')",
        )
    return parts[1].strip()


def _provider_configured(provider: str | None, settings: Settings) -> bool:
    if not provider:
        return False
    if provider in ("mock", "ollama"):
        return True
    key_map = {
        "groq": settings.groq_api_key,
        "openai": settings.openai_api_key,
        "gemini": settings.gemini_api_key,
        "openrouter": settings.openrouter_api_key,
    }
    return bool(key_map.get(provider, ""))


def create_app(
    settings: Settings | None = None,
    router_override: ProviderRouter | None = None,
) -> FastAPI:
    cfg = settings or get_settings()
    db = GatewayDB(cfg.database_path)
    cb = CircuitBreaker(
        failure_threshold=cfg.cb_failure_threshold,
        cooldown_seconds=cfg.cb_cooldown_seconds,
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if router_override is not None:
            app.state.router = router_override
            yield
            return

        async with httpx.AsyncClient(timeout=cfg.provider_timeout_seconds) as client:
            primary_adapter = build_adapter(cfg.primary_provider, cfg, client=client)
            fallback_adapter = (
                build_adapter(cfg.fallback_provider, cfg, client=client)
                if cfg.fallback_provider
                else None
            )
            app.state.router = ProviderRouter(
                primary=primary_adapter,
                primary_model=cfg.primary_model,
                fallback=fallback_adapter,
                fallback_model=cfg.fallback_model,
                max_retries=cfg.primary_max_retries,
                retry_backoff_seconds=cfg.retry_backoff_seconds,
                circuit_breaker=cb,
            )
            yield

    app = FastAPI(
        title="Minimal LLM Gateway",
        version="1.0.0",
        description="LLM proxy with virtual API keys, atomic INR budget enforcement, usage logging, and provider fallback.",
        lifespan=lifespan,
    )
    app.state.settings = cfg
    app.state.db = db
    app.state.circuit_breaker = cb

    @app.get("/")
    def root() -> dict[str, str]:
        return {
            "service": "Minimal LLM Gateway",
            "docs": "/docs",
            "health": "/health",
        }

    def require_admin(
        authorization: Annotated[str | None, Header()] = None,
    ) -> None:
        token = _extract_bearer(authorization)
        if not hmac.compare_digest(token, cfg.admin_api_key):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Invalid admin API key",
            )

    def require_virtual_key(
        authorization: Annotated[str | None, Header()] = None,
    ) -> VirtualKeyRecord:
        token = _extract_bearer(authorization)
        try:
            return db.authenticate_key(token)
        except InvalidKeyError as exc:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail=str(exc),
            ) from exc
        except KeyDisabledError as exc:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=str(exc),
            ) from exc

    @app.get("/health")
    def health() -> dict:
        router: ProviderRouter | None = getattr(app.state, "router", None)
        cb_ref = router.circuit_breaker if router else cb
        return {
            "status": "ok",
            "database": "ok" if db.ping() else "error",
            "primary_provider": {
                "name": cfg.primary_provider,
                "model": cfg.primary_model,
                "configured": _provider_configured(cfg.primary_provider, cfg),
                "circuit_breaker": cb_ref.state(cfg.primary_provider),
            },
            "fallback_provider": (
                {
                    "name": cfg.fallback_provider,
                    "model": cfg.fallback_model,
                    "configured": _provider_configured(cfg.fallback_provider, cfg),
                    "circuit_breaker": cb_ref.state(cfg.fallback_provider),
                }
                if cfg.fallback_provider
                else None
            ),
        }

    @app.post("/v1/chat/completions")
    async def chat_completions(
        req: ChatCompletionRequest,
        response: Response,
        key: Annotated[VirtualKeyRecord, Depends(require_virtual_key)],
    ):
        if req.stream:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Streaming (stream=true) is not supported by this gateway; send stream=false.",
            )

        started = time.monotonic()
        requested_model = req.model or cfg.primary_model
        raw_messages = [m.model_dump() for m in req.messages]
        reservation_micro = estimate_reservation_micro_inr(
            model=requested_model,
            messages=raw_messages,
            max_tokens=req.max_tokens,
            default_max_tokens=cfg.default_reservation_max_tokens,
            usd_to_inr=cfg.usd_to_inr_rate,
        )

        try:
            db.reserve_budget(key.id, reservation_micro)
        except BudgetExceededError as exc:
            latency_ms = int((time.monotonic() - started) * 1000)
            db.settle_and_log(
                key_id=key.id,
                key_prefix=key.key_prefix,
                reservation_micro_inr=0,
                actual_cost_micro_inr=0,
                requested_model=requested_model,
                provider="gateway",
                resolved_model=requested_model,
                prompt_tokens=0,
                completion_tokens=0,
                status="budget_exceeded",
                http_status=status.HTTP_402_PAYMENT_REQUIRED,
                latency_ms=latency_ms,
                fallback_used=False,
                error_message="Budget exceeded",
            )
            return JSONResponse(
                status_code=status.HTTP_402_PAYMENT_REQUIRED,
                content={
                    "error": {
                        "type": "budget_exceeded",
                        "message": "Virtual API key has insufficient remaining budget for this request.",
                        "budget_inr": micro_inr_to_inr(exc.key_record.budget_micro_inr),
                        "spent_inr": micro_inr_to_inr(exc.key_record.spent_micro_inr),
                        "reserved_inr": micro_inr_to_inr(exc.key_record.reserved_micro_inr),
                        "remaining_inr": micro_inr_to_inr(exc.key_record.remaining_micro_inr),
                        "estimated_request_inr": micro_inr_to_inr(reservation_micro),
                    }
                },
            )
        except KeyDisabledError as exc:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc

        router: ProviderRouter = app.state.router
        settled = False
        try:
            result = await router.route(
                requested_model=req.model,
                messages=raw_messages,
                max_tokens=req.max_tokens,
                temperature=req.temperature,
            )
            latency_ms = int((time.monotonic() - started) * 1000)
            actual_cost_micro = calculate_cost_micro_inr(
                model=result.resolved_model,
                prompt_tokens=result.prompt_tokens,
                completion_tokens=result.completion_tokens,
                usd_to_inr=cfg.usd_to_inr_rate,
            )
            log_id = db.settle_and_log(
                key_id=key.id,
                key_prefix=key.key_prefix,
                reservation_micro_inr=reservation_micro,
                actual_cost_micro_inr=actual_cost_micro,
                requested_model=requested_model,
                provider=result.provider,
                resolved_model=result.resolved_model,
                prompt_tokens=result.prompt_tokens,
                completion_tokens=result.completion_tokens,
                status="fallback_success" if result.fallback_used else "success",
                http_status=status.HTTP_200_OK,
                latency_ms=latency_ms,
                fallback_used=result.fallback_used,
            )
            settled = True

            response.headers["X-Gateway-Request-Id"] = log_id
            response.headers["X-Gateway-Provider"] = result.provider
            response.headers["X-Gateway-Model"] = result.resolved_model
            response.headers["X-Gateway-Fallback"] = "true" if result.fallback_used else "false"
            response.headers["X-Gateway-Cost-INR"] = f"{micro_inr_to_inr(actual_cost_micro):.6f}"
            return result.response_body

        except ProviderError as exc:
            latency_ms = int((time.monotonic() - started) * 1000)
            db.settle_and_log(
                key_id=key.id,
                key_prefix=key.key_prefix,
                reservation_micro_inr=reservation_micro,
                actual_cost_micro_inr=0,
                requested_model=requested_model,
                provider=exc.provider,
                resolved_model=requested_model,
                prompt_tokens=0,
                completion_tokens=0,
                status="error",
                http_status=exc.status_code,
                latency_ms=latency_ms,
                fallback_used=False,
                error_message=exc.message,
            )
            settled = True
            return JSONResponse(
                status_code=exc.status_code,
                content={
                    "error": {
                        "type": "provider_request_error",
                        "message": exc.message,
                        "provider": exc.provider,
                    }
                },
            )

        except AllProvidersFailedError as exc:
            latency_ms = int((time.monotonic() - started) * 1000)
            http_code = (
                status.HTTP_504_GATEWAY_TIMEOUT
                if exc.is_timeout
                else status.HTTP_502_BAD_GATEWAY
            )
            db.settle_and_log(
                key_id=key.id,
                key_prefix=key.key_prefix,
                reservation_micro_inr=reservation_micro,
                actual_cost_micro_inr=0,
                requested_model=requested_model,
                provider="gateway",
                resolved_model=requested_model,
                prompt_tokens=0,
                completion_tokens=0,
                status="error",
                http_status=http_code,
                latency_ms=latency_ms,
                fallback_used=bool(cfg.fallback_provider),
                error_message=str(exc),
            )
            settled = True
            return JSONResponse(
                status_code=http_code,
                content={
                    "error": {
                        "type": "upstream_unavailable",
                        "message": str(exc),
                    }
                },
            )

        finally:
            if not settled:
                # Guarantee reservation is never leaked on unexpected crash/cancel
                db.settle_and_log(
                    key_id=key.id,
                    key_prefix=key.key_prefix,
                    reservation_micro_inr=reservation_micro,
                    actual_cost_micro_inr=0,
                    requested_model=requested_model,
                    provider="gateway",
                    resolved_model=requested_model,
                    prompt_tokens=0,
                    completion_tokens=0,
                    status="error",
                    http_status=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    latency_ms=int((time.monotonic() - started) * 1000),
                    fallback_used=False,
                    error_message="Unexpected internal gateway error",
                )

    @app.get("/usage")
    def my_usage(
        key: Annotated[VirtualKeyRecord, Depends(require_virtual_key)],
        limit: int = Query(default=25, ge=1, le=200),
    ) -> dict:
        return db.get_usage_summary(key_id=key.id, limit=limit)

    @app.post(
        "/admin/keys",
        status_code=status.HTTP_201_CREATED,
        dependencies=[Depends(require_admin)],
    )
    def admin_create_key(body: CreateKeyRequest) -> dict:
        record, raw_key = db.create_key(name=body.name, budget_inr=body.budget_inr)
        return {
            "api_key": raw_key,
            "warning": "Store this key now; it will not be shown again.",
            "key": record.to_dict(),
        }

    @app.get("/admin/keys", dependencies=[Depends(require_admin)])
    def admin_list_keys() -> dict:
        return {"keys": [k.to_dict() for k in db.list_keys()]}

    @app.patch("/admin/keys/{key_id}", dependencies=[Depends(require_admin)])
    def admin_update_key(key_id: str, body: UpdateKeyRequest) -> dict:
        updated = db.update_key(
            key_id,
            budget_inr=body.budget_inr,
            is_active=body.is_active,
        )
        if updated is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Virtual API key not found",
            )
        return {"key": updated.to_dict()}

    @app.get("/admin/usage", dependencies=[Depends(require_admin)])
    def admin_usage(
        key_id: str | None = Query(default=None),
        key_prefix: str | None = Query(default=None),
        limit: int = Query(default=50, ge=1, le=500),
    ) -> dict:
        target_id = key_id
        if target_id is None and key_prefix is not None:
            found = db.get_key_by_prefix(key_prefix)
            if found is None:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"No virtual key found with prefix '{key_prefix}'",
                )
            target_id = found.id
        return db.get_usage_summary(key_id=target_id, limit=limit)

    return app


app = create_app()
