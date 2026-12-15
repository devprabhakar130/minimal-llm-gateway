from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str = Field(..., min_length=1)


class ChatCompletionRequest(BaseModel):
    model: str | None = Field(
        default=None,
        description="Optional model override; defaults to PRIMARY_MODEL.",
    )
    messages: list[ChatMessage] = Field(..., min_length=1)
    max_tokens: int | None = Field(default=None, ge=1, le=8192)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    stream: bool = Field(
        default=False,
        description="Streaming is intentionally unsupported; passing true returns 400.",
    )


class CreateKeyRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=100)
    budget_inr: float = Field(..., ge=0.0, le=1_000_000.0)


class UpdateKeyRequest(BaseModel):
    budget_inr: float | None = Field(default=None, ge=0.0, le=1_000_000.0)
    is_active: bool | None = None
