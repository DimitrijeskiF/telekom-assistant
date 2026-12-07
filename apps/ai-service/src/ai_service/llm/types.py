"""Provider-neutral chat types. Every LLMProvider takes and returns these, never SDK types."""

from typing import Literal

from pydantic import BaseModel, ConfigDict

Role = Literal["system", "user", "assistant", "tool"]


class Message(BaseModel):
    model_config = ConfigDict(frozen=True)

    role: Role
    content: str


class Usage(BaseModel):
    model_config = ConfigDict(frozen=True)

    input_tokens: int
    output_tokens: int


class ChatResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    content: str
    model: str  # the model the server reports it ran, not necessarily the name requested
    usage: Usage
    latency_ms: float
