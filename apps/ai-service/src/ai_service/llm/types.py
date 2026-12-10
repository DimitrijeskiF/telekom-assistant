"""Provider-neutral chat types. Every LLMProvider takes and returns these, never SDK types."""

from typing import Any, Literal, Self

from pydantic import BaseModel, ConfigDict, model_validator

Role = Literal["system", "user", "assistant", "tool"]


class ToolSpec(BaseModel):
    """A tool the model may call. Unlike a response_format schema, the model reads all of this:
    the chat template renders name, description and parameters into the prompt."""

    model_config = ConfigDict(frozen=True)

    name: str
    description: str
    parameters: dict[str, Any]  # JSON Schema of the arguments object


class ToolCall(BaseModel):
    """One tool call the model asked for."""

    model_config = ConfigDict(frozen=True)

    id: str  # chosen by the server; the tool's result message refers back to it
    name: str
    # The JSON text exactly as the model produced it: possibly invalid JSON, unknown keys or wrong
    # values. Parsed and validated in one place, the tool loop, never trusted before that.
    arguments: str


class Message(BaseModel):
    model_config = ConfigDict(frozen=True)

    role: Role
    content: str
    # Only on assistant messages: the calls the model asked for in that reply.
    tool_calls: tuple[ToolCall, ...] = ()
    # Only on tool messages, and required there: which call this message is the result of.
    tool_call_id: str | None = None

    @model_validator(mode="after")
    def _tool_fields_match_role(self) -> Self:
        if self.tool_calls and self.role != "assistant":
            raise ValueError("only assistant messages can have tool_calls")
        if (self.role == "tool") != (self.tool_call_id is not None):
            raise ValueError("tool messages need a tool_call_id, and only they can have one")
        return self


class Usage(BaseModel):
    model_config = ConfigDict(frozen=True)

    input_tokens: int
    output_tokens: int
    # True when the server did not report the counts and they come from ai_service.llm.budget's
    # estimate instead. A sum is estimated as soon as one of its parts is.
    estimated: bool = False

    def __add__(self, other: Self) -> Self:
        return type(self)(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            estimated=self.estimated or other.estimated,
        )


class ChatResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    content: str  # may be empty when the reply is only tool calls
    model: str  # the model the server reports it ran, not necessarily the name requested
    usage: Usage
    latency_ms: float
    tool_calls: tuple[ToolCall, ...] = ()


# What LLMProvider.stream yields: the reply's text in chunks as the server produces them, then one
# ChatResult for the whole reply (all chunks joined, complete tool calls, usage).
type StreamEvent = str | ChatResult
