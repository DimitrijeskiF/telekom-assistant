"""What the router decides about a customer message.

The JSON schema of RouteDecision is also what constrains the model's output
(LLMProvider.chat_structured). Ollama uses the schema only for that: the model never reads it, so
the router prompt has to explain the fields."""

from typing import Annotated, Literal, get_args

from pydantic import BaseModel, ConfigDict, Field

Intent = Literal[
    "billing",
    "plan_change",
    "technical",
    "general_info",
    "human_handoff",
    "greeting",
    "out_of_scope",
    "unknown",
]
Language = Literal["mk", "sq", "en"]

INTENTS: tuple[str, ...] = get_args(Intent)
LANGUAGES: tuple[str, ...] = get_args(Language)

# [0-9], not \d: the pattern also goes into the JSON schema, and [0-9] is the form every regex
# dialect (and grammar converter) reads the same way.
Period = Annotated[str, Field(pattern=r"^[0-9]{4}-(0[1-9]|1[0-2])$")]


class RouteEntities(BaseModel):
    """Details the message states explicitly. Each is None when it does not."""

    # extra="forbid" also puts additionalProperties: false into the schema, so the grammar cannot
    # produce extra keys either.
    model_config = ConfigDict(frozen=True, extra="forbid")

    plan_name: str | None = None
    period: Period | None = None  # YYYY-MM
    city: str | None = None


class RouteDecision(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    intent: Intent
    language: Language
    # The model's own estimate. It is not calibrated: see the router eval for how it compares
    # between right and wrong decisions before using it to make any decision.
    confidence: float = Field(ge=0, le=1)
    entities: RouteEntities = Field(default_factory=RouteEntities)
