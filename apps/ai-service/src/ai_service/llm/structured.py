"""The provider-neutral half of structured output: validate the model's raw reply against a pydantic
model and retry once with the error. How generation is constrained to the schema is up to each
provider (Ollama: a JSON schema in response_format); this part is the same for all of them."""

import logging
from collections.abc import Callable, Sequence

from pydantic import BaseModel, ValidationError

from ai_service.llm.provider import StructuredOutputError
from ai_service.llm.types import Message

logger = logging.getLogger(__name__)

# One retry: the error message usually lets the model fix a value it got wrong. More attempts mostly
# repeat the same mistake, and every one costs a full model call.
MAX_ATTEMPTS = 2


def describe_errors(exc: ValidationError, *, root: str = "reply") -> str:
    """`loc: msg` per error, e.g. "confidence: Input should be less than or equal to 1". Short and
    free of the input values and documentation URLs that str(exc) includes. `root` names what
    failed as a whole, such as invalid JSON, where an error has no field location."""
    return "; ".join(
        f"{'.'.join(str(part) for part in error['loc']) or root}: {error['msg']}"
        for error in exc.errors(include_url=False)
    )


def complete_structured[ModelT: BaseModel](
    complete: Callable[[Sequence[Message]], str],
    messages: Sequence[Message],
    response_model: type[ModelT],
) -> ModelT:
    """Call `complete` (one model call that returns the raw reply) and validate the reply as
    `response_model`. Invalid JSON and schema violations are both a ValidationError here.

    On failure the conversation is extended with the invalid reply and the error, and the model
    gets one more attempt. Raises StructuredOutputError with every raw reply if that fails too.
    An LLMError from `complete` itself (server down) is not retried: not the model's mistake."""
    conversation = list(messages)
    raw_outputs: list[str] = []
    errors = ""
    for attempt in range(1, MAX_ATTEMPTS + 1):
        raw = complete(conversation)
        raw_outputs.append(raw)
        try:
            return response_model.model_validate_json(raw)
        except ValidationError as exc:
            errors = describe_errors(exc)
        if attempt < MAX_ATTEMPTS:
            logger.warning("invalid %s reply, retrying: %s", response_model.__name__, errors)
            conversation += [
                Message(role="assistant", content=raw),
                Message(
                    role="user",
                    content=f"Your previous reply was invalid: {errors}. "
                    "Reply again with only the corrected JSON object.",
                ),
            ]
    raise StructuredOutputError(
        f"no valid {response_model.__name__} after {MAX_ATTEMPTS} attempts: {errors}", raw_outputs
    )
