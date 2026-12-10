"""Token budgeting on our side of the API: estimate how many tokens messages need, and trim the
oldest turns of a conversation so a request fits the model's context window.

Estimates are for deciding what to send. Real counts come from the provider after the call
(ChatResult.usage); only when a server does not report them does estimate_usage stand in, marked as
estimated."""

import json
from collections.abc import Sequence
from math import ceil
from typing import NamedTuple

from ai_service.llm.types import Message, ToolCall, ToolSpec, Usage

# Chat templates add special tokens around the text. Llama 3 wraps every message in 5
# (<|start_header_id|>, the role, <|end_header_id|>, "\n\n", <|eot_id|>), and adds 5 more once per
# request (<|begin_of_text|> and the assistant header that cues the answer). Both values were
# measured with llama3.1:8b in Ollama: one 1-token message is 11 prompt tokens, each extra one 6.
MESSAGE_OVERHEAD_TOKENS = 5
REQUEST_OVERHEAD_TOKENS = 5


def estimate_tokens(text: str) -> int:
    """Estimate the tokens `text` needs as one token per 4 bytes of UTF-8, rounded up.

    - English averages about 4 characters per token in BPE tokenizers (Llama 3, GPT), and ASCII is
      1 byte per character, so for English this is the usual "characters / 4".
    - Byte-level BPE vocabularies have far fewer merges for Cyrillic than for English, so Macedonian
      needs more tokens per character. Cyrillic letters are 2 bytes in UTF-8, so counting bytes
      charges them double, without having to detect the language.
    - The error is meant to fall on the safe side: an overestimate only drops a turn earlier than
      needed, while an underestimate overflows the window.

    Checked against llama3.1:8b in Ollama (2026-12-07): English and Macedonian support questions
    came within 7% of the real prompt tokens. A real tokenizer would be exact, but it adds a
    dependency and ties this code to one model."""
    return ceil(len(text.encode("utf-8")) / 4)


def estimate_message_tokens(message: Message) -> int:
    """Estimated tokens for one chat message: its content, the name and arguments of any tool calls
    it makes, and the chat template's wrapping."""
    calls = sum(estimate_tokens(call.name + call.arguments) for call in message.tool_calls)
    return estimate_tokens(message.content) + calls + MESSAGE_OVERHEAD_TOKENS


def estimate_tools_tokens(tools: Sequence[ToolSpec]) -> int:
    """Estimated tokens the tool definitions take in every request that offers them. The chat
    template renders them into the prompt as JSON (Llama 3.1: into the first user message), so
    they use the same context window as the messages."""
    if not tools:
        return 0
    return estimate_tokens(json.dumps([tool.model_dump() for tool in tools]))


def estimate_usage(
    messages: Sequence[Message],
    tools: Sequence[ToolSpec],
    content: str,
    tool_calls: Sequence[ToolCall],
) -> Usage:
    """Usage of a call whose server did not report it: the request as fit_history budgets it, and
    the reply's text and tool calls. Marked as estimated, so it is never mistaken for a count."""
    input_tokens = (
        REQUEST_OVERHEAD_TOKENS
        + sum(estimate_message_tokens(m) for m in messages)
        + estimate_tools_tokens(tools)
    )
    output_tokens = estimate_tokens(content) + sum(
        estimate_tokens(call.name + call.arguments) for call in tool_calls
    )
    return Usage(input_tokens=input_tokens, output_tokens=output_tokens, estimated=True)


class FitResult(NamedTuple):
    messages: list[Message]
    dropped_turns: int


class ContextOverflowError(ValueError):
    """The system prompt and the newest turn alone exceed the budget. Neither can be dropped, and a
    turn is never split, so there is nothing to send."""

    def __init__(self, required_tokens: int, max_input_tokens: int) -> None:
        super().__init__(
            f"the system prompt and the latest message need ~{required_tokens} tokens, "
            f"but the input budget is {max_input_tokens}"
        )
        self.required_tokens = required_tokens
        self.max_input_tokens = max_input_tokens


def fit_history(messages: Sequence[Message], max_input_tokens: int) -> FitResult:
    """Return the messages to send so their estimated size is at most `max_input_tokens`.

    - The leading system message(s) are always kept.
    - The rest is split into turns. A turn starts at each user message, and the assistant and tool
      messages after it belong to it. A turn is kept or dropped whole, never split.
    - Turns are kept from the newest backwards. The first turn that does not fit stops the walk,
      even if an older, smaller turn would fit, so the kept turns have no gaps.
    - The newest turn is the request itself. If it does not fit next to the system prompt, this
      raises ContextOverflowError instead of sending something the server would cut silently."""
    if not messages:
        return FitResult([], 0)

    pinned_count = 0
    while pinned_count < len(messages) and messages[pinned_count].role == "system":
        pinned_count += 1
    pinned = list(messages[:pinned_count])

    turns: list[list[Message]] = []
    for message in messages[pinned_count:]:
        if message.role == "user" or not turns:
            turns.append([message])
        else:
            turns[-1].append(message)

    used = REQUEST_OVERHEAD_TOKENS + sum(estimate_message_tokens(m) for m in pinned)
    kept: list[list[Message]] = []
    for turn in reversed(turns):
        cost = sum(estimate_message_tokens(m) for m in turn)
        if used + cost > max_input_tokens:
            break
        kept.append(turn)
        used += cost

    if used > max_input_tokens or (turns and not kept):
        newest = turns[-1] if turns else []
        required = used + sum(estimate_message_tokens(m) for m in newest)
        raise ContextOverflowError(required, max_input_tokens)

    kept_messages = [m for turn in reversed(kept) for m in turn]
    return FitResult([*pinned, *kept_messages], len(turns) - len(kept))
