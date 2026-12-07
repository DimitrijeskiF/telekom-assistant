"""`python -m ai_service.cli` (make chat): a minimal chat REPL for trying the configured model."""

import sys

from pydantic import ValidationError

from ai_service.config import Settings, get_provider
from ai_service.llm.provider import LLMError, LLMProvider
from ai_service.llm.types import ChatResult, Message

SYSTEM_PROMPT = (
    "You are the customer support assistant of TelekomMK, a telecom operator. "
    "Answer briefly and politely, in the language the customer writes in. "
    "If you do not know something, say so instead of guessing."
)


class ChatSession:
    """One conversation, kept in memory. The model is stateless, so every turn sends the whole
    history."""

    def __init__(self, provider: LLMProvider, system_prompt: str) -> None:
        self._provider = provider
        self._history: list[Message] = [Message(role="system", content=system_prompt)]

    @property
    def history(self) -> tuple[Message, ...]:
        return tuple(self._history)

    def send(self, text: str) -> ChatResult:
        user = Message(role="user", content=text)
        result = self._provider.chat([*self._history, user])
        # Append only after a successful call: if it raises, the history stays as it was, instead
        # of keeping a user message with no answer that the next turn would send again.
        self._history += [user, Message(role="assistant", content=result.content)]
        return result


def format_stats(result: ChatResult) -> str:
    return (
        f"[{result.model} | in {result.usage.input_tokens} tok"
        f" | out {result.usage.output_tokens} tok | {result.latency_ms:.0f} ms]"
    )


def repl(provider: LLMProvider) -> None:
    session = ChatSession(provider, SYSTEM_PROMPT)
    print("TelekomMK chat. Type /exit to quit.")
    while True:
        try:
            text = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):  # Ctrl-D / Ctrl-C at the prompt
            print()
            return
        if not text:
            continue
        if text == "/exit":
            return
        try:
            result = session.send(text)
        except LLMError as exc:
            print(f"error: {exc}", file=sys.stderr)
            continue
        print(f"assistant> {result.content}")
        print(format_stats(result))


def main() -> int:
    try:
        settings = Settings()
    except ValidationError as exc:
        print(f"error: invalid configuration (see .env.example)\n{exc}", file=sys.stderr)
        return 1
    try:
        repl(get_provider(settings))
    except KeyboardInterrupt:  # Ctrl-C while waiting for the model
        print()
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
