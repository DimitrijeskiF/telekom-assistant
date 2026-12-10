"""RetryPolicy against scripted calls and streams. `sleep` records the delays instead of sleeping,
and `rand` is fixed, so the tests run instantly and know every delay."""

from collections.abc import Iterator

import pytest
from ai_service.llm.provider import LLMError, TransientLLMError
from ai_service.llm.retry import RetryPolicy


def policy(sleeps: list[float]) -> RetryPolicy:
    # rand 0.5: every wait is half its ceiling, 0.25 s before the 2nd attempt, 0.5 s before the 3rd.
    return RetryPolicy(sleep=sleeps.append, rand=lambda: 0.5)


class FlakyCall:
    """Raises the given errors on its first calls, in order, then returns "ok"."""

    def __init__(self, *errors: LLMError) -> None:
        self._errors = list(errors)
        self.calls = 0

    def __call__(self) -> str:
        self.calls += 1
        if self._errors:
            raise self._errors.pop(0)
        return "ok"


class FlakyStream:
    """Each open() starts the next scripted attempt: its strings are yielded in order, and an
    LLMError in it is raised at that point, like a connection that drops mid-stream."""

    def __init__(self, *attempts: list[str | LLMError]) -> None:
        self._attempts = list(attempts)
        self.opened = 0

    def open(self) -> Iterator[str]:
        self.opened += 1
        return self._play(self._attempts.pop(0))

    @staticmethod
    def _play(items: list[str | LLMError]) -> Iterator[str]:
        for item in items:
            if isinstance(item, LLMError):
                raise item
            yield item


# --- call ---


def test_retries_a_transient_error_then_succeeds() -> None:
    sleeps: list[float] = []
    call = FlakyCall(TransientLLMError("503"))

    assert policy(sleeps).call(call) == "ok"

    assert call.calls == 2
    assert sleeps == [0.25]


def test_gives_up_after_three_attempts_with_the_last_error() -> None:
    sleeps: list[float] = []
    call = FlakyCall(*(TransientLLMError(f"503 #{n}") for n in (1, 2, 3)))

    with pytest.raises(TransientLLMError, match="503 #3"):
        policy(sleeps).call(call)

    assert call.calls == 3
    assert sleeps == [0.25, 0.5]  # no wait after the last attempt


def test_a_non_transient_error_fails_at_once() -> None:
    sleeps: list[float] = []
    call = FlakyCall(LLMError("400 bad request"))

    with pytest.raises(LLMError, match="400"):
        policy(sleeps).call(call)

    assert call.calls == 1
    assert sleeps == []


# --- stream ---


def test_stream_retries_while_nothing_was_yielded() -> None:
    sleeps: list[float] = []
    stream = FlakyStream([TransientLLMError("connection refused")], ["Hel", "lo"])

    assert list(policy(sleeps).stream(stream.open)) == ["Hel", "lo"]

    assert stream.opened == 2
    assert sleeps == [0.25]


def test_stream_never_retries_after_the_first_item() -> None:
    sleeps: list[float] = []
    stream = FlakyStream(["Hel", TransientLLMError("connection reset")], ["Hello"])
    events = policy(sleeps).stream(stream.open)

    assert next(events) == "Hel"
    with pytest.raises(TransientLLMError, match="connection reset"):
        next(events)

    assert stream.opened == 1  # the second attempt, "Hello", was never started
    assert sleeps == []


def test_stream_does_not_open_before_iteration() -> None:
    stream = FlakyStream(["Hi"])

    events = policy([]).stream(stream.open)

    assert stream.opened == 0
    assert list(events) == ["Hi"]


# --- backoff ---


@pytest.mark.parametrize(
    ("retry", "ceiling"), [(1, 0.5), (2, 1.0), (3, 2.0), (4, 4.0), (5, 8.0), (6, 8.0)]
)
def test_delay_is_a_random_point_below_a_doubling_ceiling_capped_at_max(
    retry: int, ceiling: float
) -> None:
    for rand in (0.0, 0.5, 0.999):
        assert RetryPolicy(rand=lambda r=rand: r).delay(retry) == pytest.approx(rand * ceiling)
