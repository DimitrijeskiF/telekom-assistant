"""Retrying transient model-call failures: a few attempts, with exponential backoff and full jitter
between them.

Provider-neutral: a provider only decides which of its errors are TransientLLMError. Every other
error fails at once, because the same request would fail the same way again."""

import logging
import random
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass

from ai_service.llm.provider import TransientLLMError

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RetryPolicy:
    """`sleep` and `rand` are injectable, so tests run instantly and know the exact delays."""

    max_attempts: int = 3  # the first call included
    base_delay_s: float = 0.5
    max_delay_s: float = 8.0
    sleep: Callable[[float], None] = time.sleep
    rand: Callable[[], float] = random.random  # uniform in [0, 1)

    def delay(self, retry: int) -> float:
        """Seconds to wait before retry number `retry` (1 is the second attempt).

        The ceiling doubles with every retry (base_delay_s, 2x, 4x, ... up to max_delay_s), and the
        wait is a uniformly random point below it ("full jitter"). Without the randomness, clients
        that failed together (a server restart, a rate limit) would all retry at the same moments
        and hit the server in waves; with it they spread out over the whole interval."""
        return self.rand() * min(self.max_delay_s, self.base_delay_s * 2 ** (retry - 1))

    def call[T](self, fn: Callable[[], T]) -> T:
        """Return fn(), calling it again after a TransientLLMError, up to max_attempts times in
        all. Re-raises the last error when every attempt failed."""
        attempt = 1
        while True:
            try:
                return fn()
            except TransientLLMError as exc:
                if attempt >= self.max_attempts:
                    raise
                self._wait(attempt, exc)
            attempt += 1

    def stream[T](self, open_stream: Callable[[], Iterator[T]]) -> Iterator[T]:
        """Yield what open_stream() yields, opening a new stream after a TransientLLMError, but
        only while nothing has been yielded yet.

        Once the caller has an item, a retry would start the reply over: the caller would get the
        first attempt's text followed by a second, different reply. So from the first item on, a
        failure is raised as it is."""
        attempt = 1
        while True:
            yielded = False
            try:
                for item in open_stream():
                    yielded = True
                    yield item
                return
            except TransientLLMError as exc:
                if yielded or attempt >= self.max_attempts:
                    raise
                self._wait(attempt, exc)
            attempt += 1

    def _wait(self, attempt: int, exc: TransientLLMError) -> None:
        delay = self.delay(attempt)
        logger.warning(
            "model call failed (attempt %d of %d), retrying in %.2f s: %s",
            attempt,
            self.max_attempts,
            delay,
            exc,
        )
        self.sleep(delay)
