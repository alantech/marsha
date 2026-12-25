from __future__ import annotations

import asyncio
from typing import Any

from marsha.log import dump, log
from marsha.stats import check_price_limit

MAX_EMPTY_RESPONSE_RETRIES = 1
# Transient LLM failures get this many retries AFTER the initial attempt. Exponential backoff is
# asynchronous so parallel spec-check/reviewer requests do not block one another while waiting.
DEFAULT_LLM_RETRIES = 3


def retry_backoff_seconds(retry_number: int) -> int:
    return min(2 ** max(0, retry_number - 1), 30)


def is_transient_http_error(error: Exception) -> bool:
    """Connection/timeout failures and retryable HTTP statuses shared by provider SDKs."""
    if isinstance(error, (ConnectionError, TimeoutError)):
        return True
    status = getattr(error, 'status_code', None) or getattr(error, 'status', None)
    return (status in (408, 429)
            or (isinstance(status, int) and status >= 500))


async def wait_for_llm_retry(retry_number: int, max_retries: int, label: str,
                             error: Exception) -> None:
    delay = retry_backoff_seconds(retry_number)
    log(f'<= {label}: transient LLM error ({type(error).__name__}: {error}); '
        f'retry {retry_number}/{max_retries} in {delay}s')
    await asyncio.sleep(delay)


class ContextOverflowError(Exception):
    """Raised when a request is rejected because it exceeds the model's context window. This is a
    property of the prompt size (not a transient error), so callers should shrink the prompt
    rather than retry it verbatim."""


class BaseMapper():
    """Semi-abstract base for 'mappers' in Marsha"""

    check_retries: int
    output: Any
    label: str | None

    def __init__(self) -> None:
        self.check_retries = 3
        self.output = None
        self.label = 'llm'

    async def transform(self, i: Any) -> Any:
        raise Exception('Not implemented')

    async def check(self) -> Any:
        # Define a check if you want, but not necessary
        return self.output

    async def run(self, i: Any) -> Any:
        # Every LLM call funnels through here, so this is the single place to capture the full
        # input/output transcript for the --trace-full level.
        label = getattr(self, 'label', None) or 'llm'
        dump(f'{label}: request', i)
        try:
            self.output = await self.transform(i)
        except Exception as e:
            # TODO: Log the error before re-raise?
            raise e
        dump(f'{label}: response', self.output)
        check_price_limit()

        iters = self.check_retries
        while iters > 0:
            try:
                o = await self.check()
                return o
            except Exception:
                # Using the exception here as flow control
                iters = iters - 1

        raise Exception('Transformer failed to converge')
