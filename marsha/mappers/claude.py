from __future__ import annotations

import asyncio
import time
from typing import Any, cast

import anthropic
from anthropic.types import Message

from marsha.config import resolve_model, resolve_strong_model
from marsha.log import log, progress
from marsha.llm_client import get_client
from marsha.mappers.base import (
    BaseMapper, ContextOverflowError, DEFAULT_LLM_RETRIES,
    MAX_EMPTY_RESPONSE_RETRIES, is_transient_http_error, wait_for_llm_retry)
from marsha.stats import (ensure_price_limit, max_price_enabled,
                          record_usage, stats)
from marsha.utils import prettify_time_delta

# Get time at startup to make human legible "start times" in the logs
t0: float = time.time()

_TRANSIENT_ANTHROPIC_ERRORS = (
    anthropic.APIConnectionError, anthropic.APITimeoutError, anthropic.RateLimitError)


def _is_transient_anthropic_error(error: Exception) -> bool:
    return isinstance(error, _TRANSIENT_ANTHROPIC_ERRORS) or is_transient_http_error(error)

# Anthropic requires max_tokens on every request; use this budget when the
# caller did not specify one
DEFAULT_MAX_TOKENS = 32768


class Usage():
    """OpenAI-shaped usage so stats.py can consume both providers. prompt_tokens is the
    TRUE input total (base + cache reads + cache writes); the cache slices are broken out
    separately because the provider bills them at discounted (read) and premium (write)
    prices. On Anthropic, usage.input_tokens EXCLUDES the cache tokens."""

    prompt_tokens: int
    completion_tokens: int
    cache_read_tokens: int
    cache_write_tokens: int

    def __init__(self, prompt_tokens: int, completion_tokens: int,
                 cache_read_tokens: int = 0, cache_write_tokens: int = 0) -> None:
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
        self.cache_read_tokens = cache_read_tokens
        self.cache_write_tokens = cache_write_tokens


class NormalizedResponse():
    """OpenAI-shaped response so stats.py can consume both providers"""

    model: str
    usage: Usage

    def __init__(self, model: str, usage: Usage) -> None:
        self.model = model
        self.usage = usage


def normalize_response(res: Message) -> NormalizedResponse:
    total_in, cache_read, cache_write = cache_slices(res.usage)
    return NormalizedResponse(res.model, Usage(
        total_in, res.usage.output_tokens, cache_read, cache_write))


def cache_slices(usage: Any) -> tuple[int, int, int]:
    """(true input total, cache-read tokens, cache-write tokens) from a raw Anthropic usage
    object. input_tokens excludes the cache tokens, so the true total sums all three."""
    cache_read = getattr(usage, 'cache_read_input_tokens', 0) or 0
    cache_write = getattr(usage, 'cache_creation_input_tokens', 0) or 0
    return (usage.input_tokens + cache_read + cache_write, cache_read, cache_write)


def response_text(res: Message) -> str:
    return ''.join(block.text for block in res.content if block.type == 'text')


async def retry_message_create(query: dict[str, Any], model: str | None = None,
                               max_tries: int = DEFAULT_LLM_RETRIES + 1,
                               label: str | None = None) -> Message:
    # get_client returns a provider-union; this mapper is only constructed for the Anthropic
    # provider (see mappers.get_mapper), so the concrete client is always an AsyncAnthropic here.
    client = cast(anthropic.AsyncAnthropic, get_client())
    if model is None:
        model = resolve_model()
    label = label or 'llm'
    t1 = time.time()
    query['model'] = model
    if 'max_tokens' not in query:
        query['max_tokens'] = DEFAULT_MAX_TOKENS
    log(f'-> {label}: request sent (model={model})')
    empty_response_retries = 0
    attempt = 0
    while True:
        attempt += 1
        ensure_price_limit(query['model'])
        try:
            # Streaming is required by the API for requests that may take long
            async with client.messages.stream(**query) as stream:
                out = await stream.get_final_message()
        except anthropic.BadRequestError as e:
            message = str(getattr(getattr(e, 'error', None), 'message', ''))
            if 'too long' in message or 'context' in message.lower():
                # A context overflow is a prompt-size problem, not a transient one. Try the
                # larger strong model once; if that cannot fit either, surface it so the caller
                # can compact the prompt rather than retry a prompt that cannot fit.
                if query['model'] != resolve_strong_model():
                    query['model'] = resolve_strong_model()
                    continue
                raise ContextOverflowError(
                    f'prompt exceeds context window: {message}')
            if not _is_transient_anthropic_error(e) or attempt >= max_tries:
                raise
            await wait_for_llm_retry(attempt, max_tries - 1, label, e)
        except Exception as e:
            if not _is_transient_anthropic_error(e) or attempt >= max_tries:
                raise
            await wait_for_llm_retry(attempt, max_tries - 1, label, e)
        else:
            text = response_text(out)
            total_in, cache_read, cache_write = cache_slices(out.usage)
            if not text.strip() and empty_response_retries < MAX_EMPTY_RESPONSE_RETRIES:
                empty_response_retries += 1
                record_usage(query['model'], total_in, out.usage.output_tokens,
                             cached_tokens=cache_read, cache_write_tokens=cache_write)
                log(f'<= {label}: empty completion (model={query["model"]}, '
                    f'stop_reason={out.stop_reason or "unknown"}); retry '
                    f'{empty_response_retries}/{MAX_EMPTY_RESPONSE_RETRIES}')
                continue
            t2 = time.time()
            total_tokens = total_in + out.usage.output_tokens
            progress(f'Chat query took {prettify_time_delta(t2 - t1)}, '
                     f'started at {prettify_time_delta(t1 - t0)}, '
                     f'ms/chars = {(t2 - t1) * 1000 / total_tokens}')
            if cache_read:
                log(f'<= {label}: done in {prettify_time_delta(t2 - t1)} '
                    f'(model={query["model"]}, cached {cache_read:,}/{total_in:,} '
                    f'input tokens)')
            else:
                log(f'<= {label}: done in {prettify_time_delta(t2 - t1)} '
                    f'(model={query["model"]})')
            record_usage(query['model'], total_in, out.usage.output_tokens,
                         cached_tokens=cache_read, cache_write_tokens=cache_write)
            return out
        if max_tries == 0:
            raise Exception('Could not execute message creation')


class ClaudeMapper(BaseMapper):
    """Anthropic (Claude)-based mapper class"""

    system: str
    model: str | None
    max_tokens: int | None
    reasoning_effort: str | None
    seed: int | None
    max_retries: int
    n_results: int
    stats_stage: str | None

    def __init__(self, system: str, model: str | None = None, max_tokens: int | None = None,
                 reasoning_effort: str | None = None, seed: int | None = None, max_retries: int = DEFAULT_LLM_RETRIES,
                 n_results: int = 1, stats_stage: str | None = None,
                 label: str | None = None, cache_stable_prefix: int = 0) -> None:
        BaseMapper.__init__(self)
        self.system = system
        self.model = model
        self.max_tokens = max_tokens
        # Anthropic has no reasoning_effort; accepted for signature parity
        self.reasoning_effort = reasoning_effort
        self.seed = seed
        self.max_retries = max_retries
        self.n_results = n_results
        self.stats_stage = stats_stage
        self.label = label
        # When > 0, the first `cache_stable_prefix` messages of the conversation are a
        # byte-stable shared prefix (e.g. a fork's seeded parent transcript, identical across
        # every fork in its batch): the last of them carries a cache breakpoint so sibling
        # forks and later rounds read it at the 0.1x cache price instead of re-prefilling it.
        self.cache_stable_prefix = max(0, cache_stable_prefix)

    async def transform(self, user_request: Any) -> Any:
        # A bare string is a single user message; a list of {'role', 'content'}
        # dicts is a whole prior conversation (the tool-use follow-up calls).
        if isinstance(user_request, str):
            user_request = [{'role': 'user', 'content': user_request}]
        # Anthropic prompt caching is explicit: a cache_control breakpoint marks the end of a
        # cacheable segment. The system prompt is a stable prefix for every request of this
        # mapper, so it always gets one; when a stable message prefix was declared (cache
        # breakpoint at its end), later rounds and sibling mappers sharing it (fork batches)
        # read it from cache at the discounted price.
        system_blocks: list[dict[str, Any]] = [{
            'type': 'text',
            'text': self.system,
            'cache_control': {'type': 'ephemeral'},
        }]
        messages: list[dict[str, Any]] = []
        for i, m in enumerate(user_request):
            m = dict(m)
            if 0 < self.cache_stable_prefix and i == self.cache_stable_prefix - 1:
                m['content'] = [{
                    'type': 'text',
                    'text': m['content'],
                    'cache_control': {'type': 'ephemeral'},
                }]
            messages.append(m)
        query_obj: dict[str, Any] = {
            'system': system_blocks,
            'messages': messages,
        }
        if self.max_tokens is not None:
            query_obj['max_tokens'] = self.max_tokens
        # The Anthropic SDK's stream() does not accept a seed kwarg, so the seed is
        # silently dropped (reproducibility is best-effort on this provider).
        # Anthropic has no n parameter, so fan out one request per result
        if self.n_results > 1:
            if max_price_enabled():
                # Keep capped requests sequential: after each response the next iteration checks
                # the cumulative spend before issuing another billable request.
                reses = []
                for _ in range(self.n_results):
                    reses.append(await retry_message_create(
                        dict(query_obj), self.model, self.max_retries + 1, self.label))
            else:
                reses = list(await asyncio.gather(*[
                    retry_message_create(
                        dict(query_obj), self.model, self.max_retries + 1, self.label)
                    for _ in range(self.n_results)
                ]))
        else:
            reses = [await retry_message_create(query_obj, self.model, self.max_retries + 1, self.label)]

        if self.stats_stage is not None:
            stats.stage_update(self.stats_stage, [
                normalize_response(res) for res in reses])

        texts = [response_text(res) for res in reses]
        return texts if self.n_results > 1 else texts[0]
