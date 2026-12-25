from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace
from typing import Any, cast

import openai
from openai.types.chat import ChatCompletion

from marsha.config import is_local_backend, resolve_model, resolve_strong_model
from marsha.log import log, progress
from marsha.llm_client import get_client, using_chatgpt_auth, using_codex_access_token
from marsha.mappers.base import (
    BaseMapper, ContextOverflowError, DEFAULT_LLM_RETRIES,
    MAX_EMPTY_RESPONSE_RETRIES, is_transient_http_error, wait_for_llm_retry)
from marsha.stats import (ensure_price_limit, ensure_usage_available,
                          record_usage, stats)
from marsha.utils import prettify_time_delta

# Get time at startup to make human legible "start times" in the logs
t0: float = time.time()

_TRANSIENT_OPENAI_ERRORS = (
    openai.APIConnectionError, openai.APITimeoutError, openai.RateLimitError)


def _is_transient_openai_error(error: Exception) -> bool:
    return isinstance(error, _TRANSIENT_OPENAI_ERRORS) or is_transient_http_error(error)


def uses_completion_tokens(model: str) -> bool:
    # Reasoning models reject max_tokens and require max_completion_tokens. GPT-5, GPT-5.6 and
    # GPT-6 are all reasoning models (gpt-5.6-*/gpt-6-* do not match the 'gpt-5' prefix, so the
    # gpt-6 family is listed explicitly).
    return (model.startswith('gpt-5') or model.startswith('gpt-6')
            or model.startswith('o'))


async def retry_chat_completion(query: dict[str, Any], model: str | None = None,
                                max_tries: int = DEFAULT_LLM_RETRIES + 1,
                                n_results: int = 1, label: str | None = None) -> ChatCompletion:
    # get_client returns a provider-union; this mapper is only constructed for the OpenAI
    # provider (see mappers.get_mapper), so the concrete client is always an AsyncOpenAI here.
    client = cast(openai.AsyncOpenAI, get_client())
    if model is None:
        model = resolve_model()
    label = label or 'llm'
    t1 = time.time()
    query['model'] = model
    query['n'] = n_results
    if 'max_tokens' in query and uses_completion_tokens(model):
        query['max_completion_tokens'] = query.pop('max_tokens')
    log(f'-> {label}: request sent (model={model}, n={n_results})')
    empty_response_retries = 0
    attempt = 0
    while True:
        attempt += 1
        ensure_price_limit(query['model'])
        try:
            out = cast(ChatCompletion, await client.chat.completions.create(**query))
        except openai.BadRequestError as e:
            if getattr(e, 'code', None) == 'context_length_exceeded':
                # A context overflow is a prompt-size problem, not a transient one. On a real
                # OpenAI backend the larger strong model may fit it, so try that once; otherwise
                # (a local backend, or already on the strong model) surface it so the caller can
                # compact the prompt rather than retry a prompt that cannot fit.
                if not is_local_backend() and query['model'] != resolve_strong_model():
                    query['model'] = resolve_strong_model()
                    continue
                raise ContextOverflowError(
                    f'prompt exceeds context window: {e}')
            if not _is_transient_openai_error(e) or attempt >= max_tries:
                raise
            await wait_for_llm_retry(attempt, max_tries - 1, label, e)
        except Exception as e:
            if not _is_transient_openai_error(e) or attempt >= max_tries:
                raise
            await wait_for_llm_retry(attempt, max_tries - 1, label, e)
        else:
            t2 = time.time()
            total_tokens = out.usage.total_tokens if out.usage is not None else 9001
            # OpenAI caches request prefixes automatically (no markers); the response reports
            # how much of this request's input came from the cache at the discounted price.
            # prompt_tokens INCLUDES the cached portion.
            cached_tokens = 0
            if out.usage is not None:
                details = getattr(out.usage, 'prompt_tokens_details', None)
                cached_tokens = getattr(details, 'cached_tokens', 0) or 0
                record_usage(query['model'], out.usage.prompt_tokens,
                             out.usage.completion_tokens, cached_tokens=cached_tokens)
            else:
                ensure_usage_available()
            contents = [choice.message.content for choice in out.choices]
            empty = not contents or all(
                not isinstance(content, str) or not content.strip()
                for content in contents)
            if empty and empty_response_retries < MAX_EMPTY_RESPONSE_RETRIES:
                empty_response_retries += 1
                finish_reasons = ','.join(
                    str(choice.finish_reason) for choice in out.choices)
                log(f'<= {label}: empty completion (model={query["model"]}, '
                    f'finish_reason={finish_reasons or "no choices"}); retry '
                    f'{empty_response_retries}/{MAX_EMPTY_RESPONSE_RETRIES}')
                continue
            progress(f'Chat query took {prettify_time_delta(t2 - t1)}, '
                     f'started at {prettify_time_delta(t1 - t0)}, '
                     f'ms/chars = {(t2 - t1) * 1000 / total_tokens}')
            if out.usage is not None and cached_tokens:
                log(f'<= {label}: done in {prettify_time_delta(t2 - t1)} '
                    f'(model={query["model"]}, cached {cached_tokens:,}/{out.usage.prompt_tokens:,} '
                    f'input tokens)')
            else:
                log(f'<= {label}: done in {prettify_time_delta(t2 - t1)} '
                    f'(model={query["model"]})')
            return out
        if max_tries == 0:
            raise Exception('Could not execute chat completion')


def _to_responses_input_item(message: dict[str, Any]) -> dict[str, Any]:
    # Marsha conversations only ever contain user/assistant text (the tool interface is a
    # prompt-level fake terminal, not API tool calls). Assistant turns use output_text
    # parts, the Responses API's shape for prior assistant messages.
    content = message.get('content')
    text = content if isinstance(content, str) else str(content)
    if message.get('role') == 'assistant':
        return {'role': 'assistant',
                'content': [{'type': 'output_text', 'text': text}]}
    return {'role': 'user', 'content': [{'type': 'input_text', 'text': text}]}


def _response_output_text(response: Any) -> str:
    """Return Responses text without gluing distinct output messages together.

    The SDK's ``output_text`` convenience property concatenates every output message's text with
    ``""``. If one item ends in prose and the next starts with a protocol command, that produces
    ``behavior.$ git ...``: neither valid prose nor a command on its own line. Preserve a newline
    at the item boundary while keeping the parts within each item byte-for-byte unchanged.
    """
    fallback = cast(str, response.output_text)
    output = getattr(response, 'output', None)
    if not isinstance(output, (list, tuple)):
        return fallback
    messages: list[str] = []
    for item in output:
        if getattr(item, 'type', None) != 'message':
            continue
        content = getattr(item, 'content', None)
        if not isinstance(content, (list, tuple)):
            continue
        texts = [part.text for part in content
                 if getattr(part, 'type', None) == 'output_text'
                 and isinstance(getattr(part, 'text', None), str)]
        if texts:
            messages.append(''.join(texts))
    return '\n'.join(messages) if messages else fallback


async def _retry_one_response(query: dict[str, Any], model: str, max_tries: int,
                              label: str, codex_backend: bool = False) -> Any:
    # One Responses API candidate with the same retry/escalation/usage-accounting behavior
    # as retry_chat_completion. The returned object is a lightweight shim (model,
    # output_text, usage) shaped for stats.stage_update, which reads
    # usage.prompt_tokens/completion_tokens and the cached slice. On the Codex backend
    # the request must stream (stream=false is rejected with "Stream must be set to
    # true"), so the SDK's streaming helper collects the final response instead.
    client = cast(openai.AsyncOpenAI, get_client())
    log(f'-> {label}: request sent (model={model})')
    t1 = time.time()
    empty_response_retries = 0
    attempt = 0
    while True:
        attempt += 1
        ensure_price_limit(model)
        try:
            if codex_backend:
                async with client.responses.stream(model=model, **query) as stream:
                    out = await stream.get_final_response()
            else:
                out = await client.responses.create(model=model, **query)
        except openai.BadRequestError as e:
            if getattr(e, 'code', None) == 'context_length_exceeded':
                # Same escalation as the chat path (a ChatGPT sign-in is never a local
                # backend, so the strong model is always reachable here).
                if not is_local_backend() and model != resolve_strong_model():
                    model = resolve_strong_model()
                    continue
                raise ContextOverflowError(
                    f'prompt exceeds context window: {e}')
            if not _is_transient_openai_error(e) or attempt >= max_tries:
                raise
            await wait_for_llm_retry(attempt, max_tries - 1, label, e)
        except Exception as e:
            if not _is_transient_openai_error(e) or attempt >= max_tries:
                raise
            await wait_for_llm_retry(attempt, max_tries - 1, label, e)
        else:
            t2 = time.time()
            usage = getattr(out, 'usage', None)
            total_tokens = usage.total_tokens if usage is not None else 9001
            cached_tokens = 0
            input_tokens = output_tokens = 0
            if usage is not None:
                details = getattr(usage, 'input_tokens_details', None)
                cached_tokens = getattr(details, 'cached_tokens', 0) or 0
                input_tokens = usage.input_tokens
                output_tokens = usage.output_tokens
                record_usage(model, input_tokens, output_tokens,
                             cached_tokens=cached_tokens)
            else:
                ensure_usage_available()
            content = _response_output_text(out)
            if (not isinstance(content, str) or not content.strip()) \
                    and empty_response_retries < MAX_EMPTY_RESPONSE_RETRIES:
                empty_response_retries += 1
                log(f'<= {label}: empty response (model={model}); retry '
                    f'{empty_response_retries}/{MAX_EMPTY_RESPONSE_RETRIES}')
                continue
            progress(f'Chat query took {prettify_time_delta(t2 - t1)}, '
                     f'started at {prettify_time_delta(t1 - t0)}, '
                     f'ms/chars = {(t2 - t1) * 1000 / total_tokens}')
            if usage is not None and cached_tokens:
                log(f'<= {label}: done in {prettify_time_delta(t2 - t1)} '
                    f'(model={model}, cached {cached_tokens:,}/{input_tokens:,} '
                    'input tokens)')
            else:
                log(f'<= {label}: done in {prettify_time_delta(t2 - t1)} '
                    f'(model={model})')
            return SimpleNamespace(
                model=model,
                output_text=content,
                usage=SimpleNamespace(
                    prompt_tokens=input_tokens,
                    completion_tokens=output_tokens,
                    total_tokens=total_tokens,
                    prompt_tokens_details=SimpleNamespace(
                        cached_tokens=cached_tokens)) if usage is not None else None)


async def retry_responses_completion(query: dict[str, Any], model: str | None = None,
                                     max_tries: int = DEFAULT_LLM_RETRIES + 1,
                                     n_results: int = 1, label: str | None = None,
                                     codex_backend: bool = False) -> list[Any]:
    """Responses API analog of retry_chat_completion, used when running on a ChatGPT
    account sign-in or a Codex access token: both reference implementations (OpenCode,
    Pi) drive these credentials through the Responses API, and the subscription's models
    are not guaranteed to accept Chat Completions. The API has no multi-candidate `n`, so
    n_results fans out into that many concurrent requests. Returns one result object
    (model, output_text, usage) per candidate, in order."""
    if model is None:
        model = resolve_model()
    label = label or 'llm'
    if n_results <= 1:
        return [await _retry_one_response(query, model, max_tries, label, codex_backend)]
    return list(await asyncio.gather(*(
        _retry_one_response(dict(query), model, max_tries, label, codex_backend)
        for _ in range(n_results))))


class ChatGPTMapper(BaseMapper):
    """ChatGPT-based mapper class"""

    system: str
    model: str | None
    max_tokens: int | None
    reasoning_effort: str | None
    seed: int | None
    max_retries: int
    n_results: int
    stats_stage: str | None
    cache_stable_prefix: int

    def __init__(self, system: str, model: str | None = None, max_tokens: int | None = None,
                 reasoning_effort: str | None = None, seed: int | None = None,
                 max_retries: int = DEFAULT_LLM_RETRIES,
                 n_results: int = 1, stats_stage: str | None = None,
                 label: str | None = None, cache_stable_prefix: int = 0) -> None:
        BaseMapper.__init__(self)
        self.system = system
        self.model = model
        self.max_tokens = max_tokens
        self.reasoning_effort = reasoning_effort
        self.seed = seed
        self.max_retries = max_retries
        self.n_results = n_results
        self.stats_stage = stats_stage
        self.label = label
        # Accepted for signature parity with ClaudeMapper (which marks the stable prefix with
        # an explicit cache breakpoint). OpenAI caches request prefixes automatically, so no
        # marker is needed and this is intentionally unused here.
        self.cache_stable_prefix = cache_stable_prefix

    async def transform(self, user_request: Any) -> Any:
        # A bare string is a single user message; a list of {'role', 'content'}
        # dicts is a whole prior conversation (the tool-use follow-up calls).
        if isinstance(user_request, str):
            user_request = [{'role': 'user', 'content': user_request}]
        if using_codex_access_token():
            return await self._transform_responses(user_request, codex_backend=True)
        if using_chatgpt_auth():
            return await self._transform_responses(user_request, codex_backend=False)
        query_obj: dict[str, Any] = {
            'messages': [{
                'role': 'system',
                'content': self.system,
            }] + user_request,
        }
        if self.max_tokens is not None:
            query_obj['max_tokens'] = self.max_tokens
        if self.reasoning_effort is not None:
            query_obj['reasoning_effort'] = self.reasoning_effort
        if self.seed is not None:
            # Best-effort reproducibility. Some reasoning models (gpt-5-mini) ignore it; the
            # parameter is harmless where it is not honored.
            query_obj['seed'] = self.seed
        res = await retry_chat_completion(
            query_obj, self.model, self.max_retries + 1, self.n_results, self.label)

        if self.stats_stage is not None:
            stats.stage_update(self.stats_stage, [res])

        return [choice.message.content for choice in res.choices] if self.n_results > 1 else res.choices[0].message.content

    async def _transform_responses(self, user_request: list[dict[str, Any]],
                                   codex_backend: bool) -> Any:
        # The ChatGPT account sign-in and Codex access token paths speak the Responses
        # API (see retry_responses_completion) instead of Chat Completions.
        query_obj: dict[str, Any] = {
            'instructions': self.system,
            'input': [_to_responses_input_item(message) for message in user_request],
            # Nothing is persisted server-side (matching how Pi treats these tokens);
            # reasoning is never fed back across calls, so encrypted reasoning content
            # is not requested.
            'store': False,
        }
        if self.max_tokens is not None and not codex_backend:
            # The Codex backend rejects a requested output limit, so it is only sent to
            # the regular Responses API.
            query_obj['max_output_tokens'] = self.max_tokens
        if self.reasoning_effort is not None:
            query_obj['reasoning'] = {'effort': self.reasoning_effort}
        # The Responses API has no `seed`; best-effort reproducibility is unavailable on
        # this path.
        results = await retry_responses_completion(
            query_obj, self.model, self.max_retries + 1, self.n_results, self.label,
            codex_backend=codex_backend)
        if self.stats_stage is not None:
            stats.stage_update(self.stats_stage, results)
        contents = [result.output_text for result in results]
        return contents if self.n_results > 1 else contents[0]
