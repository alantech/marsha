"""Tests for provider mapper retry and usage-accounting behavior."""
from __future__ import annotations

import asyncio
from collections.abc import Generator
from typing import Any
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import anthropic
import httpx2
import openai

from marsha.mappers import chatgpt, claude
from marsha import stats


@pytest.fixture(autouse=True)
def reset_usage() -> Generator[None, None, None]:
    stats.begin_invocation(None)
    yield
    stats.begin_invocation(None)


def test_chatgpt_usage_is_attributed_to_context_fallback_model() -> None:
    class ContextOverflow(Exception):
        code = 'context_length_exceeded'

    models: list[str] = []

    async def create(**query: object) -> SimpleNamespace:
        models.append(str(query['model']))
        if len(models) == 1:
            raise ContextOverflow('prompt too long')
        return SimpleNamespace(
            choices=[SimpleNamespace(
                message=SimpleNamespace(content='answer'), finish_reason='stop')],
            usage=SimpleNamespace(total_tokens=3, prompt_tokens=2, completion_tokens=1))

    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    with patch.object(chatgpt, 'get_client', return_value=client), \
            patch.object(chatgpt, 'is_local_backend', return_value=False), \
            patch.object(chatgpt, 'resolve_strong_model', return_value='gpt-5'), \
            patch('marsha.mappers.chatgpt.time.sleep'), \
            patch('marsha.mappers.chatgpt.openai.BadRequestError', ContextOverflow), \
            patch('marsha.mappers.chatgpt.record_usage') as record:
        asyncio.run(chatgpt.retry_chat_completion({}, model='gpt-5-mini'))

    assert models == ['gpt-5-mini', 'gpt-5']
    record.assert_called_once_with('gpt-5', 2, 1, cached_tokens=0)


def test_chatgpt_retries_empty_completion_and_records_both_responses() -> None:
    calls: list[bool] = []

    async def create(**_query: object) -> SimpleNamespace:
        calls.append(True)
        content = '' if len(calls) == 1 else 'answer'
        return SimpleNamespace(
            choices=[SimpleNamespace(
                message=SimpleNamespace(content=content), finish_reason='stop')],
            usage=SimpleNamespace(total_tokens=3, prompt_tokens=2, completion_tokens=1))

    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    with patch.object(chatgpt, 'get_client', return_value=client), \
            patch('marsha.mappers.chatgpt.record_usage') as record:
        result = asyncio.run(chatgpt.ChatGPTMapper(system='system').run('prompt'))

    assert result == 'answer'
    assert len(calls) == 2
    assert record.call_count == 2


def test_chatgpt_uses_chat_completions_without_a_sign_in() -> None:
    captured: list[dict[str, Any]] = []

    async def create(**query: object) -> SimpleNamespace:
        captured.append(dict(query))
        return SimpleNamespace(
            choices=[SimpleNamespace(
                message=SimpleNamespace(content='answer'), finish_reason='stop')],
            usage=SimpleNamespace(total_tokens=3, prompt_tokens=2, completion_tokens=1))

    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    with patch.object(chatgpt, 'get_client', return_value=client), \
            patch.object(chatgpt, 'using_chatgpt_auth', return_value=False), \
            patch.object(chatgpt, 'using_codex_access_token', return_value=False), \
            patch('marsha.mappers.chatgpt.record_usage'):
        result = asyncio.run(
            chatgpt.ChatGPTMapper(system='system', model='gpt-6-luna').run('prompt'))

    assert result == 'answer'
    assert captured[0]['messages'] == [
        {'role': 'system', 'content': 'system'},
        {'role': 'user', 'content': 'prompt'}]


def test_chatgpt_sign_in_maps_request_to_responses_api() -> None:
    captured: list[dict[str, Any]] = []

    async def create(**query: object) -> SimpleNamespace:
        captured.append(dict(query))
        return SimpleNamespace(
            output_text='answer',
            usage=SimpleNamespace(
                input_tokens=2, output_tokens=1, total_tokens=3,
                input_tokens_details=SimpleNamespace(cached_tokens=0)))

    client = SimpleNamespace(responses=SimpleNamespace(create=create))
    with patch.object(chatgpt, 'get_client', return_value=client), \
            patch.object(chatgpt, 'using_chatgpt_auth', return_value=True), \
            patch.object(chatgpt, 'using_codex_access_token', return_value=False), \
            patch('marsha.mappers.chatgpt.record_usage') as record:
        mapper = chatgpt.ChatGPTMapper(
            system='system', model='gpt-6-luna', max_tokens=4096,
            reasoning_effort='high')
        result = asyncio.run(mapper.run([
            {'role': 'user', 'content': 'first'},
            {'role': 'assistant', 'content': 'draft'},
            {'role': 'user', 'content': 'second'},
        ]))

    assert result == 'answer'
    query = captured[0]
    assert query['model'] == 'gpt-6-luna'
    assert query['instructions'] == 'system'
    assert query['input'] == [
        {'role': 'user', 'content': [{'type': 'input_text', 'text': 'first'}]},
        {'role': 'assistant', 'content': [{'type': 'output_text', 'text': 'draft'}]},
        {'role': 'user', 'content': [{'type': 'input_text', 'text': 'second'}]}]
    assert query['store'] is False
    assert query['max_output_tokens'] == 4096
    assert query['reasoning'] == {'effort': 'high'}
    record.assert_called_once_with('gpt-6-luna', 2, 1, cached_tokens=0)


def test_chatgpt_sign_in_fans_out_n_candidates() -> None:
    calls: list[bool] = []

    async def create(**_query: object) -> SimpleNamespace:
        calls.append(True)
        return SimpleNamespace(output_text=f'answer-{len(calls)}', usage=None)

    client = SimpleNamespace(responses=SimpleNamespace(create=create))
    with patch.object(chatgpt, 'get_client', return_value=client), \
            patch.object(chatgpt, 'using_chatgpt_auth', return_value=True), \
            patch.object(chatgpt, 'using_codex_access_token', return_value=False):
        result = asyncio.run(chatgpt.ChatGPTMapper(
            system='system', model='gpt-6-luna', n_results=3).run('prompt'))

    assert result == ['answer-1', 'answer-2', 'answer-3']
    assert len(calls) == 3


def test_chatgpt_sign_in_escalates_context_overflow_to_strong_model() -> None:
    class ContextOverflow(Exception):
        code = 'context_length_exceeded'

    models: list[str] = []

    async def create(**query: object) -> SimpleNamespace:
        models.append(str(query['model']))
        if len(models) == 1:
            raise ContextOverflow('prompt too long')
        return SimpleNamespace(
            output_text='answer',
            usage=SimpleNamespace(
                input_tokens=2, output_tokens=1, total_tokens=3,
                input_tokens_details=SimpleNamespace(cached_tokens=0)))

    client = SimpleNamespace(responses=SimpleNamespace(create=create))
    with patch.object(chatgpt, 'get_client', return_value=client), \
            patch.object(chatgpt, 'using_chatgpt_auth', return_value=True), \
            patch.object(chatgpt, 'using_codex_access_token', return_value=False), \
            patch.object(chatgpt, 'is_local_backend', return_value=False), \
            patch.object(chatgpt, 'resolve_strong_model', return_value='gpt-5.6-terra'), \
            patch('marsha.mappers.chatgpt.time.sleep'), \
            patch('marsha.mappers.chatgpt.openai.BadRequestError', ContextOverflow), \
            patch('marsha.mappers.chatgpt.record_usage') as record:
        result = asyncio.run(
            chatgpt.ChatGPTMapper(system='system', model='gpt-6-luna').run('prompt'))

    assert result == 'answer'
    assert models == ['gpt-6-luna', 'gpt-5.6-terra']
    record.assert_called_once_with('gpt-5.6-terra', 2, 1, cached_tokens=0)


def test_codex_access_token_streams_and_omits_output_limit() -> None:
    captured: list[dict[str, Any]] = []

    class FakeStream:
        async def __aenter__(self) -> FakeStream:
            return self

        async def __aexit__(self, *_args: object) -> None:
            return None

        async def get_final_response(self) -> SimpleNamespace:
            return SimpleNamespace(
                output_text='answer',
                usage=SimpleNamespace(
                    input_tokens=2, output_tokens=1, total_tokens=3,
                    input_tokens_details=SimpleNamespace(cached_tokens=0)))

    def stream(**query: object) -> FakeStream:
        captured.append(dict(query))
        return FakeStream()

    client = SimpleNamespace(responses=SimpleNamespace(stream=stream))
    with patch.object(chatgpt, 'get_client', return_value=client), \
            patch.object(chatgpt, 'using_codex_access_token', return_value=True), \
            patch.object(chatgpt, 'using_chatgpt_auth', return_value=False), \
            patch('marsha.mappers.chatgpt.record_usage') as record:
        result = asyncio.run(chatgpt.ChatGPTMapper(
            system='system', model='gpt-6-luna', max_tokens=4096).run('prompt'))

    assert result == 'answer'
    assert captured[0]['instructions'] == 'system'
    assert captured[0]['store'] is False
    # The Codex backend rejects a requested output limit.
    assert 'max_output_tokens' not in captured[0]
    record.assert_called_once_with('gpt-6-luna', 2, 1, cached_tokens=0)


def test_responses_output_preserves_message_item_boundaries() -> None:
    # SDK output_text flattens separate messages with no separator. Marsha must retain a newline
    # so a prose item and a command item cannot become the invalid form `behavior.$ git ...`.
    class FakeStream:
        async def __aenter__(self) -> FakeStream:
            return self

        async def __aexit__(self, *_args: object) -> None:
            return None

        async def get_final_response(self) -> SimpleNamespace:
            return SimpleNamespace(
                output_text='Inspecting behavior.$ list-tree',
                output=[
                    SimpleNamespace(type='message', content=[
                        SimpleNamespace(type='output_text', text='Inspecting behavior.')]),
                    SimpleNamespace(type='message', content=[
                        SimpleNamespace(type='output_text', text='$ list-tree')]),
                ],
                usage=SimpleNamespace(
                    input_tokens=2, output_tokens=1, total_tokens=3,
                    input_tokens_details=SimpleNamespace(cached_tokens=0)))

    client = SimpleNamespace(
        responses=SimpleNamespace(stream=lambda **_query: FakeStream()))
    with patch.object(chatgpt, 'get_client', return_value=client), \
            patch.object(chatgpt, 'using_codex_access_token', return_value=True), \
            patch.object(chatgpt, 'using_chatgpt_auth', return_value=False), \
            patch('marsha.mappers.chatgpt.record_usage'):
        result = asyncio.run(chatgpt.ChatGPTMapper(
            system='system', model='gpt-6-luna').run('prompt'))

    assert result == 'Inspecting behavior.\n$ list-tree'


def test_claude_usage_is_attributed_to_context_fallback_model() -> None:
    class ContextOverflow(Exception):
        def __init__(self) -> None:
            self.error = SimpleNamespace(message='prompt too long')

    models: list[str] = []

    class Stream:
        async def __aenter__(self) -> Stream:
            return self

        async def __aexit__(self, *_args: object) -> None:
            return None

        async def get_final_message(self) -> SimpleNamespace:
            return SimpleNamespace(
                content=[SimpleNamespace(type='text', text='answer')],
                usage=SimpleNamespace(input_tokens=2, output_tokens=1),
                stop_reason='end_turn')

    class Messages:
        def stream(self, **query: object) -> Stream:
            models.append(str(query['model']))
            if len(models) == 1:
                raise ContextOverflow()
            return Stream()

    client = SimpleNamespace(messages=Messages())
    with patch.object(claude, 'get_client', return_value=client), \
            patch.object(claude, 'resolve_strong_model', return_value='claude-opus-5'), \
            patch('marsha.mappers.claude.time.sleep'), \
            patch('marsha.mappers.claude.anthropic.BadRequestError', ContextOverflow), \
            patch('marsha.mappers.claude.record_usage') as record:
        asyncio.run(claude.retry_message_create({}, model='claude-sonnet-5'))

    assert models == ['claude-sonnet-5', 'claude-opus-5']
    record.assert_called_once_with('claude-opus-5', 2, 1, cached_tokens=0,
                                   cache_write_tokens=0)


def test_claude_retries_empty_completion_and_records_both_responses() -> None:
    calls: list[bool] = []

    class Stream:
        async def __aenter__(self) -> Stream:
            return self

        async def __aexit__(self, *_args: object) -> None:
            return None

        async def get_final_message(self) -> SimpleNamespace:
            text = '' if len(calls) == 1 else 'answer'
            return SimpleNamespace(
                content=[SimpleNamespace(type='text', text=text)],
                stop_reason='end_turn',
                usage=SimpleNamespace(input_tokens=2, output_tokens=1),
                model='claude-sonnet-5')

    class Messages:
        def stream(self, **_query: object) -> Stream:
            calls.append(True)
            return Stream()

    client = SimpleNamespace(messages=Messages())
    with patch.object(claude, 'get_client', return_value=client), \
            patch('marsha.mappers.claude.record_usage') as record:
        result = asyncio.run(claude.ClaudeMapper(system='system').run('prompt'))

    assert result == 'answer'
    assert len(calls) == 2
    assert record.call_count == 2


def test_chatgpt_records_cached_input_tokens() -> None:
    async def create(**_query: object) -> SimpleNamespace:
        return SimpleNamespace(
            choices=[SimpleNamespace(
                message=SimpleNamespace(content='answer'), finish_reason='stop')],
            usage=SimpleNamespace(total_tokens=1024, prompt_tokens=1024,
                                  completion_tokens=0,
                                  prompt_tokens_details=SimpleNamespace(
                                      cached_tokens=512)))

    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    with patch.object(chatgpt, 'get_client', return_value=client), \
            patch('marsha.mappers.chatgpt.record_usage') as record:
        asyncio.run(chatgpt.retry_chat_completion({}, model='gpt-6-luna'))

    record.assert_called_once_with('gpt-6-luna', 1024, 0, cached_tokens=512)


def test_chatgpt_mapper_accepts_cache_stable_prefix() -> None:
    # OpenAI caches prefixes automatically; the kwarg exists for get_mapper signature parity.
    m = chatgpt.ChatGPTMapper(system='system', cache_stable_prefix=4)
    assert m.cache_stable_prefix == 4


def test_claude_transform_marks_system_and_stable_prefix() -> None:
    queries: list[dict[str, Any]] = []

    class Stream:
        async def __aenter__(self) -> Stream:
            return self

        async def __aexit__(self, *_args: object) -> None:
            return None

        async def get_final_message(self) -> SimpleNamespace:
            return SimpleNamespace(
                content=[SimpleNamespace(type='text', text='answer')],
                usage=SimpleNamespace(input_tokens=2, output_tokens=1),
                stop_reason='end_turn')

    class Messages:
        def stream(self, **query: object) -> Stream:
            queries.append(dict(query))
            return Stream()

    client = SimpleNamespace(messages=Messages())
    with patch.object(claude, 'get_client', return_value=client), \
            patch('marsha.mappers.claude.record_usage'):
        mapper = claude.ClaudeMapper(
            system='SYS', model='claude-sonnet-5', cache_stable_prefix=2)
        asyncio.run(mapper.run([
            {'role': 'user', 'content': 'seed 1'},
            {'role': 'assistant', 'content': 'seed 2'},
            {'role': 'user', 'content': 'instruction'},
        ]))

    assert len(queries) == 1
    q = queries[0]
    # The system prompt always carries a breakpoint (it is stable for this mapper).
    assert q['system'] == [{
        'type': 'text', 'text': 'SYS', 'cache_control': {'type': 'ephemeral'}}]
    # The breakpoint lands on the LAST message of the declared stable prefix; later
    # messages keep their plain string content.
    messages = q['messages']
    assert messages[0]['content'] == 'seed 1'
    assert messages[1]['content'] == [{
        'type': 'text', 'text': 'seed 2', 'cache_control': {'type': 'ephemeral'}}]
    assert messages[2]['content'] == 'instruction'


def test_claude_records_cache_slices() -> None:
    class Stream:
        async def __aenter__(self) -> Stream:
            return self

        async def __aexit__(self, *_args: object) -> None:
            return None

        async def get_final_message(self) -> SimpleNamespace:
            return SimpleNamespace(
                content=[SimpleNamespace(type='text', text='answer')],
                usage=SimpleNamespace(
                    input_tokens=100, output_tokens=10,
                    cache_read_input_tokens=400, cache_creation_input_tokens=300),
                stop_reason='end_turn')

    class Messages:
        def stream(self, **_query: object) -> Stream:
            return Stream()

    client = SimpleNamespace(messages=Messages())
    with patch.object(claude, 'get_client', return_value=client), \
            patch('marsha.mappers.claude.record_usage') as record:
        asyncio.run(claude.retry_message_create({}, model='claude-sonnet-5'))

    # True input total = base + reads + writes; the slices are broken out for pricing.
    record.assert_called_once_with('claude-sonnet-5', 800, 10, cached_tokens=400,
                                   cache_write_tokens=300)


def test_chatgpt_mapper_stops_after_request_crosses_price_cap() -> None:
    calls: list[str] = []

    async def create(**query: object) -> SimpleNamespace:
        calls.append(str(query['model']))
        return SimpleNamespace(
            usage=SimpleNamespace(total_tokens=1024, prompt_tokens=1024,
                                  completion_tokens=0),
            choices=[SimpleNamespace(message=SimpleNamespace(content='answer'))])

    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    stats.begin_invocation(0.00005)
    mapper = chatgpt.ChatGPTMapper(system='system', model='gpt-6-luna')

    with patch.object(chatgpt, 'get_client', return_value=client):
        with pytest.raises(stats.PriceLimitExceeded, match='reached or exceeded'):
            asyncio.run(mapper.run('prompt'))

    assert calls == ['gpt-6-luna']
    assert stats.global_cost() > 0.00005


def test_unknown_model_is_rejected_before_api_request_with_cap() -> None:
    calls: list[bool] = []

    async def create(**_query: object) -> SimpleNamespace:
        calls.append(True)
        raise AssertionError('the request must not be sent')

    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    stats.begin_invocation(1.0)
    mapper = chatgpt.ChatGPTMapper(system='system', model='custom-unknown-model')

    with patch.object(chatgpt, 'get_client', return_value=client):
        with pytest.raises(stats.PriceLimitExceeded, match='no token pricing'):
            asyncio.run(mapper.run('prompt'))

    assert calls == []


def test_capped_claude_multiple_results_are_serialized_at_limit() -> None:
    calls: list[str] = []

    class Stream:
        async def __aenter__(self) -> Stream:
            return self

        async def __aexit__(self, *_args: object) -> None:
            return None

        async def get_final_message(self) -> SimpleNamespace:
            return SimpleNamespace(
                usage=SimpleNamespace(input_tokens=1024, output_tokens=0),
                model='claude-sonnet-5',
                content=[SimpleNamespace(type='text', text='answer')])

    class Messages:
        def stream(self, **query: object) -> Stream:
            calls.append(str(query['model']))
            return Stream()

    client = SimpleNamespace(messages=Messages())
    stats.begin_invocation(0.001)
    mapper = claude.ClaudeMapper(
        system='system', model='claude-sonnet-5', n_results=3)

    with patch.object(claude, 'get_client', return_value=client):
        with pytest.raises(stats.PriceLimitExceeded, match='before another model request'):
            asyncio.run(mapper.run('prompt'))

    assert calls == ['claude-sonnet-5']


def test_chatgpt_transient_errors_retry_with_exponential_backoff() -> None:
    calls: list[bool] = []
    delays: list[float] = []

    async def create(**_query: object) -> SimpleNamespace:
        calls.append(True)
        if len(calls) <= 3:
            raise openai.APIConnectionError(request=httpx2.Request('GET', 'https://example.test'))
        return SimpleNamespace(
            choices=[SimpleNamespace(
                message=SimpleNamespace(content='answer'), finish_reason='stop')],
            usage=SimpleNamespace(total_tokens=3, prompt_tokens=2, completion_tokens=1))

    async def sleep(delay: float) -> None:
        delays.append(delay)

    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    with patch.object(chatgpt, 'get_client', return_value=client), \
            patch('marsha.mappers.chatgpt.asyncio.sleep', new=sleep):
        result = asyncio.run(chatgpt.retry_chat_completion({}, model='gpt-6-luna'))

    assert result.choices[0].message.content == 'answer'
    assert len(calls) == 4  # initial attempt + three retries
    assert delays == [1, 2, 4]


def test_responses_transient_errors_retry_with_exponential_backoff() -> None:
    calls: list[bool] = []
    delays: list[float] = []

    async def create(**_query: object) -> SimpleNamespace:
        calls.append(True)
        if len(calls) <= 3:
            raise openai.APIConnectionError(request=httpx2.Request('GET', 'https://example.test'))
        return SimpleNamespace(
            output_text='answer',
            usage=SimpleNamespace(
                input_tokens=2, output_tokens=1, total_tokens=3,
                input_tokens_details=SimpleNamespace(cached_tokens=0)))

    async def sleep(delay: float) -> None:
        delays.append(delay)

    client = SimpleNamespace(responses=SimpleNamespace(create=create))
    with patch.object(chatgpt, 'get_client', return_value=client), \
            patch('marsha.mappers.chatgpt.asyncio.sleep', new=sleep):
        result = asyncio.run(chatgpt.retry_responses_completion(
            {}, model='gpt-6-luna'))

    assert result[0].output_text == 'answer'
    assert len(calls) == 4
    assert delays == [1, 2, 4]


def test_claude_transient_errors_retry_with_exponential_backoff() -> None:
    calls: list[bool] = []
    delays: list[float] = []

    class Stream:
        async def __aenter__(self) -> Stream:
            return self

        async def __aexit__(self, *_args: object) -> None:
            return None

        async def get_final_message(self) -> SimpleNamespace:
            return SimpleNamespace(
                content=[SimpleNamespace(type='text', text='answer')],
                usage=SimpleNamespace(input_tokens=2, output_tokens=1),
                stop_reason='end_turn', model='claude-sonnet-5')

    class Messages:
        def stream(self, **_query: object) -> Stream:
            calls.append(True)
            if len(calls) <= 3:
                raise anthropic.APIConnectionError(request=httpx2.Request('GET', 'https://example.test'))
            return Stream()

    async def sleep(delay: float) -> None:
        delays.append(delay)

    client = SimpleNamespace(messages=Messages())
    with patch.object(claude, 'get_client', return_value=client), \
            patch('marsha.mappers.claude.asyncio.sleep', new=sleep):
        result = asyncio.run(claude.retry_message_create({}, model='claude-sonnet-5'))

    assert claude.response_text(result) == 'answer'
    assert len(calls) == 4
    assert delays == [1, 2, 4]


def test_transient_errors_stop_after_three_retries() -> None:
    calls: list[bool] = []
    delays: list[float] = []

    async def create(**_query: object) -> SimpleNamespace:
        calls.append(True)
        raise openai.APIConnectionError(request=httpx2.Request('GET', 'https://example.test'))

    async def sleep(delay: float) -> None:
        delays.append(delay)

    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    with patch.object(chatgpt, 'get_client', return_value=client), \
            patch('marsha.mappers.chatgpt.asyncio.sleep', new=sleep):
        with pytest.raises(openai.APIConnectionError):
            asyncio.run(chatgpt.retry_chat_completion({}, model='gpt-6-luna'))

    assert len(calls) == 4
    assert delays == [1, 2, 4]


def test_deterministic_request_errors_do_not_retry() -> None:
    calls: list[bool] = []
    delays: list[float] = []

    async def create(**_query: object) -> SimpleNamespace:
        calls.append(True)
        raise ValueError('deterministic invalid request')

    async def sleep(delay: float) -> None:
        delays.append(delay)

    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    with patch.object(chatgpt, 'get_client', return_value=client), \
            patch('marsha.mappers.chatgpt.asyncio.sleep', new=sleep):
        with pytest.raises(ValueError, match='deterministic invalid request'):
            asyncio.run(chatgpt.retry_chat_completion({}, model='gpt-6-luna'))

    assert len(calls) == 1
    assert delays == []
