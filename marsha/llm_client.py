from __future__ import annotations

import asyncio
import os
import uuid

import anthropic
import openai

from marsha import auth_chatgpt
from marsha.config import (DEFAULT_API_BASE, resolve_api_base, resolve_api_key,
                           resolve_codex_access_token, resolve_force_api_key,
                           resolve_provider, is_local_backend)

# The Codex backend used by Codex access tokens (ChatGPT workspace credentials, see
# https://developers.openai.com/codex/enterprise/access-tokens). It speaks the Responses
# API over SSE only and is not the same as api.openai.com.
CODEX_BASE_URL = 'https://chatgpt.com/backend-api/codex'

# A local/OpenAI-compatible server (e.g. llama.cpp) serializes and can take a very long time
# per request (large prefills plus slow token generation). The OpenAI client's default 600s
# read timeout would kill legitimately in-flight requests, so a local backend gets a long,
# finite timeout instead.
LOCAL_BACKEND_TIMEOUT = 4 * 60 * 60.0

_client: openai.AsyncOpenAI | anthropic.AsyncAnthropic | None = None


def using_codex_access_token() -> bool:
    """True when requests should run on a Codex access token from the ChatGPT admin
    console (the most specific workspace credential). Requires the OpenAI provider at
    the default endpoint and no force_api_key override."""
    return (resolve_provider() == 'openai'
            and not is_local_backend()
            and not resolve_force_api_key()
            and resolve_codex_access_token() is not None)


def using_chatgpt_auth() -> bool:
    """True when LLM requests should run on the user's ChatGPT account: a sign-in exists
    (`marsha login`), the OpenAI provider is pointed at the real OpenAI endpoint (a local
    or OpenAI-compatible base URL keeps its own key handling), no Codex access token is
    configured (it is the more specific credential), and force_api_key is off."""
    return (resolve_provider() == 'openai'
            and not is_local_backend()
            and not resolve_force_api_key()
            and not using_codex_access_token()
            and auth_chatgpt.load_credentials() is not None)


async def _chatgpt_access_token() -> str:
    # Passed to AsyncOpenAI as an async key provider: the SDK calls it before every
    # request, so an expiring token is refreshed (and persisted) in the middle of a long
    # run rather than only at startup. The refresh POST is short-lived but synchronous,
    # so it runs off the event loop.
    return await asyncio.to_thread(auth_chatgpt.get_fresh_access_token)


def create_client(api_base: str | None = None) -> openai.AsyncOpenAI | anthropic.AsyncAnthropic:
    provider = resolve_provider()
    if provider == 'anthropic':
        api_key = resolve_api_key('anthropic')
        if api_key is None:
            raise Exception(
                'No Anthropic API key found. Set the CLAUDE_API_KEY or ANTHROPIC_API_KEY environment variable, or add claude_api_key to the config file')
        return anthropic.AsyncAnthropic(api_key=api_key)
    if using_codex_access_token():
        # The token authenticates against the Codex backend only (not api.openai.com).
        # The backend expects an originator and the responses-beta header on every call;
        # session-id drives prompt-cache affinity for the run.
        return openai.AsyncOpenAI(
            base_url=CODEX_BASE_URL,
            api_key=resolve_codex_access_token(),
            default_headers={
                'originator': 'marsha',
                'OpenAI-Beta': 'responses=experimental',
                'session-id': str(uuid.uuid4()),
            },
        )
    if using_chatgpt_auth():
        # The OAuth token goes straight to api.openai.com as a normal bearer token, so
        # the client is otherwise ordinary; the callable key keeps the token fresh.
        return openai.AsyncOpenAI(
            base_url=DEFAULT_API_BASE,
            api_key=_chatgpt_access_token,
        )
    api_key = resolve_api_key('openai')
    if api_key is None:
        raise Exception(
            'No OpenAI API key found. Set the OPENAI_SECRET_KEY or OPENAI_API_KEY environment variable, add api_key to the config file, or run `marsha login` to use your ChatGPT account')
    if is_local_backend():
        return openai.AsyncOpenAI(
            base_url=resolve_api_base(api_base),
            api_key=api_key,
            organization=os.getenv('OPENAI_ORG'),
            timeout=LOCAL_BACKEND_TIMEOUT,
        )
    return openai.AsyncOpenAI(
        base_url=resolve_api_base(api_base),
        api_key=api_key,
        organization=os.getenv('OPENAI_ORG'),
    )


def get_client() -> openai.AsyncOpenAI | anthropic.AsyncAnthropic:
    global _client
    if _client is None:
        _client = create_client()
    return _client


def set_client(client: openai.AsyncOpenAI | anthropic.AsyncAnthropic) -> None:
    global _client
    _client = client
