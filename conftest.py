import os
import sys

import pytest

# Ensure the repo root is on sys.path so `import marsha` resolves without an install step.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture(autouse=True)
def _hermetic_llm_auth_modes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Never let the developer's real ChatGPT credentials reroute mapper calls in tests.

    The ChatGPT mapper picks its API path (Chat Completions vs Responses/Codex streaming)
    from the auth mode resolved off the user's real config file and environment, so a
    developer with a ChatGPT sign-in or a Codex access token would otherwise run every
    mapper test through the streaming Codex path. Tests that exercise these modes patch
    the same predicates themselves, which takes precedence within their `with` blocks.
    """
    from marsha.mappers import chatgpt
    monkeypatch.setattr(chatgpt, 'using_chatgpt_auth', lambda: False)
    monkeypatch.setattr(chatgpt, 'using_codex_access_token', lambda: False)
