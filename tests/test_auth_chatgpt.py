"""Tests for the Sign-in-with-ChatGPT OAuth flow (marsha.auth_chatgpt), the credential
store, token refresh gating, and the auth-precedence rules in marsha.llm_client."""
from __future__ import annotations

import base64
import hashlib
import json
import os
import stat
import time
import urllib.parse
from pathlib import Path
from typing import Any, cast

import pytest

import marsha.config as config
from marsha import auth_chatgpt, llm_client


@pytest.fixture
def auth_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Isolate the credentials file and the user config file under a tmp dir."""
    path = tmp_path / 'chatgpt-auth.json'
    monkeypatch.setattr(auth_chatgpt, 'get_auth_path', lambda: str(path))
    monkeypatch.setattr(config, 'get_config_dir', lambda: str(tmp_path / 'cfg'))
    for var in ('OPENAI_API_KEY', 'OPENAI_SECRET_KEY', 'OPENAI_BASE_URL',
                'CLAUDE_API_KEY', 'ANTHROPIC_API_KEY', 'CODEX_ACCESS_TOKEN'):
        monkeypatch.delenv(var, raising=False)
    # Reset the CLI-override module state other tests may have left behind.
    monkeypatch.setattr(config, '_cli_provider', None)
    monkeypatch.setattr(config, '_cli_api_base', None)
    monkeypatch.setattr(config, '_cli_model', None)
    monkeypatch.setattr(config, '_cli_strong_model', None)
    return path


def stored_creds(**overrides: Any) -> auth_chatgpt.ChatGPTCredentials:
    creds: dict[str, Any] = {
        'access': 'at-1',
        'refresh': 'rt-1',
        'expires': time.time() + 3600,
        'client_id': 'cli-1',
        'scopes': auth_chatgpt.SCOPE.split(),
        'host_id': 'urn:uuid:00000000-0000-0000-0000-000000000000',
    }
    creds.update(overrides)
    return cast(auth_chatgpt.ChatGPTCredentials, creds)


def fake_jwt(email: str | None = None) -> str:
    payload: dict[str, Any] = {'sub': 'user-1'}
    if email:
        payload['email'] = email

    def enc(obj: Any) -> str:
        raw = json.dumps(obj).encode('utf-8')
        return base64.urlsafe_b64encode(raw).rstrip(b'=').decode('ascii')
    return f'{enc({"alg": "RS256"})}.{enc(payload)}.sig'


def test_generate_pkce_challenge_matches_verifier() -> None:
    verifier, challenge = auth_chatgpt.generate_pkce()
    assert len(verifier) == 43  # 32 random bytes, base64url without padding
    expected = base64.urlsafe_b64encode(
        hashlib.sha256(verifier.encode('ascii')).digest()).rstrip(b'=').decode('ascii')
    assert challenge == expected
    assert challenge != verifier


def test_build_authorize_url_requests_token_sharing() -> None:
    url = auth_chatgpt.build_authorize_url(
        'http://127.0.0.1:4321/auth/callback', 'challenge-1', 'state-1', 'nonce-1',
        'urn:uuid:abc')
    parts = urllib.parse.urlsplit(url)
    assert f'{parts.scheme}://{parts.netloc}{parts.path}' == \
        'https://auth.openai.com/api/accounts/authorize'
    params = urllib.parse.parse_qs(parts.query)
    assert params['client_id'] == ['dynamic_agent_client']
    assert params['agent_name_hint'] == ['Marsha']
    assert params['ext_agent_host_id'] == ['urn:uuid:abc']
    assert params['response_type'] == ['code']
    assert params['redirect_uri'] == ['http://127.0.0.1:4321/auth/callback']
    assert params['resource'] == ['https://api.openai.com/v1']
    scopes = params['scope'][0].split()
    assert 'chatgpt.tokens.use.direct' in scopes
    assert 'resource.invoke' in scopes
    assert 'offline_access' in scopes
    assert params['state'] == ['state-1']
    assert params['nonce'] == ['nonce-1']
    assert params['code_challenge'] == ['challenge-1']
    assert params['code_challenge_method'] == ['S256']


def test_parse_callback_query_returns_code_and_client_id() -> None:
    query = urllib.parse.urlencode(
        {'code': 'code-1', 'state': 'state-1', 'client_id': 'cli-9'})
    assert auth_chatgpt.parse_callback_query(query, 'state-1') == ('code-1', 'cli-9')


def test_parse_callback_query_rejects_state_mismatch() -> None:
    query = urllib.parse.urlencode(
        {'code': 'code-1', 'state': 'other', 'client_id': 'cli-9'})
    with pytest.raises(auth_chatgpt.ChatGPTAuthError, match='state'):
        auth_chatgpt.parse_callback_query(query, 'state-1')


def test_parse_callback_query_surfaces_openai_error() -> None:
    query = urllib.parse.urlencode({'error': 'access_denied', 'state': 'state-1'})
    with pytest.raises(auth_chatgpt.ChatGPTAuthError, match='access_denied'):
        auth_chatgpt.parse_callback_query(query, 'state-1')


def test_parse_callback_query_requires_client_id() -> None:
    query = urllib.parse.urlencode({'code': 'code-1', 'state': 'state-1'})
    with pytest.raises(auth_chatgpt.ChatGPTAuthError, match='client ID'):
        auth_chatgpt.parse_callback_query(query, 'state-1')


def test_parse_manual_input_accepts_pasted_redirect_url() -> None:
    pasted = ('http://127.0.0.1:4321/auth/callback?'
              + urllib.parse.urlencode(
                  {'code': 'code-2', 'state': 'state-1', 'client_id': 'cli-7'}))
    assert auth_chatgpt.parse_manual_input(pasted, 'state-1') == ('code-2', 'cli-7')


def test_parse_manual_input_rejects_empty() -> None:
    with pytest.raises(auth_chatgpt.ChatGPTAuthError):
        auth_chatgpt.parse_manual_input('   ', 'state-1')


def test_credentials_roundtrip_with_owner_only_permissions(
        auth_path: Path) -> None:
    creds = stored_creds()
    auth_chatgpt.save_credentials(creds)
    assert auth_chatgpt.load_credentials() == creds
    assert stat.S_IMODE(os.stat(auth_path).st_mode) == 0o600


def test_load_credentials_returns_none_when_never_signed_in(
        auth_path: Path) -> None:
    assert auth_chatgpt.load_credentials() is None


def test_load_credentials_rejects_corrupt_file(auth_path: Path) -> None:
    auth_path.write_text('not json', encoding='utf-8')
    with pytest.raises(auth_chatgpt.ChatGPTAuthError, match='marsha login'):
        auth_chatgpt.load_credentials()


def test_load_credentials_rejects_missing_tokens(auth_path: Path) -> None:
    auth_path.write_text(json.dumps({'access': 'at'}), encoding='utf-8')
    with pytest.raises(auth_chatgpt.ChatGPTAuthError, match='marsha login'):
        auth_chatgpt.load_credentials()


def test_fresh_token_is_used_without_a_refresh(
        auth_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    auth_chatgpt.save_credentials(stored_creds())

    def fail_post(url: str, params: dict[str, str], timeout: float = 30.0) -> None:
        raise AssertionError('refresh must not run for a fresh token')
    monkeypatch.setattr(auth_chatgpt, '_post_form', fail_post)
    assert auth_chatgpt.get_fresh_access_token() == 'at-1'


def test_expiring_token_is_refreshed_and_persisted(
        auth_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    auth_chatgpt.save_credentials(stored_creds(expires=time.time() + 60))
    posted: list[dict[str, str]] = []

    def fake_post(url: str, params: dict[str, str],
                  timeout: float = 30.0) -> dict[str, Any]:
        posted.append(params)
        return {'access_token': 'at-2', 'refresh_token': 'rt-2', 'expires_in': 7200}
    monkeypatch.setattr(auth_chatgpt, '_post_form', fake_post)

    assert auth_chatgpt.get_fresh_access_token() == 'at-2'
    assert posted == [{
        'grant_type': 'refresh_token',
        'client_id': 'cli-1',
        'refresh_token': 'rt-1',
        'resource': 'https://api.openai.com/v1',
    }]
    saved = auth_chatgpt.load_credentials()
    assert saved is not None
    assert saved['access'] == 'at-2'
    assert saved['refresh'] == 'rt-2'
    assert saved['expires'] > time.time() + 3600


def test_invalid_grant_on_refresh_demands_relogin(
        auth_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    auth_chatgpt.save_credentials(stored_creds(expires=time.time() + 60))

    def fake_post(url: str, params: dict[str, str],
                  timeout: float = 30.0) -> dict[str, Any]:
        raise auth_chatgpt.ChatGPTHTTPError(400, '{"error": "invalid_grant"}')
    monkeypatch.setattr(auth_chatgpt, '_post_form', fake_post)
    with pytest.raises(auth_chatgpt.ChatGPTAuthExpired, match='marsha login'):
        auth_chatgpt.get_fresh_access_token()


def test_fresh_token_without_sign_in_tells_user_to_login(auth_path: Path) -> None:
    with pytest.raises(auth_chatgpt.ChatGPTAuthRequired, match='marsha login'):
        auth_chatgpt.get_fresh_access_token()


def test_login_via_pasted_redirect_url(
        auth_path: Path, monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str]) -> None:
    # End-to-end against the real loopback server and URL builder: the pasted-URL path
    # completes without any browser, so the whole login() runs in-process.
    posted: list[dict[str, str]] = []

    def fake_post(url: str, params: dict[str, str],
                  timeout: float = 30.0) -> dict[str, Any]:
        posted.append(params)
        return {
            'access_token': 'at-9',
            'refresh_token': 'rt-9',
            'expires_in': 3600,
            'id_token': fake_jwt('user@example.com'),
            'scope': auth_chatgpt.SCOPE,
        }
    monkeypatch.setattr(auth_chatgpt, '_post_form', fake_post)

    def paste(prompt: str) -> str:
        # By the time input is requested, the authorize URL has been printed; lift the
        # state and port from it to build the redirect the browser would have produced.
        out = capsys.readouterr().out
        url = next(line.strip() for line in out.splitlines()
                   if line.strip().startswith(auth_chatgpt.AUTHORIZE_URL))
        params = urllib.parse.parse_qs(urllib.parse.urlsplit(url).query)
        redirect = params['redirect_uri'][0]
        return (f'{redirect}?code=code-9&state={params["state"][0]}'
                '&client_id=cli-42')

    creds = auth_chatgpt.login(open_browser=False, input_func=paste)

    assert creds['access'] == 'at-9'
    assert creds['refresh'] == 'rt-9'
    assert creds['client_id'] == 'cli-42'
    assert creds['email'] == 'user@example.com'
    assert auth_chatgpt.load_credentials() == creds
    exchange = posted[0]
    assert exchange['grant_type'] == 'authorization_code'
    assert exchange['client_id'] == 'cli-42'
    assert exchange['code'] == 'code-9'
    assert exchange['resource'] == 'https://api.openai.com/v1'
    assert exchange['code_verifier']
    assert urllib.parse.urlsplit(exchange['redirect_uri']).path == '/auth/callback'


def test_login_without_token_sharing_scope_fails(
        auth_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_post(url: str, params: dict[str, str],
                  timeout: float = 30.0) -> dict[str, Any]:
        return {
            'access_token': 'at', 'refresh_token': 'rt', 'expires_in': 3600,
            'id_token': fake_jwt(),
            'scope': 'openid profile email offline_access',
        }
    monkeypatch.setattr(auth_chatgpt, '_post_form', fake_post)
    # Skip the callback parsing; the scope validation under test runs after it.
    monkeypatch.setattr(auth_chatgpt, 'parse_manual_input',
                        lambda text, state: ('c', 'cli'))
    with pytest.raises(auth_chatgpt.ChatGPTAuthError, match='token sharing'):
        auth_chatgpt.login(open_browser=False, input_func=lambda prompt: 'x')
    assert auth_chatgpt.load_credentials() is None


def test_logout_revokes_and_deletes(
        auth_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    auth_chatgpt.save_credentials(stored_creds())
    posted: list[dict[str, str]] = []

    def fake_post(url: str, params: dict[str, str],
                  timeout: float = 30.0) -> dict[str, Any]:
        posted.append(params)
        return {}
    monkeypatch.setattr(auth_chatgpt, '_post_form', fake_post)

    assert auth_chatgpt.logout() is True
    assert posted == [{
        'token': 'rt-1', 'token_type_hint': 'refresh_token', 'client_id': 'cli-1'}]
    assert not auth_path.exists()


def test_logout_without_sign_in_is_a_noop(auth_path: Path) -> None:
    assert auth_chatgpt.logout() is False


def test_logout_still_deletes_when_revocation_fails(
        auth_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    auth_chatgpt.save_credentials(stored_creds())

    def fake_post(url: str, params: dict[str, str],
                  timeout: float = 30.0) -> dict[str, Any]:
        raise auth_chatgpt.ChatGPTAuthError('network down')
    monkeypatch.setattr(auth_chatgpt, '_post_form', fake_post)
    assert auth_chatgpt.logout() is True
    assert not auth_path.exists()


# --- Auth precedence (llm_client.using_chatgpt_auth / create_client) ---

def test_sign_in_is_used_by_default(auth_path: Path) -> None:
    auth_chatgpt.save_credentials(stored_creds())
    assert llm_client.using_chatgpt_auth() is True


def test_no_sign_in_means_no_chatgpt_auth(auth_path: Path) -> None:
    assert llm_client.using_chatgpt_auth() is False


def test_force_api_key_overrides_the_sign_in(auth_path: Path) -> None:
    auth_chatgpt.save_credentials(stored_creds())
    config.save_config_file({'force_api_key': 'true'})
    assert llm_client.using_chatgpt_auth() is False


def test_custom_api_base_keeps_its_own_key_handling(auth_path: Path) -> None:
    auth_chatgpt.save_credentials(stored_creds())
    config.save_config_file({'api_base': 'http://localhost:8080/v1'})
    assert llm_client.using_chatgpt_auth() is False


def test_anthropic_provider_ignores_chatgpt_auth(auth_path: Path) -> None:
    auth_chatgpt.save_credentials(stored_creds())
    config.save_config_file({'provider': 'anthropic'})
    assert llm_client.using_chatgpt_auth() is False


def test_create_client_with_sign_in_needs_no_api_key(auth_path: Path) -> None:
    import openai
    auth_chatgpt.save_credentials(stored_creds())
    client = llm_client.create_client()
    assert isinstance(client, openai.AsyncOpenAI)


def test_create_client_without_sign_in_still_requires_a_key(
        auth_path: Path) -> None:
    with pytest.raises(Exception, match='marsha login'):
        llm_client.create_client()


def test_resolve_force_api_key_parsing(auth_path: Path) -> None:
    assert config.resolve_force_api_key() is False
    config.save_config_file({'force_api_key': 'TRUE'})
    assert config.resolve_force_api_key() is True
    config.save_config_file({'force_api_key': 'no'})
    assert config.resolve_force_api_key() is False


def test_codex_access_token_takes_precedence_over_sign_in(auth_path: Path) -> None:
    auth_chatgpt.save_credentials(stored_creds())
    config.save_config_file({'codex_access_token': 'at-test'})
    assert llm_client.using_codex_access_token() is True
    assert llm_client.using_chatgpt_auth() is False


def test_codex_access_token_env_override(
        auth_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('CODEX_ACCESS_TOKEN', 'at-env')
    assert config.resolve_codex_access_token() == 'at-env'
    assert llm_client.using_codex_access_token() is True


def test_force_api_key_ignores_codex_access_token(auth_path: Path) -> None:
    config.save_config_file({'codex_access_token': 'at-test', 'force_api_key': 'true'})
    assert llm_client.using_codex_access_token() is False


def test_codex_access_token_ignored_for_local_backend(auth_path: Path) -> None:
    config.save_config_file({
        'codex_access_token': 'at-test', 'api_base': 'http://localhost:8080/v1'})
    assert llm_client.using_codex_access_token() is False


def test_create_client_with_codex_access_token(auth_path: Path) -> None:
    import openai
    config.save_config_file({'codex_access_token': 'at-test'})
    client = llm_client.create_client()
    assert isinstance(client, openai.AsyncOpenAI)
    assert 'chatgpt.com/backend-api/codex' in str(client.base_url)


def test_login_reuses_the_stored_host_id(
        auth_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[str] = []

    def fake_build(redirect_uri: str, challenge: str, state: str, nonce: str,
                   host_id: str) -> str:
        seen.append(host_id)
        return 'https://example.invalid/authorize'
    monkeypatch.setattr(auth_chatgpt, 'build_authorize_url', fake_build)
    monkeypatch.setattr(auth_chatgpt, 'parse_manual_input',
                        lambda text, state: ('c', 'cli'))
    monkeypatch.setattr(auth_chatgpt, '_post_form', lambda *a, **k: {
        'access_token': 'at', 'refresh_token': 'rt', 'expires_in': 3600,
        'id_token': fake_jwt(), 'scope': auth_chatgpt.SCOPE})

    auth_chatgpt.login(open_browser=False, input_func=lambda prompt: 'x')
    first = seen[0]
    auth_chatgpt.login(open_browser=False, input_func=lambda prompt: 'x')
    assert seen[1] == first
    assert first.startswith('urn:uuid:')
