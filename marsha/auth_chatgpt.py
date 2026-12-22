"""Sign in with ChatGPT (OAuth) — use a ChatGPT subscription instead of an API key.

This implements OpenAI's token-sharing flow for third-party agents (the same flow OpenCode
and Pi use): the agent registers itself during sign-in (`client_id=dynamic_agent_client`
with an `agent_name_hint`), OpenAI issues a dedicated client ID on the callback, and the
resulting user access token is sent straight to https://api.openai.com/v1 — no special
backend. The older Codex-CLI flow (the shared `app_EMoamEEZ...` client against
chatgpt.com/backend-api/codex) is deliberately not used: it is legacy, and it only speaks
the Responses API with extra Codex-specific headers.

Credentials live in `chatgpt-auth.json` next to the user config file (owner-only
permissions) and are refreshed transparently via the standard OAuth refresh grant.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import queue
import secrets
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import webbrowser
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any, TypedDict, cast

from marsha.config import get_config_dir

AUTH_FILENAME = 'chatgpt-auth.json'

AUTHORIZE_URL = 'https://auth.openai.com/api/accounts/authorize'
TOKEN_URL = 'https://auth.openai.com/api/accounts/oauth/token'
REVOKE_URL = 'https://auth.openai.com/api/accounts/oauth/revoke'
# The resource the issued tokens authorize: the regular OpenAI API.
RESOURCE = 'https://api.openai.com/v1'
# Sentinel client ID meaning "register a new client for this agent"; OpenAI returns the
# issued client ID as a query parameter on the OAuth callback.
DYNAMIC_CLIENT_ID = 'dynamic_agent_client'
AGENT_NAME_HINT = 'Marsha'
CALLBACK_PATH = '/auth/callback'
# The user must approve this scope or the token cannot call the API on their behalf.
DIRECT_TOKEN_SCOPE = 'chatgpt.tokens.use.direct'
SCOPE = f'openid profile email offline_access resource.invoke {DIRECT_TOKEN_SCOPE}'
# Refresh this long before the stored expiry so a request never starts with a token that
# is about to expire (same 3-minute margin Pi uses).
EXPIRY_MARGIN_SECONDS = 3 * 60
# Token endpoint responses without expires_in are treated as one-hour tokens (both
# OpenCode and Pi default to 3600 the same way).
DEFAULT_EXPIRES_IN = 3600


class ChatGPTAuthError(Exception):
    """A ChatGPT sign-in problem the user can act on (message says what to do)."""


class ChatGPTAuthRequired(ChatGPTAuthError):
    """No usable stored credentials — the user needs to `marsha login`."""


class ChatGPTAuthExpired(ChatGPTAuthError):
    """OpenAI rejected the refresh token (invalid_grant) — the user must sign in again."""


class ChatGPTHTTPError(ChatGPTAuthError):
    """The auth server answered a request with a non-2xx status."""

    def __init__(self, status: int, body: str) -> None:
        super().__init__(f'HTTP {status}: {body[:200]}')
        self.status = status
        self.body = body


# The shape of the credentials file. `expires` is a UNIX epoch (seconds) after which the
# access token stops working; `client_id` is the client OpenAI issued for this
# installation during sign-in and is required for every later refresh.
class ChatGPTCredentials(TypedDict, total=False):
    access: str
    refresh: str
    expires: float
    client_id: str
    scopes: list[str]
    host_id: str
    email: str


# Serializes refresh attempts: with many requests in flight near expiry, the first one
# refreshes and the rest see the fresh credentials once they hold the lock.
_refresh_lock = threading.Lock()


def generate_pkce() -> tuple[str, str]:
    """(code_verifier, code_challenge) for PKCE S256."""
    verifier = secrets.token_urlsafe(32)
    digest = hashlib.sha256(verifier.encode('ascii')).digest()
    challenge = base64.urlsafe_b64encode(digest).rstrip(b'=').decode('ascii')
    return verifier, challenge


def get_auth_path() -> str:
    return os.path.join(get_config_dir(), AUTH_FILENAME)


def load_credentials() -> ChatGPTCredentials | None:
    """The stored credentials, or None when never signed in. A corrupt file raises — the
    remedy (sign in again) should reach the user rather than silently acting logged out."""
    path = get_auth_path()
    try:
        with open(path, 'r', encoding='utf-8') as f:
            loaded = json.load(f)
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as e:
        raise ChatGPTAuthError(
            f'Failed to read ChatGPT credentials at {path}: {e}. Run `marsha login` again.')
    if not isinstance(loaded, dict):
        raise ChatGPTAuthError(
            f'Invalid ChatGPT credentials at {path}: expected a JSON object. '
            'Run `marsha login` again.')
    creds = cast(ChatGPTCredentials, loaded)
    if (not isinstance(creds.get('access'), str)
            or not isinstance(creds.get('refresh'), str)
            or not isinstance(creds.get('client_id'), str)):
        raise ChatGPTAuthError(
            f'Invalid ChatGPT credentials at {path}: missing access/refresh/client_id. '
            'Run `marsha login` again.')
    return creds


def save_credentials(creds: ChatGPTCredentials) -> None:
    # Same treatment as the config file: the directory is created on first use and the
    # file is owner-only (0600), since it holds tokens.
    path = get_auth_path()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(creds, f, indent=2)
        f.write('\n')
    os.chmod(path, 0o600)


def delete_credentials() -> None:
    try:
        os.remove(get_auth_path())
    except FileNotFoundError:
        pass


def _post_form(url: str, params: dict[str, str], timeout: float = 30.0) -> dict[str, Any]:
    body = urllib.parse.urlencode(params).encode('utf-8')
    request = urllib.request.Request(
        url, data=body, method='POST',
        headers={'Content-Type': 'application/x-www-form-urlencoded',
                 'Accept': 'application/json'})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = response.read().decode('utf-8')
    except urllib.error.HTTPError as e:
        raise ChatGPTHTTPError(
            e.code, e.read().decode('utf-8', 'replace')) from e
    except urllib.error.URLError as e:
        raise ChatGPTAuthError(
            f'Could not reach {urllib.parse.urlsplit(url).netloc}: {e.reason}') from e
    try:
        data = json.loads(payload)
    except ValueError:
        raise ChatGPTAuthError(
            f'Unexpected response from {urllib.parse.urlsplit(url).netloc}: not JSON')
    if not isinstance(data, dict):
        raise ChatGPTAuthError(
            f'Unexpected response from {urllib.parse.urlsplit(url).netloc}: not a JSON object')
    return cast(dict[str, Any], data)


def _expiring_soon(creds: ChatGPTCredentials) -> bool:
    expires = creds.get('expires')
    if not isinstance(expires, (int, float)):
        return True
    return time.time() >= float(expires) - EXPIRY_MARGIN_SECONDS


def refresh_credentials(creds: ChatGPTCredentials) -> ChatGPTCredentials:
    """Exchange the refresh token for a new token set. OpenAI rotates refresh tokens, so
    the response's refresh token replaces the stored one."""
    try:
        data = _post_form(TOKEN_URL, {
            'grant_type': 'refresh_token',
            'client_id': creds['client_id'],
            'refresh_token': creds['refresh'],
            'resource': RESOURCE,
        })
    except ChatGPTHTTPError as e:
        # invalid_grant on a refresh means the session is over (revoked or expired);
        # anything else is transient or server-side and worth surfacing as-is.
        if e.status in (400, 401) and 'invalid_grant' in e.body:
            raise ChatGPTAuthExpired(
                'This ChatGPT sign-in has expired or was revoked. '
                'Run `marsha login` to connect again.') from e
        raise
    access = data.get('access_token')
    refresh = data.get('refresh_token')
    if not isinstance(access, str) or not isinstance(refresh, str):
        raise ChatGPTAuthError(
            'ChatGPT token refresh response was missing tokens.')
    expires_in = data.get('expires_in')
    updated = dict(creds)
    updated['access'] = access
    updated['refresh'] = refresh
    updated['expires'] = time.time() + (
        float(expires_in) if isinstance(expires_in, (int, float)) else DEFAULT_EXPIRES_IN)
    scope = data.get('scope')
    if isinstance(scope, str) and scope.strip():
        updated['scopes'] = scope.split()
    return cast(ChatGPTCredentials, updated)


def get_fresh_access_token() -> str:
    """A currently-valid access token, refreshing (and persisting) first when the stored
    one is inside the expiry margin. Called by the OpenAI client before every request."""
    with _refresh_lock:
        creds = load_credentials()
        if creds is None:
            raise ChatGPTAuthRequired(
                'No ChatGPT sign-in found. Run `marsha login` to connect your account.')
        if not _expiring_soon(creds):
            return creds['access']
        updated = refresh_credentials(creds)
        save_credentials(updated)
        return updated['access']


def build_authorize_url(redirect_uri: str, challenge: str, state: str, nonce: str,
                        host_id: str) -> str:
    return AUTHORIZE_URL + '?' + urllib.parse.urlencode({
        'client_id': DYNAMIC_CLIENT_ID,
        'agent_name_hint': AGENT_NAME_HINT,
        # OpenAI identifies each installation ("agent host") by a stable URN.
        'ext_agent_host_id': host_id,
        'response_type': 'code',
        'redirect_uri': redirect_uri,
        'resource': RESOURCE,
        'scope': SCOPE,
        'state': state,
        'nonce': nonce,
        'code_challenge': challenge,
        'code_challenge_method': 'S256',
    })


def parse_callback_query(query: str, expected_state: str) -> tuple[str, str]:
    """(authorization code, issued client ID) from the callback's query string."""
    params = urllib.parse.parse_qs(query)
    error = _first(params, 'error_description') or _first(params, 'error')
    if error:
        raise ChatGPTAuthError(f'ChatGPT authorization failed: {error}')
    code = _first(params, 'code')
    if not code:
        raise ChatGPTAuthError(
            'ChatGPT sign-in did not return an authorization code.')
    if _first(params, 'state') != expected_state:
        raise ChatGPTAuthError(
            'ChatGPT sign-in returned an invalid OAuth state.')
    client_id = _first(params, 'client_id')
    if not client_id:
        raise ChatGPTAuthError(
            'ChatGPT sign-in did not return an issued client ID. Try connecting again.')
    return code, client_id


def parse_manual_input(text: str, expected_state: str) -> tuple[str, str]:
    """Same extraction for a redirect URL pasted by hand (headless/SSH logins)."""
    value = text.strip()
    if not value:
        raise ChatGPTAuthError('No redirect URL pasted.')
    query = urllib.parse.urlsplit(value).query if '://' in value else value
    return parse_callback_query(query, expected_state)


def _first(params: dict[str, list[str]], name: str) -> str | None:
    values = params.get(name)
    return values[0] if values else None


def _decode_id_token_email(id_token: object) -> str | None:
    # The ID token is used only to display which account was connected, not for identity
    # verification: it arrived over TLS directly from OpenAI's token endpoint moments ago
    # (Pi takes the same position; only OpenCode verifies the signature, using a JWKS
    # client Marsha does not otherwise need).
    try:
        parts = cast(str, id_token).split('.')
        payload = parts[1]
        payload += '=' * (-len(payload) % 4)
        claims = json.loads(base64.urlsafe_b64decode(payload))
        email = claims.get('email')
        return email if isinstance(email, str) else None
    except Exception:
        return None


_SUCCESS_HTML = (
    '<!doctype html><html><body style="font-family:sans-serif;text-align:center;'
    'padding:4em"><h2>Signed in to ChatGPT</h2>'
    '<p>You can close this tab and return to Marsha.</p></body></html>')
_ERROR_HTML = (
    '<!doctype html><html><body style="font-family:sans-serif;text-align:center;'
    'padding:4em"><h2>ChatGPT sign-in failed</h2><p>{}</p>'
    '<p>You can close this tab and return to Marsha.</p></body></html>')


def _make_callback_handler(expected_state: str,
                           results: queue.Queue[tuple[str, str]]
                           ) -> type[BaseHTTPRequestHandler]:
    class CallbackHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802 (stdlib handler naming)
            parts = urllib.parse.urlsplit(self.path)
            if parts.path != CALLBACK_PATH:
                self.send_response(404)
                self.end_headers()
                return
            params = urllib.parse.parse_qs(parts.query)
            error = _first(params, 'error_description') or _first(
                params, 'error')
            bad_state = (not error and _first(params, 'state') is not None
                         and _first(params, 'state') != expected_state)
            html = _ERROR_HTML.format(
                'Invalid OAuth state.' if bad_state else (error or '')) if (
                error or bad_state) else _SUCCESS_HTML
            self.send_response(400 if error or bad_state else 200)
            self.send_header('Content-Type', 'text/html; charset=utf-8')
            self.end_headers()
            self.wfile.write(html.encode('utf-8'))
            results.put(('callback', parts.query))

        def log_message(self, format: str, *args: Any) -> None:
            pass  # keep the terminal clean; the callback is not a real server log

    return CallbackHandler


def login(open_browser: bool = True,
          input_func: Callable[[str], str] = input) -> ChatGPTCredentials:
    """Run the browser sign-in flow and store the resulting credentials.

    Waits for either the browser's loopback callback or a manually pasted redirect URL
    (for SSH/headless sessions). Raises ChatGPTAuthError on failure; Ctrl+C aborts."""
    previous = load_credentials()
    # Reuse the installation's host ID across re-logins so OpenAI sees one stable agent
    # host rather than a new one per sign-in.
    host_id = (previous or {}).get('host_id') or f'urn:uuid:{uuid.uuid4()}'
    verifier, challenge = generate_pkce()
    state = secrets.token_urlsafe(32)
    nonce = secrets.token_urlsafe(32)

    results: queue.Queue[tuple[str, str]] = queue.Queue()
    # Port 0 = ephemeral: no clash with the Codex CLI / OpenCode / Pi, which pin 1455.
    server = HTTPServer(
        ('127.0.0.1', 0), _make_callback_handler(state, results))
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    redirect_uri = f'http://127.0.0.1:{port}{CALLBACK_PATH}'
    url = build_authorize_url(redirect_uri, challenge, state, nonce, host_id)

    def read_manual() -> None:
        try:
            line = input_func(
                'Complete sign-in in your browser, or paste the final redirect URL here: ')
        except (EOFError, KeyboardInterrupt):
            return
        results.put(('manual', line))

    print('Opening the ChatGPT sign-in page in your browser...')
    if open_browser and webbrowser.open(url):
        print('If it did not open, visit this URL manually:')
    else:
        print('No browser could be opened. Visit this URL to sign in:')
    print(f'  {url}')
    threading.Thread(target=read_manual, daemon=True).start()
    try:
        kind, payload = results.get()
    finally:
        server.shutdown()
        server.server_close()
    if kind == 'callback':
        code, client_id = parse_callback_query(payload, state)
    else:
        code, client_id = parse_manual_input(payload, state)

    print('Exchanging the authorization code for tokens...')
    data = _post_form(TOKEN_URL, {
        'grant_type': 'authorization_code',
        'client_id': client_id,
        'code': code,
        'code_verifier': verifier,
        'redirect_uri': redirect_uri,
        'resource': RESOURCE,
    })
    access = data.get('access_token')
    refresh = data.get('refresh_token')
    if not isinstance(access, str) or not isinstance(refresh, str):
        raise ChatGPTAuthError(
            'ChatGPT sign-in did not return access/refresh tokens.')
    scopes = str(data.get('scope') or '').split()
    if DIRECT_TOKEN_SCOPE not in scopes:
        raise ChatGPTAuthError(
            'ChatGPT sign-in finished without token sharing. Sign in again and allow '
            'token sharing, or use an API key instead.')
    if not data.get('id_token'):
        raise ChatGPTAuthError('ChatGPT sign-in did not return an ID token.')
    expires_in = data.get('expires_in')
    creds: ChatGPTCredentials = {
        'access': access,
        'refresh': refresh,
        'expires': time.time() + (
            float(expires_in) if isinstance(expires_in, (int, float))
            else DEFAULT_EXPIRES_IN),
        'client_id': client_id,
        'scopes': scopes,
        'host_id': host_id,
    }
    email = _decode_id_token_email(data.get('id_token'))
    if email:
        creds['email'] = email
    save_credentials(creds)
    print(f'Signed in to ChatGPT{f" as {email}" if email else ""}. '
          f'Credentials saved to {get_auth_path()}')
    return creds


def logout() -> bool:
    """Revoke the stored refresh token and delete the credentials file.

    Returns False when there was no sign-in to remove. Revocation is best-effort (an
    unrevoked token just expires unused) so a network problem never blocks logout."""
    try:
        creds = load_credentials()
    except ChatGPTAuthError:
        # A corrupt file cannot be revoked (no readable refresh token); still remove it.
        delete_credentials()
        return True
    if creds is None:
        return False
    try:
        _post_form(REVOKE_URL, {
            'token': creds['refresh'],
            'token_type_hint': 'refresh_token',
            'client_id': creds['client_id'],
        }, timeout=5.0)
    except ChatGPTAuthError:
        pass
    delete_credentials()
    return True
