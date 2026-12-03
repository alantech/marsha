"""Target-language backends and their registry.

The core keeps orchestration shared and delegates language-specific operations to the
backend selected by the CLI. Python remains the default target.
"""

from marsha.backends.base import LanguageBackend
from marsha.backends.python import PythonBackend
from marsha.backends.rust import RustBackend
from marsha.backends.typescript import TypeScriptBackend

__all__ = [
    'LanguageBackend', 'PythonBackend', 'RustBackend', 'TypeScriptBackend',
    'DEFAULT_TARGET', 'available', 'resolve_target', 'select', 'current',
]

DEFAULT_TARGET = 'python'

_registry: dict[str, LanguageBackend] = {}
_aliases: dict[str, str] = {}
_current: LanguageBackend | None = None


def register(backend: LanguageBackend) -> None:
    if backend.id in _registry:
        raise Exception(f'Duplicate language backend id: {backend.id}')
    _registry[backend.id] = backend
    for alias in backend.aliases:
        if alias in _aliases:
            raise Exception(f'Duplicate language backend alias: {alias}')
        _aliases[alias] = backend.id


def available() -> list[str]:
    return sorted(_registry)


def resolve_target(name: str | None) -> LanguageBackend:
    # Resolve a target by id or alias (case-insensitive); raise listing what is available.
    key = (name or '').strip().lower()
    if key in _registry:
        return _registry[key]
    if key in _aliases:
        return _registry[_aliases[key]]
    raise Exception(
        f'Unknown target language: {name} (available: {", ".join(available())})')


def select(name: str | None) -> LanguageBackend:
    # Bind the target backend for this run (called once from the CLI). Returns the backend.
    global _current
    backend = resolve_target(name)
    _current = backend
    return backend


def current() -> LanguageBackend:
    # The backend bound for this run; defaults to the default target before any select().
    global _current
    if _current is None:
        _current = resolve_target(DEFAULT_TARGET)
    return _current


register(PythonBackend())
register(RustBackend())
register(TypeScriptBackend())
