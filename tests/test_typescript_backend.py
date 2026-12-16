"""Focused TypeScript backend contract tests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from marsha.backends.typescript import TypeScriptBackend
from marsha.meta import MarshaMeta
from marsha.tools import ToolContext


def _backend(monkeypatch: Any, installed: str = '5.7.3') -> TypeScriptBackend:
    monkeypatch.setattr('marsha.backends.typescript.shutil.which', lambda _name: '/bin/tool')

    def run(*_args: Any, **_kwargs: Any) -> Any:
        class Result:
            stdout = f'Version {installed}'

        return Result()

    monkeypatch.setattr('marsha.backends.typescript.subprocess.run', run)
    return TypeScriptBackend()


def _meta() -> MarshaMeta:
    meta = MarshaMeta('sample.mrsh')
    meta.filename = 'sample'
    meta.functions = []
    meta.void_funcs = []
    meta.types = None
    return meta


def test_version_defaults_to_installed_and_accepts_older_compatible_patch(
    monkeypatch: Any,
) -> None:
    backend = _backend(monkeypatch)
    assert backend.target_version == '5.7.3'
    assert backend.resolve_target_version('5.7.2') == '5.7.2'


@pytest.mark.parametrize('requested', ['5.7.4', '5.8.0', '4.9.9', '5.7', 'v5.7.3', '5.7.3-beta'])
def test_version_rejects_unsupported_or_malformed_requests(
    monkeypatch: Any, requested: str,
) -> None:
    backend = _backend(monkeypatch)
    with pytest.raises(Exception):
        backend.resolve_target_version(requested)


def test_malformed_version_is_rejected_without_compiler(
    monkeypatch: Any,
) -> None:
    monkeypatch.setattr('marsha.backends.typescript.shutil.which', lambda _name: None)
    with pytest.raises(Exception, match='Invalid target version'):
        TypeScriptBackend('5.7.3-beta')


def test_project_artifact_contract_and_composition() -> None:
    backend = TypeScriptBackend.__new__(TypeScriptBackend)
    assert backend.project_root('sample') == 'generated/sample'
    assert backend.artifact_contract('sample') == [
        ('source', 'src/sample.ts'),
        ('cli', 'src/main.ts'),
        ('manifest', 'package.json'),
        ('config', 'tsconfig.json'),
        ('test', 'src/sample.test.ts'),
    ]
    impl = (
        '# src/sample.ts\n\n```ts\n'
        "import type { MarshaFunction } from './main.js';\n"
        'export const answer = 42;\n'
        'export const __marsha_functions = { answer: { parameters: [], '
        'parseArgument: () => 0, invoke: () => answer } } '
        'satisfies Record<string, MarshaFunction>;\n```\n\n'
        '# package.json\n\n```json\n{"dependencies":{"commander":"^12"}}\n```\n\n'
        '# tsconfig.json\n\n```json\n{"compilerOptions":{"strict":true}}\n```\n'
    )
    oracle = '# src/sample.test.ts\n\n```ts\nimport test from "node:test";\ntest("ok", () => {});\n```\n'
    composed = backend.compose(impl, oracle)
    assert list(composed) == [
        'src/sample.ts', 'src/main.ts', 'package.json', 'tsconfig.json',
        'src/sample.test.ts',
    ]
    assert '__marsha_functions' in composed['src/main.ts']
    assert 'Invalid UTF-8 request body (base64:' in composed['src/main.ts']


def test_validators_require_complete_project_and_native_oracle_path() -> None:
    backend = TypeScriptBackend.__new__(TypeScriptBackend)
    backend.target_version = '5.7.3'
    package = {
        'type': 'module',
        'scripts': {
            'build': 'tsc',
            'test': 'npm run build && node --test dist/sample.test.js',
            'format': 'oxfmt --write src',
            'lint': 'oxlint src',
        },
        'dependencies': {'commander': '^12'},
        'devDependencies': {
            'typescript': '5.7.3',
            '@types/node': '^22',
            'oxfmt': '^0.7',
            'oxlint': '^0.15',
        },
    }
    config = {
        'compilerOptions': {
            'strict': True,
            'module': 'NodeNext',
            'moduleResolution': 'NodeNext',
            'rootDir': 'src',
            'outDir': 'dist',
        },
    }
    impl = (
        '# src/sample.ts\n\n```ts\n'
        "import type { MarshaFunction } from './main.js';\n"
        'export const answer = 42;\n'
        'export const __marsha_functions = { answer: { parameters: [], '
        'parseArgument: () => 0, invoke: () => answer } } '
        'satisfies Record<string, MarshaFunction>;\n```\n\n'
        '# package.json\n\n```json\n' + json.dumps(package) + '\n```\n\n'
        '# tsconfig.json\n\n```json\n' + json.dumps(config) + '\n```\n'
    )
    assert backend.validate_markdown(impl, 'impl', 'sample')
    assert not backend.validate_markdown(
        impl + '\n# src/main.ts\n\n```ts\nmodel runtime\n```\n',
        'impl', 'sample')
    assert not backend.validate_markdown(
        impl.replace('dist/sample.test.js', 'dist/other.test.js'),
        'impl', 'sample')
    assert not backend.validate_markdown(
        impl.replace('"commander": "^12"', '"other": "^1"'), 'impl', 'sample')
    assert not backend.validate_markdown(
        impl.replace('"typescript": "5.7.3"', '"typescript": "^5.7"'),
        'impl', 'sample')
    assert not backend.validate_markdown(
        impl.replace('"format": "oxfmt --write src",', ''), 'impl', 'sample')
    assert backend.validate_markdown(
        '# src/sample.test.ts\n\n```ts\n// test\n```\n', 'oracle', 'sample')
    assert not backend.validate_markdown(
        '# sample.test.ts\n\n```ts\n// test\n```\n', 'oracle', 'sample')


def test_prompts_require_native_types_and_command_contract() -> None:
    backend = TypeScriptBackend.__new__(TypeScriptBackend)
    backend.target_version = '5.7.3'
    prompt = backend.impl_prompt(_meta())
    repair_prompt = backend.fix_impl_prompt(_meta())
    assert 'interface`s' in prompt
    assert 'Commander' in prompt
    assert 'parseArgument(index, value, raw)' in prompt
    assert 'oxfmt' in prompt
    assert 'oxlint' in prompt
    assert 'Cargo' not in prompt
    assert 'src/main.ts' not in repair_prompt


def test_target_specific_tools_include_six_language_commands() -> None:
    backend = TypeScriptBackend.__new__(TypeScriptBackend)
    commands = backend.tool_commands(ToolContext())
    assert {
        'search-dependencies',
        'dependency-docs',
        'list-dependencies',
        'show-dependency',
        'list-symbols',
        'show-symbol',
    }.issubset(commands)
    assert all(commands[name].category == 'registry' for name in (
        'search-dependencies', 'dependency-docs'))


def test_format_files_reports_oxfmt_failure(monkeypatch: Any) -> None:
    backend = TypeScriptBackend.__new__(TypeScriptBackend)
    monkeypatch.setattr(backend, '_project_for_file', lambda _path: '/project')
    monkeypatch.setattr(
        'marsha.backends.typescript.shutil.which', lambda _name: '/bin/npm')

    class Result:
        returncode = 1
        stdout = ''
        stderr = 'format failed'

    monkeypatch.setattr(
        'marsha.backends.typescript.subprocess.run',
        lambda *_args, **_kwargs: Result())
    with pytest.raises(RuntimeError, match='format failed'):
        backend.format_files(['/project/src/sample.ts'])


def test_lint_installs_project_dependencies_before_oxlint(
    monkeypatch: Any, tmp_path: Path,
) -> None:
    backend = TypeScriptBackend.__new__(TypeScriptBackend)
    project = tmp_path / 'generated'
    source = project / 'src' / 'sample.ts'
    source.parent.mkdir(parents=True)
    source.write_text('', encoding='utf-8')
    (project / 'package.json').write_text('{}', encoding='utf-8')
    monkeypatch.setattr(
        'marsha.backends.typescript.shutil.which',
        lambda name: '/bin/npm' if name == 'npm' else None)
    calls: list[str] = []

    class Result:
        returncode = 0
        stdout = ''
        stderr = ''

    def run(command: list[str], **kwargs: Any) -> Result:
        del kwargs
        if 'install' in command:
            calls.append('install')
            (project / 'node_modules').mkdir()
        else:
            calls.append('oxlint')
            assert (project / 'node_modules').is_dir()
        return Result()

    monkeypatch.setattr('marsha.backends.typescript.subprocess.run', run)
    findings = backend.lint_files([str(source)])
    assert findings == {str(source): []}
    assert calls == ['install', 'oxlint']


@pytest.mark.parametrize('requested', [None, '5.7.3'])
def test_unusable_discovered_compiler_does_not_break_backend_registration(
    monkeypatch: Any, requested: str | None,
) -> None:
    monkeypatch.setattr(
        'marsha.backends.typescript.shutil.which', lambda _name: '/bin/tool')

    def fail_query(*_args: Any, **_kwargs: Any) -> Any:
        raise OSError('compiler cannot start')

    monkeypatch.setattr('marsha.backends.typescript.subprocess.run', fail_query)
    backend = TypeScriptBackend(requested)
    assert not backend.toolchain_ok()
    if requested is None:
        assert backend.target_version == ''
    else:
        assert backend.target_version == requested
