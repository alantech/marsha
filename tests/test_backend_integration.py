"""Integration regressions for backend registration and project artifact persistence."""

from pathlib import Path
from typing import Any

from marsha import backends
from marsha.base import _persist_candidate_files
from marsha.llm import _replace_rust_test_module
from marsha.utils import write_composed


def test_new_targets_are_registered_with_typescript_alias() -> None:
    assert {'python', 'rust', 'typescript'} <= set(backends.available())
    rust = backends.resolve_target('rust')
    assert rust.id == 'rust'
    assert rust.source_name('sample') == rust.test_name(
        'sample') == 'src/lib.rs'
    assert ('source', 'src/lib.rs') in rust.artifact_contract('sample')
    assert ('test', 'src/lib.rs') in rust.artifact_contract('sample')
    assert backends.resolve_target('typescript').id == 'typescript'
    assert backends.resolve_target('ts').id == 'typescript'


def test_persist_candidate_keeps_nested_and_shared_role_artifacts(
        tmp_path: Any, monkeypatch: Any) -> None:
    project = tmp_path / 'candidate'
    files = write_composed({
        'Cargo.toml': '[package]\nname = "sample"\n',
        'src/lib.rs': 'pub fn answer() -> u32 { 42 }\n#[cfg(test)] mod tests {}\n',
        'src/main.rs': 'fn main() {}\n',
    }, str(project))
    output = tmp_path / 'output'
    output.mkdir()
    monkeypatch.chdir(output)

    _persist_candidate_files(files, str(project))

    assert Path('Cargo.toml').read_text() == '[package]\nname = "sample"\n'
    assert Path('src/lib.rs').read_text() == (
        'pub fn answer() -> u32 { 42 }\n#[cfg(test)] mod tests {}\n')
    assert Path('src/main.rs').read_text() == 'fn main() {}\n'


def test_python_composed_layout_remains_flat_and_complete(
        tmp_path: Any, monkeypatch: Any) -> None:
    backend = backends.resolve_target('python')
    composed = backend.compose(
        '# sample.py\n\n```py\nprint("ok")\n```\n',
        '# sample_test.py\n\n```py\nassert True\n```\n')
    project = tmp_path / 'candidate'
    files = write_composed(composed, str(project))
    output = tmp_path / 'output'
    output.mkdir()
    monkeypatch.chdir(output)

    _persist_candidate_files(files, str(project))

    assert sorted(path.name for path in output.iterdir()) == [
        'sample.py', 'sample_test.py']
    assert Path('sample.py').read_text() == 'print("ok")\n'
    assert Path('sample_test.py').read_text() == 'assert True\n'


def test_rust_oracle_correction_preserves_implementation() -> None:
    source = (
        'pub fn answer() -> u32 { 42 }\n\n'
        '#[cfg(test)]\nmod tests {\n    use super::*;\n\n'
        '    #[test]\n    fn old_oracle() { assert_eq!(answer(), 41); }\n}\n'
    )
    correction = (
        '# src/lib.rs\n\n```rust\n'
        '#[cfg(test)]\nmod tests {\n    use super::*;\n\n'
        '    #[test]\n    fn corrected_oracle() { assert_eq!(answer(), 42); }\n'
        '}\n```\n'
    )

    updated = _replace_rust_test_module(source, correction)

    assert updated.startswith('pub fn answer() -> u32 { 42 }')
    assert 'old_oracle' not in updated
    assert 'corrected_oracle' in updated
