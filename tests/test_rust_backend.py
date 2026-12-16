"""Focused tests for the Rust target backend."""

from __future__ import annotations

import asyncio
import shutil
from pathlib import Path
from typing import ClassVar

import pytest

from marsha.backends.rust import RustBackend


@pytest.fixture
def backend(monkeypatch: pytest.MonkeyPatch) -> RustBackend:
    monkeypatch.setattr(RustBackend, "_read_rustc_version", lambda self: (1, 82, 0))
    return RustBackend()


def test_rust_versions_are_stable_and_bounded(backend: RustBackend) -> None:
    assert backend.target_version == "1.82.0"
    assert RustBackend("1.81.9").target_version == "1.81.9"
    for invalid in ("1.82", "1.82.0-alpha", "v1.82.0", "01.2.3", ""):
        with pytest.raises(Exception, match="Invalid target version"):
            RustBackend(invalid)
    with pytest.raises(Exception, match="toolchain unavailable"):
        RustBackend("1.82.1")


def test_artifact_contract_and_compose_keep_oracle_inline(backend: RustBackend) -> None:
    assert backend.project_root("sample") == "generated/sample"
    assert backend.source_name("sample") == "src/lib.rs"
    assert backend.test_name("sample") == "src/lib.rs"
    assert backend.manifest_name() == "Cargo.toml"
    assert backend.artifact_contract("sample") == [
        ("source", "src/lib.rs"),
        ("executable", "src/main.rs"),
        ("manifest", "Cargo.toml"),
    ]
    impl = """# src/lib.rs

```rust
pub fn answer() -> i32 { 42 }
pub fn marsha_functions() -> Vec<Box<dyn MarshaFunction>> { Vec::new() }
```

# Cargo.toml

```toml
[package]
name = "sample-crate"
version = "0.1.0"
edition = "2021"
rust-version = "1.82.0"

[dependencies]
clap = "4"
serde = { version = "1", features = ["derive"] }
serde_json = "1"
tiny_http = "0.12"
base64 = "0.22"
```
"""
    oracle = """# src/lib.rs

```rust
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn oracle() { assert_eq!(answer(), 42); }
}
```
"""
    files = backend.compose(impl, oracle)
    assert list(files) == ["src/lib.rs", "src/main.rs", "Cargo.toml"]
    assert "#[cfg(test)]" in files["src/lib.rs"]
    assert "pub mod marsha_runtime" in files["src/lib.rs"]
    assert "expected between" in files["src/main.rs"]
    assert "STANDARD.encode(&bytes)" in files["src/main.rs"]
    assert "use sample_crate::marsha_functions" in files["src/main.rs"]
    implementation = backend.implementation_from_source(files["src/lib.rs"])
    assert "mod tests" not in implementation
    assert "marsha_runtime" not in implementation
    assert "MARSHA_RUNTIME" not in implementation
    assert "MARSHA_ORACLE" not in implementation


def test_inline_oracle_can_be_replaced(tmp_path: Path, backend: RustBackend) -> None:
    path = tmp_path / "lib.rs"
    path.write_text(
        "pub fn f() -> i32 { 1 }\n\n"
        + "// MARSHA_ORACLE_BEGIN\nold\n// MARSHA_ORACLE_END\n",
        encoding="utf-8",
    )
    replacement = """# src/lib.rs

```rust
#[cfg(test)]
mod tests { #[test] fn new_test() {} }
```
"""
    backend.replace_inline_oracle(str(path), replacement)
    result = path.read_text(encoding="utf-8")
    assert "new_test" in result
    assert "old" not in result


def test_prompts_require_typed_adapters_and_backend_runtime(
    backend: RustBackend,
) -> None:
    class Meta:
        filename = "sample"
        types: ClassVar[list[str]] = ["type Point"]
        functions: ClassVar[list[str]] = []
        void_funcs: ClassVar[list[str]] = []

    prompt = backend.impl_prompt(Meta())  # type: ignore[arg-type]
    assert 'rust-version = "1.82.0"' in prompt
    assert "struct" in prompt
    assert "Cargo.toml" in prompt
    assert "marsha_functions()" in prompt
    assert "MarshaFunction" in prompt
    assert "CLI or HTTP runtime" in prompt
    Meta.filename = "1sample"
    assert "package name `marsha_1sample`" in backend.impl_prompt(
        Meta()  # type: ignore[arg-type]
    )


def test_backend_registers_six_target_tools(backend: RustBackend) -> None:
    commands = backend.tool_commands(None)  # type: ignore[arg-type]
    expected = {
        "search-dependencies",
        "dependency-docs",
        "list-dependencies",
        "show-dependency",
        "list-symbols",
        "show-symbol",
    }
    assert expected <= commands.keys()
    assert all(commands[name].handler is not None for name in expected)


def test_run_tests_uses_unavailable_contract_when_cargo_is_missing(
    tmp_path: Path, backend: RustBackend, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("marsha.backends.rust.shutil.which", lambda name: None)
    code = tmp_path / "src" / "lib.rs"
    code.parent.mkdir()
    code.write_text("#[cfg(test)] mod tests {}", encoding="utf-8")
    passed, output = asyncio.run(backend.run_tests(
        str(code), str(code), str(tmp_path / "Cargo.toml")))
    assert passed is None
    assert "could not run" in output and "unavailable" in output


@pytest.mark.parametrize(("test_source", "expected"), [
    ("#[test] fn oracle() { assert_eq!(2 + 2, 4); }", True),
    ("#[test] fn oracle() { assert_eq!(2 + 2, 5); }", False),
])
def test_run_tests_reports_real_cargo_result(
    tmp_path: Path, backend: RustBackend, test_source: str, expected: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if shutil.which("cargo") is None or shutil.which("rustc") is None:
        pytest.skip("Rust toolchain unavailable")
    project = tmp_path
    (project / "Cargo.toml").write_text(
        '[package]\nname = "rust_backend_smoke"\nversion = "0.1.0"\nedition = "2021"\n',
        encoding="utf-8",
    )
    source = project / "src" / "lib.rs"
    source.parent.mkdir()
    source.write_text(f"#[cfg(test)] mod tests {{ {test_source} }}", encoding="utf-8")
    original_create_subprocess_exec = asyncio.create_subprocess_exec
    working_directories: list[object] = []

    async def capture_working_directory(*args: object, **kwargs: object) -> asyncio.subprocess.Process:
        working_directories.append(kwargs.get("cwd"))
        return await original_create_subprocess_exec(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(
        "marsha.backends.rust.asyncio.create_subprocess_exec",
        capture_working_directory,
    )
    passed, output = asyncio.run(backend.run_tests(
        str(source), str(source), str(project / "Cargo.toml")))
    assert passed is expected
    assert "test result:" in output
    assert working_directories == [project]


def test_rust_manifest_validation_requires_target_and_runtime_dependencies(
    backend: RustBackend,
) -> None:
    implementation = """# src/lib.rs

```rust
pub fn answer() -> i32 { 42 }
```

# Cargo.toml

```toml
[package]
name = "sample"
version = "0.1.0"
edition = "2021"
rust-version = "1.82.0"

[dependencies]
clap = "4"
serde = { version = "1", features = ["derive"] }
serde_json = "1"
tiny_http = "0.12"
base64 = "0.22"
```
"""
    assert backend.validate_markdown(implementation, "impl", "sample")
    canonical_numeric = implementation.replace(
        'name = "sample"', 'name = "marsha_1sample"'
    )
    assert backend.validate_markdown(canonical_numeric, "impl", "1sample")
    assert not backend.validate_markdown(implementation, "impl", "1sample")
    assert not backend.validate_markdown(
        implementation.replace('rust-version = "1.82.0"', 'rust-version = "1.81.0"'),
        "impl",
        "sample",
    )
    assert not backend.validate_markdown(
        implementation.replace('base64 = "0.22"\n', ""),
        "impl",
        "sample",
    )
