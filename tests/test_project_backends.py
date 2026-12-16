"""Shared-pipeline regression tests for project backends."""

from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import AsyncMock, patch

from marsha import backends, llm
from marsha.backends.rust import RustBackend
from marsha.backends.typescript import TypeScriptBackend
from marsha.meta import MarshaMeta


def _meta(name: str = "sample") -> MarshaMeta:
    meta = MarshaMeta(f"{name}.mrsh")
    meta.filename = name
    meta.functions = []
    meta.void_funcs = []
    meta.types = None
    return meta


def test_artifact_root_uses_project_root_for_nested_source() -> None:
    assert llm._artifact_root("/tmp/generated/sample/src/lib.rs", "src/lib.rs") == (
        "/tmp/generated/sample"
    )
    assert llm._artifact_root("/tmp/example.py", "example.py") == "/tmp"


def test_rust_test_correction_replaces_only_inline_oracle(tmp_path: Path) -> None:
    backend = RustBackend.__new__(RustBackend)
    source_path = tmp_path / "sample" / "src" / "lib.rs"
    source_path.parent.mkdir(parents=True)
    source_path.write_text(
        "pub fn answer() -> i32 { 42 }\n"
        "// MARSHA_ORACLE_BEGIN\n"
        "#[cfg(test)] mod tests { #[test] fn old() {} }\n"
        "// MARSHA_ORACLE_END\n",
        encoding="utf-8",
    )
    oracle = (
        "# src/lib.rs\n\n```rust\n"
        "#[cfg(test)] mod tests { #[test] fn corrected() {} }\n"
        "```\n"
    )
    backend.run_tests = AsyncMock(  # type: ignore[method-assign]
        side_effect=[(False, "failed"), (True, "passed")]
    )
    with (
        patch.object(backends, "current", return_value=backend),
        patch.object(
            llm, "diagnose_failure",
            new=AsyncMock(return_value={"fault": "test", "reason": "stale oracle"}),
        ),
        patch.object(llm, "correct_test", new=AsyncMock(return_value=oracle)),
    ):
        asyncio.run(
            llm.test_and_fix_files(
                _meta(), [str(source_path)], retries=2, args=None
            )
        )

    updated = source_path.read_text(encoding="utf-8")
    assert "pub fn answer() -> i32 { 42 }" in updated
    assert "fn corrected()" in updated
    assert "fn old()" not in updated


def test_typescript_implementation_fix_writes_from_project_root(
    tmp_path: Path,
) -> None:
    backend = TypeScriptBackend.__new__(TypeScriptBackend)
    source_path = tmp_path / "sample" / "src" / "sample.ts"
    source_path.parent.mkdir(parents=True)
    source_path.write_text("export const answer = 1;\n", encoding="utf-8")
    test_path = tmp_path / "sample" / "src" / "sample.test.ts"
    test_path.write_text("export {};\n", encoding="utf-8")
    implementation = (
        "# src/sample.ts\n\n```ts\nexport const answer = 2;\n```\n"
    )
    backend.run_tests = AsyncMock(  # type: ignore[method-assign]
        side_effect=[(False, "failed"), (True, "passed")]
    )
    with (
        patch.object(backends, "current", return_value=backend),
        patch.object(
            llm, "diagnose_failure",
            new=AsyncMock(
                return_value={"fault": "implementation", "reason": "wrong value"}
            ),
        ),
        patch.object(
            llm, "fix_implementation", new=AsyncMock(return_value=implementation)
        ),
    ):
        asyncio.run(
            llm.test_and_fix_files(
                _meta(),
                [str(source_path), str(test_path)],
                retries=2,
                args=None,
            )
        )

    assert source_path.read_text(encoding="utf-8") == "export const answer = 2;\n"
    assert test_path.read_text(encoding="utf-8") == "export {};\n"
