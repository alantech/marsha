"""Rust backend for generated Cargo projects."""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import subprocess
import tomllib
import urllib.parse
from pathlib import Path

from mistletoe import ast_renderer
from mistletoe.block_token import Document

from marsha.backends.base import LanguageBackend
from marsha.meta import MarshaMeta, void_note
from marsha.tools import (
    CATEGORY_INSTALLED_ENV,
    CATEGORY_REGISTRY,
    RESULT_CHAR_LIMIT,
    SEARCH_RESULT_COUNT,
    ToolCommand,
    ToolContext,
    assert_public_url,
    http_get,
    truncate,
)
from marsha.backends.rust_runtime import RUNTIME_MODULE, render_rust_main
from marsha.utils import create_subprocess_exec, read_file, run_subprocess, write_file

_ORACLE_BEGIN = "// MARSHA_ORACLE_BEGIN"
_ORACLE_END = "// MARSHA_ORACLE_END"
_RUNTIME_BEGIN = "// MARSHA_RUNTIME_BEGIN"
_RUNTIME_END = "// MARSHA_RUNTIME_END"
_VERSION_RE = re.compile(r"(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)\Z")
_CRATE_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*\Z")
_SYMBOL_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")


def _cargo_package_name(input_stem: str) -> str:
    """Return a Cargo-valid name for digit-leading input stems."""
    if input_stem and input_stem[0] in "0123456789":
        return f"marsha_{input_stem}"
    return input_stem


_RUST_DECL_RE = re.compile(
    r"\bpub\s+(?:async\s+)?(?:fn|struct|enum|trait|type|const|static|mod)\s+"
    r"([A-Za-z_][A-Za-z0-9_]*)"
)


class RustBackendError(RuntimeError):
    """Invalid Rust backend configuration or generated artifacts."""


_CLI_REQUIREMENTS = """The generated binary must provide the complete runnable interface below.
Use clap and serde/serde_json for the CLI and typed JSON values, and tiny_http's blocking
request/response API for HTTP. Select a function with -c/--func; use the last generated
function in source order by default. Let clap produce its native invalid-selection diagnostic,
on stderr with its native nonzero status. Support positional arguments, -j/--force-json,
-t/--force-text, -i/--stdin, -f/--infile, -o/--outfile, and -s/--serve PORT; serving ignores
all other CLI options. Input precedence is stdin, then infile, then positional arguments.
JSON mode parses stdin/file as one JSON value and positional arguments individually; text mode
uses stdin/file as one raw string and positional values as strings. Automatic input mode parses
stdin/file as one JSON value or falls back to raw text, and parses positional arguments
individually as JSON when possible. JSON values must deserialize into the declared Rust
parameter types. Raw text can satisfy String parameters; incompatible input produces a clear
error. If both force flags appear, JSON wins. Reject extra positional arguments. Require exact
arity unless omitted trailing parameters are exposed as equivalent optional parameters by the
generated function; report `expected N arguments, got M` or
`expected between N and M arguments, got K` as applicable. Errors print `error: <message>\\n`
only to stderr and exit 1, without a traceback. JSON output mode emits JSON; text mode emits
String results verbatim and compact JSON for other results. Without force flags, stdin/file
selects JSON output iff its entire payload parses as JSON; positional input selects JSON iff
at least one argument parses as JSON; no positional input defaults to text. Write output to
outfile if specified, otherwise stdout.

Expose one HTTP route /<function-name> per function. GET invokes only zero-argument functions
and returns JSON; GET on a function with arguments returns 400. POST media type
application/json is case-insensitive and permits parameters such as charset=utf-8; a JSON
array is positional arguments and any other JSON value is one argument. Other media types are
raw UTF-8 text, passed as one string. Successful JSON requests return JSON; successful raw
requests return text using the same String-versus-compact-JSON rule as text CLI output.
Unknown routes return 404. Invalid JSON and function/input errors return 400, as a JSON object
with exactly the `error` field for JSON requests and plain text for raw requests. Invalid
UTF-8 in raw requests returns plain text `Invalid UTF-8 request body (base64: <standard
padded base64>)`; invalid UTF-8 in JSON requests returns `{"error":"Invalid JSON provided"}`.
"""

_ORACLE_RULES = """Write faithful Rust unit tests for the assignment examples only. Put them in
a complete `#[cfg(test)] mod tests { ... }` module suitable for appending to `src/lib.rs`, and
use `use super::*;` as needed. Do not test invented behavior or implementation details.
"""


class RustBackend(LanguageBackend):
    """A single Cargo project with its oracle kept inline in src/lib.rs."""

    id = "rust"
    code_fence_lang = "rust"
    _toolchain_path: str | None = None

    def __init__(self, target_version: str | None = None) -> None:
        self._toolchain: str | None = None
        self._installed: tuple[int, int, int] | None = None
        try:
            self._installed = self._read_rustc_version()
        except (RustBackendError, OSError, subprocess.SubprocessError, TimeoutError):
            # Registry import must remain usable when Rust is not installed. The
            # unavailable result is surfaced by toolchain_ok / explicit resolution.
            self._installed = None
        if target_version is None:
            self.target_version = (
                ".".join(map(str, self._installed)) if self._installed else "unknown"
            )
        else:
            self.target_version = self.resolve_target_version(target_version)

    def _read_rustc_version(self) -> tuple[int, int, int]:
        executable = shutil.which("rustc")
        if executable is None:
            raise RustBackendError("Rust toolchain unavailable: rustc not found")
        result = subprocess.run(
            [executable, "--version"],
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
        match = re.search(r"\brustc\s+(\d+\.\d+\.\d+)(?:\s|$)", result.stdout)
        if match is None or _VERSION_RE.fullmatch(match.group(1)) is None:
            raise RustBackendError(
                "Rust toolchain unavailable: could not determine rustc version"
            )
        major, minor, patch = (int(part) for part in match.group(1).split("."))
        return major, minor, patch

    def resolve_target_version(self, requested: str | None) -> str:
        if requested is not None and _VERSION_RE.fullmatch(requested) is None:
            raise RustBackendError(
                f"Invalid target version: {requested!r} (expected a stable Rust X.Y.Z version)"
            )
        installed = self._installed
        if installed is None:
            try:
                installed = self._read_rustc_version()
                self._installed = installed
            except (RustBackendError, OSError, subprocess.SubprocessError, TimeoutError) as exc:
                raise RustBackendError(f"Rust toolchain unavailable: {exc}") from exc
        version = requested or ".".join(map(str, installed))
        requested_tuple = tuple(int(part) for part in version.split("."))
        if requested_tuple > installed:
            raise RustBackendError(
                f"Rust toolchain unavailable: requested {version}, installed "
                f"{'.'.join(map(str, installed))}"
            )
        return version

    def project_root(self, fn: str) -> str:
        return os.path.join("generated", fn)

    def source_name(self, fn: str) -> str:
        return "src/lib.rs"

    def test_name(self, fn: str) -> str:
        # The oracle is not a separate artifact; this is the containing source path
        # for legacy callers that need to locate the inline test module.
        return "src/lib.rs"

    def manifest_name(self) -> str:
        return "Cargo.toml"

    def artifact_contract(self, fn: str) -> list[tuple[str, str]]:
        return [
            ("source", "src/lib.rs"),
            ("executable", "src/main.rs"),
            ("manifest", "Cargo.toml"),
        ]

    @property
    def inline_oracle(self) -> bool:
        return True

    def _sections(self, markdown: str) -> list[tuple[str, str]]:
        ast = ast_renderer.get_ast(Document(markdown))
        sections: list[tuple[str, str]] = []
        name = ""
        for section in ast["children"]:
            if section["type"] == "Heading":
                name = "".join(
                    child.get("content", "") for child in section.get("children", [])
                ).strip()
            elif section["type"] == "CodeFence":
                children = section.get("children", [])
                content = children[0].get("content", "") if children else ""
                if content:
                    sections.append((name, content))
        return sections

    def _validate_sections(self, markdown: str, expected: list[str]) -> bool:
        sections = self._sections(markdown)
        return [name for name, _ in sections] == expected

    def compose(self, impl: str, oracle: str) -> dict[str, str]:
        impl_sections = dict(self._sections(impl))
        oracle_sections = dict(self._sections(oracle))
        library = impl_sections.get("src/lib.rs")
        oracle_module = oracle_sections.get("src/lib.rs")
        manifest = impl_sections.get("Cargo.toml")
        if library is None or oracle_module is None:
            raise RustBackendError("Rust artifacts must include src/lib.rs")
        if manifest is None:
            raise RustBackendError("Rust implementation is missing Cargo.toml")
        if _ORACLE_BEGIN in library or _ORACLE_END in library:
            raise RustBackendError("Rust implementation contains reserved oracle markers")
        if _RUNTIME_BEGIN in library or _RUNTIME_END in library:
            raise RustBackendError("Rust implementation contains reserved runtime markers")
        if "pub mod marsha_runtime" in library:
            raise RustBackendError("Rust implementation contains reserved runtime module")
        try:
            package = tomllib.loads(manifest)["package"]
            crate_name = str(package["name"])
        except (tomllib.TOMLDecodeError, KeyError, TypeError):
            raise RustBackendError("Rust implementation has an invalid Cargo package") from None
        library = (
            library.rstrip()
            + "\n\n"
            + _RUNTIME_BEGIN
            + "\n"
            + RUNTIME_MODULE.strip()
            + "\n"
            + _RUNTIME_END
            + "\n\n"
            + _ORACLE_BEGIN
            + "\n"
            + oracle_module.strip()
            + "\n"
            + _ORACLE_END
            + "\n"
        )
        return {
            "src/lib.rs": library,
            "src/main.rs": render_rust_main(crate_name),
            "Cargo.toml": manifest,
        }

    def _valid_manifest(self, content: str, name: str) -> bool:
        try:
            manifest = tomllib.loads(content)
        except tomllib.TOMLDecodeError:
            return False
        package = manifest.get("package")
        dependencies = manifest.get("dependencies")
        if not isinstance(package, dict) or not isinstance(dependencies, dict):
            return False
        if (
            package.get("name") != name
            or _CRATE_RE.fullmatch(name) is None
            or package.get("version") != "0.1.0"
            or package.get("edition") != "2021"
            or package.get("rust-version") != self.target_version
        ):
            return False
        serde = dependencies.get("serde")
        return (
            {"clap", "serde_json", "tiny_http", "base64"} <= dependencies.keys()
            and isinstance(serde, dict)
            and "derive" in serde.get("features", [])
        )

    def validate_markdown(self, doc: str, kind: str, name: str) -> bool:
        if kind == "impl":
            if not self._validate_sections(doc, ["src/lib.rs", "Cargo.toml"]):
                return False
            manifest = dict(self._sections(doc))["Cargo.toml"]
            return self._valid_manifest(manifest, _cargo_package_name(name))
        if kind == "oracle":
            return self._validate_sections(doc, ["src/lib.rs"])
        if kind == "unit":
            return self._validate_sections(doc, [name])
        return False

    def oracle_from_source(self, source: str) -> str:
        match = re.search(
            re.escape(_ORACLE_BEGIN) + r"\n(.*?)\n" + re.escape(_ORACLE_END),
            source,
            flags=re.DOTALL,
        )
        if match is None:
            return ""
        return f"# src/lib.rs\n\n```rust\n{match.group(1)}\n```\n"

    def implementation_from_source(self, source: str) -> str:
        for begin, end in (
            (_RUNTIME_BEGIN, _RUNTIME_END),
            (_ORACLE_BEGIN, _ORACLE_END),
        ):
            source = re.sub(
                r"\n*"
                + re.escape(begin)
                + r"\n.*?\n"
                + re.escape(end)
                + r"\n*",
                "\n",
                source,
                flags=re.DOTALL,
            )
        return source

    def replace_inline_oracle(self, source_path: str, oracle_markdown: str) -> None:
        sections = self._sections(oracle_markdown)
        if len(sections) != 1 or sections[0][0] != "src/lib.rs":
            raise RustBackendError("Invalid Rust oracle artifact")
        source = read_file(source_path)
        if not isinstance(source, str):
            raise RustBackendError(f"Could not read Rust source: {source_path}")
        replacement = _ORACLE_BEGIN + "\n" + sections[0][1].strip() + "\n" + _ORACLE_END
        updated, count = re.subn(
            re.escape(_ORACLE_BEGIN) + r"\n.*?\n" + re.escape(_ORACLE_END),
            replacement,
            source,
            count=1,
            flags=re.DOTALL,
        )
        if count != 1:
            raise RustBackendError("Could not find inline Rust oracle markers")
        write_file(source_path, updated)

    def oracle_prompt(self, meta: MarshaMeta) -> str:
        return f"""You are an experienced Rust engineer writing an oracle test module.
The assignment is in Markdown. {void_note(meta)}
{_ORACLE_RULES}
Return only Markdown with exactly one section headed `src/lib.rs`, containing a Rust
code fence. The fenced content must be the complete test module, not a second implementation.
"""

    def impl_prompt(self, meta: MarshaMeta) -> str:
        types = (
            "Convert every Marsha record definition into an idiomatic Rust struct with "
            "appropriate fields and derives. Keep functions that share an impl block together."
            if meta.types
            else "Keep related functions and types organized idiomatically."
        )
        return f"""You are a senior Rust engineer implementing a Cargo project for rustc {self.target_version}.
The assignment is authoritative. {types}
Use serde derives for JSON-compatible record types and parameter/result types. Implement
functions in `src/lib.rs`; the oracle test module is supplied separately and will be appended
to that source. Do not implement CLI or HTTP runtime code; the backend injects it.
Expose `pub fn marsha_functions() -> Vec<Box<dyn MarshaFunction>>` in source order. Implement
one adapter per generated function using `marsha_runtime::MarshaFunction`, with static
`marsha_runtime::Parameter` metadata in parameter order (`name`, `type_name`, `optional`).
Each adapter must deserialize JSON values into the declared parameter types, accept raw input
only for String parameters, and honor trailing optional arguments. Route only the typed
generated-function call through `marsha_runtime::invoke_generated(|| ...)` so panics become
clean errors; keep input parsing and result serialization outside that panic boundary. Then
serialize the result to `serde_json::Value`. The runtime module is appended by Marsha.
Generate `Cargo.toml` with package name `{_cargo_package_name(meta.filename)}`, version `0.1.0`,
`edition = "2021"`, `rust-version = "{self.target_version}"`, and required dependencies including clap, serde
with derive support, serde_json, tiny_http, and base64. Do not translate generated code
automatically from another language.
Return only Markdown with exactly two sections, in this order:
`src/lib.rs` (rust code) and `Cargo.toml` (toml code). The library section contains the
implementation only, without the oracle module or CLI runtime.
"""

    def diagnose_prompt(self) -> str:
        return """Diagnose the Rust implementation and its inline oracle using the assignment and test output.
Choose implementation unless the oracle asserts behavior not required by the assignment.
Reply with only {"fault":"implementation","reason":"..."} or
{"fault":"test","reason":"..."}.
"""

    def fix_impl_prompt(self, meta: MarshaMeta) -> str:
        return """Fix the Rust implementation to satisfy the assignment and inline oracle.
Do not weaken or edit the oracle. Keep record types idiomatic Rust structs and maintain
Cargo project compilation. Return only a Markdown implementation document with exactly
`src/lib.rs` and `Cargo.toml` sections in that order.
"""

    def correct_test_prompt(self, meta: MarshaMeta) -> str:
        return """Correct only the Rust oracle module where it contradicts the assignment.
Keep all valid assertions and do not weaken tests to hide implementation defects. Return
only Markdown with one `src/lib.rs` heading and a Rust code fence containing a complete
`#[cfg(test)] mod tests { ... }` module.
"""

    def lint_fix_prompt(self, filename: str) -> str:
        return f"""Fix Rust compiler/clippy findings in `{filename}` without changing required behavior.
Preserve the assignment and oracle. Return only one Markdown section headed `{filename}` with
the corrected Rust source in a rust code fence.
"""

    def format_files(self, paths: list[str]) -> None:
        if not paths:
            return
        root = Path(paths[0]).resolve().parent
        if root.name == "src":
            root = root.parent
        result = subprocess.run(
            ["cargo", "fmt", "--all"],
            cwd=root,
            check=False,
            capture_output=True,
            text=True,
            timeout=120,
        )
        if result.returncode:
            raise RustBackendError((result.stdout + result.stderr).strip())

    def lint_files(self, paths: list[str]) -> dict[str, list[str]]:
        findings: dict[str, list[str]] = {path: [] for path in paths}
        if not paths:
            return findings
        root = Path(paths[0]).resolve().parent
        if root.name == "src":
            root = root.parent
        if shutil.which("cargo") is None:
            return {
                path: ["Rust toolchain unavailable: cargo not found"] for path in paths
            }
        result = subprocess.run(
            ["cargo", "clippy", "--all-targets", "--message-format", "short"],
            cwd=root,
            check=False,
            capture_output=True,
            text=True,
            timeout=180,
        )
        output = (result.stdout + result.stderr).strip()
        if result.returncode:
            finding = output or "cargo clippy failed"
            for path in paths:
                findings[path].append(finding)
        return findings

    async def run_tests(
        self, code_file: str, test_file: str, manifest: str | None, debug: bool = False
    ) -> tuple[bool | None, str]:
        cargo = shutil.which("cargo")
        if cargo is None or not self.toolchain_ok():
            return None, "could not run: Rust toolchain unavailable"
        root = Path(code_file).resolve().parent
        if root.name == "src":
            root = root.parent
        if not (root / "Cargo.toml").is_file():
            return None, "could not run: Cargo.toml not found"
        try:
            stream = await create_subprocess_exec(
                cargo,
                "test",
                "--manifest-path",
                str(root / "Cargo.toml"),
                cwd=root,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, stderr = await run_subprocess(stream, 180)
        except Exception as exc:  # noqa: BLE001 - execution failures mean tests could not run
            return None, f"could not run: {exc}"
        result = f"{stdout}{stderr}"
        return stream.returncode == 0, result

    def make_executable(self, path: str) -> None:
        # The runnable CLI is generated as src/main.rs, not appended to the library.
        return None

    def persona_guidance(self) -> str:
        return (
            "This is a Rust Cargo project. Keep generated record shapes as idiomatic structs, "
            "respect ownership and borrowing, use serde derives for JSON, and keep crate "
            "dependencies in Cargo.toml."
        )

    def toolchain(self) -> str:
        if self._toolchain is None:
            path = shutil.which("rustc")
            if path is None:
                raise RustBackendError("Rust toolchain not found")
            self._toolchain = path
        return self._toolchain

    def toolchain_ok(self) -> bool:
        try:
            self.toolchain()
            if shutil.which("cargo") is None:
                return False
            installed = self._read_rustc_version()
            self._installed = installed
            if self.target_version != "unknown":
                return (
                    tuple(int(p) for p in self.target_version.split(".")) <= installed
                )
            self.target_version = ".".join(map(str, installed))
            return True
        except (RustBackendError, OSError, subprocess.SubprocessError, TimeoutError):
            return False

    def _cargo_env(self, ctx: ToolContext) -> bool:
        return bool(ctx.workdir and Path(ctx.workdir, "Cargo.toml").is_file())

    def installed_env_usable(self, ctx: ToolContext) -> bool:
        return self._cargo_env(ctx) and shutil.which("cargo") is not None

    def tool_commands(self, ctx: ToolContext) -> dict[str, ToolCommand]:
        commands = super().tool_commands(ctx)
        commands.update(
            {
                "search-dependencies": ToolCommand(
                    "search-dependencies",
                    CATEGORY_REGISTRY,
                    '$ search-dependencies "query"',
                    "search crates.io for Rust crates",
                    lambda args, _ctx=ctx: self.search_dependencies(args, _ctx),
                ),
                "dependency-docs": ToolCommand(
                    "dependency-docs",
                    CATEGORY_REGISTRY,
                    "$ dependency-docs <crate> [version]",
                    "show crates.io metadata and documentation for a Rust crate",
                    lambda args, _ctx=ctx: self.dependency_docs(args, _ctx),
                ),
                "list-dependencies": ToolCommand(
                    "list-dependencies",
                    CATEGORY_INSTALLED_ENV,
                    "$ list-dependencies",
                    "list dependencies in the candidate Cargo project",
                    lambda args, _ctx=ctx: self.list_dependencies(args, _ctx),
                ),
                "show-dependency": ToolCommand(
                    "show-dependency",
                    CATEGORY_INSTALLED_ENV,
                    "$ show-dependency <crate>",
                    "show the selected version of a dependency in the candidate Cargo project",
                    lambda args, _ctx=ctx: self.show_dependency(args, _ctx),
                ),
                "list-symbols": ToolCommand(
                    "list-symbols",
                    CATEGORY_INSTALLED_ENV,
                    "$ list-symbols <crate>",
                    "list public Rust declarations in an installed dependency",
                    lambda args, _ctx=ctx: self.list_symbols(args, _ctx),
                ),
                "show-symbol": ToolCommand(
                    "show-symbol",
                    CATEGORY_INSTALLED_ENV,
                    "$ show-symbol <crate> <symbol>",
                    "show a public declaration from an installed Rust dependency",
                    lambda args, _ctx=ctx: self.show_symbol(args, _ctx),
                ),
            }
        )
        return commands

    async def search_dependencies(self, args: list[str], ctx: ToolContext) -> str:
        if not args:
            return 'error: search-dependencies needs a query, e.g. $ search-dependencies "http client"'
        url = (
            "https://crates.io/api/v1/crates?q="
            + urllib.parse.quote_plus(" ".join(args))
            + f"&per_page={SEARCH_RESULT_COUNT}"
        )
        try:
            _, _, body = await http_get(url)
            data = json.loads(body.decode("utf-8"))
            lines = [
                f"{item.get('id', '?')} — {item.get('max_version', '?')}: "
                f"{item.get('description', '')}"
                for item in data.get("crates", [])
            ]
            return truncate("\n".join(lines) or "No crates found.")
        except Exception as exc:  # noqa: BLE001 - fake-terminal tools return errors as text
            return f"error: crates.io search failed: {exc}"

    async def dependency_docs(self, args: list[str], ctx: ToolContext) -> str:
        if not args or _CRATE_RE.fullmatch(args[0]) is None:
            return "error: dependency-docs needs a valid crate name"
        name = args[0]
        try:
            _, _, body = await http_get(f"https://crates.io/api/v1/crates/{name}")
            crate = json.loads(body.decode("utf-8")).get("crate", {})
            version = args[1] if len(args) > 1 else crate.get("newest_version", "")
            description = crate.get("description", "")
            docs = f"https://docs.rs/{name}/{version}/"
            assert_public_url(docs)
            return truncate(
                f"{name} {version}\n{description}\nDocumentation: {docs}\n"
                f"Repository: {crate.get('repository') or ''}"
            )
        except Exception as exc:  # noqa: BLE001 - fake-terminal tools return errors as text
            return f"error: could not look up crate {name}: {exc}"

    async def _cargo(self, ctx: ToolContext, *arguments: str) -> tuple[int | None, str]:
        if not ctx.workdir or shutil.which("cargo") is None:
            return None, "cargo or candidate project unavailable"
        try:
            process = await create_subprocess_exec(
                "cargo",
                *arguments,
                "--manifest-path",
                str(Path(ctx.workdir) / "Cargo.toml"),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=ctx.workdir,
            )
            stdout, stderr = await run_subprocess(process, 60)
            return process.returncode, f"{stdout}{stderr}".strip()
        except (OSError, subprocess.SubprocessError, TimeoutError) as exc:
            return None, str(exc)

    async def list_dependencies(self, args: list[str], ctx: ToolContext) -> str:
        code, output = await self._cargo(ctx, "tree", "--depth", "1")
        return (
            output
            if code == 0
            else f"error: could not list Rust dependencies: {output}"
        )

    async def show_dependency(self, args: list[str], ctx: ToolContext) -> str:
        if not args or _CRATE_RE.fullmatch(args[0]) is None:
            return "error: show-dependency needs a valid crate name"
        code, output = await self._cargo(ctx, "tree", "--invert", args[0])
        return (
            output if code == 0 else f"error: could not show Rust dependency: {output}"
        )

    def _crate_sources(self, crate: str) -> list[Path]:
        if _CRATE_RE.fullmatch(crate) is None:
            return []
        cargo_home = Path(os.environ.get("CARGO_HOME", Path.home() / ".cargo"))
        roots = sorted((cargo_home / "registry" / "src").glob("*"))
        matching: list[Path] = []
        normalized = crate.replace("-", "_")
        for root in roots:
            matching.extend(root.glob(f"{crate}-*/src/**/*.rs"))
            if not matching and normalized != crate:
                matching.extend(root.glob(f"{normalized}-*/src/**/*.rs"))
        return matching

    async def list_symbols(self, args: list[str], ctx: ToolContext) -> str:
        if not args:
            return "error: list-symbols needs a crate name"
        sources = self._crate_sources(args[0])
        if not sources:
            return f"error: no installed Rust source found for {args[0]}"
        symbols: set[str] = set()
        for path in sources:
            try:
                source = path.read_text(encoding="utf-8")
            except OSError:
                continue
            symbols.update(_RUST_DECL_RE.findall(source))
        return truncate("\n".join(sorted(symbols)) or "No public declarations found.")

    async def show_symbol(self, args: list[str], ctx: ToolContext) -> str:
        if len(args) < 2 or _SYMBOL_RE.fullmatch(args[1]) is None:
            return "error: show-symbol needs a crate and a valid symbol name"
        for path in self._crate_sources(args[0]):
            try:
                lines = path.read_text(encoding="utf-8").splitlines()
            except OSError:
                continue
            for index, line in enumerate(lines):
                if _RUST_DECL_RE.search(line) and re.search(
                    rf"\b{re.escape(args[1])}\b", line
                ):
                    start = index
                    while start > 0 and lines[start - 1].lstrip().startswith("///"):
                        start -= 1
                    excerpt = "\n".join(lines[start:min(index + 8, len(lines))])
                    return truncate(excerpt, RESULT_CHAR_LIMIT)
        return f"error: could not find public symbol {args[1]} in {args[0]}"
