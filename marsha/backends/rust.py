"""Rust language backend for generated Cargo projects."""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import subprocess
import tomllib
import urllib.parse
from typing import Any

from mistletoe import ast_renderer
from mistletoe.block_token import Document

from marsha.backends.base import LanguageBackend
from marsha.meta import MarshaMeta, void_note
from marsha.tools import (
    CATEGORY_INSTALLED_ENV,
    CATEGORY_REGISTRY,
    RESULT_CHAR_LIMIT,
    SEARCH_RESULT_COUNT,
    SNIPPET_CHAR_LIMIT,
    ToolCommand,
    ToolContext,
    http_get,
    truncate,
)
from marsha.utils import read_file, run_subprocess

_REQUIRED_DEPENDENCIES = {"clap", "serde", "serde_json", "tiny_http"}
_VERSION_RE = re.compile(
    r"^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)$")
_RUSTC_RE = re.compile(
    r"^rustc ((?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*))(?:\s|\()")


def _version_tuple(version: str) -> tuple[int, int, int]:
    match = _VERSION_RE.fullmatch(version)
    if match is None:
        raise ValueError(version)
    return (int(match.group(1)), int(match.group(2)), int(match.group(3)))


def _rustc_version() -> str:
    rustc = shutil.which("rustc")
    if rustc is None:
        raise RuntimeError("Rust toolchain not found (rustc is unavailable)")
    try:
        result = subprocess.run(
            [rustc, "--version"], capture_output=True, text=True, check=True, timeout=10
        )
    except (OSError, subprocess.SubprocessError) as error:
        raise RuntimeError(f"Rust toolchain not available: {error}") from error
    match = _RUSTC_RE.match(result.stdout.strip())
    if match is None:
        raise RuntimeError(
            "Rust toolchain unavailable: rustc is not a stable compiler")
    return match.group(1)


def _sections(markdown: str) -> list[tuple[str, str]]:
    document: Any = ast_renderer.get_ast(Document(markdown))
    sections: list[tuple[str, str]] = []
    filename = ""
    for section in document["children"]:
        if section["type"] == "Heading":
            filename = section["children"][0]["content"].strip()
        elif section["type"] == "CodeFence":
            content = section["children"][0]["content"]
            if content:
                sections.append((filename, content))
    return sections


def _rust_test_parts(source: str) -> tuple[str, str | None]:
    """Split a trailing inline Rust oracle from the implementation source."""
    pattern = r"(?ms)^\s*#\[cfg\(test\)\]\s*mod tests\s*\{.*\}\s*$"
    match = re.search(pattern, source)
    if match is None:
        return source.rstrip(), None
    return source[:match.start()].rstrip(), match.group(0).strip()


def _markdown_code(markdown: str) -> str:
    sections = _sections(markdown)
    return sections[0][1].strip() if sections else markdown.strip()


def _parse_manifest(text: str) -> dict[str, Any] | None:
    try:
        parsed: Any = tomllib.loads(text)
    except tomllib.TOMLDecodeError, TypeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _cargo_package_name(name: str) -> bool:
    return bool(re.fullmatch(r"[A-Za-z0-9_-]+", name))


async def _crate_search(args: list[str], _ctx: ToolContext | None = None) -> str:
    query = " ".join(args).strip()
    if not query:
        return 'error: search-dependencies needs a query, e.g. $ search-dependencies "http client"'
    try:
        _, _, body = await http_get(
            "https://crates.io/api/v1/crates?"
            + urllib.parse.urlencode({"q": query,
                                     "per_page": SEARCH_RESULT_COUNT})
        )
        payload: Any = json.loads(body.decode("utf-8"))
        crates = payload.get("crates", []) if isinstance(payload, dict) else []
    except Exception as error:  # noqa: BLE001 - registry/network failures are best-effort tool errors
        return f"error: could not search crates.io: {error}"
    lines = [f'Crates matching "{query}" (from crates.io):']
    for crate in crates[:SEARCH_RESULT_COUNT]:
        if not isinstance(crate, dict) or not isinstance(crate.get("id"), str):
            continue
        name = crate["id"]
        description = crate.get("description")
        lines.append(f"- {name} — https://crates.io/crates/{name}")
        if isinstance(description, str) and description:
            lines.append(f"    {description[:SNIPPET_CHAR_LIMIT]}")
    if len(lines) == 1:
        return "error: no matching crates found on crates.io"
    return truncate("\n".join(lines))


async def _crate_docs(args: list[str], _ctx: ToolContext | None = None) -> str:
    if not args:
        return "error: dependency-docs needs a crate name, e.g. $ dependency-docs serde"
    name = args[0].strip()
    if not _cargo_package_name(name):
        return f"error: invalid crate name: {name}"
    url = f"https://crates.io/api/v1/crates/{urllib.parse.quote(name, safe='')}"
    if len(args) > 1:
        version = args[1].strip()
        if not _VERSION_RE.fullmatch(version):
            return f"error: invalid crate version: {version}"
        url += f"/{version}"
    try:
        _, _, body = await http_get(url)
        payload: Any = json.loads(body.decode("utf-8"))
    except Exception as error:  # noqa: BLE001 - registry/network failures are best-effort tool errors
        return f"error: could not fetch crate metadata for {name}: {error}"
    crate = payload.get("crate", {}) if isinstance(payload, dict) else {}
    version_data = payload.get(
        "version", {}) if isinstance(payload, dict) else {}
    lines = [
        f"Crate: {crate.get('id', name)} {version_data.get('num', '')}".strip()]
    if crate.get("description"):
        lines.append(f"Description: {crate['description']}")
    if crate.get("documentation"):
        lines.append(f"Docs: {crate['documentation']}")
    else:
        lines.append(f"Docs: https://docs.rs/{name}")
    if crate.get("repository"):
        lines.append(f"Repository: {crate['repository']}")
    return truncate("\n".join(lines), RESULT_CHAR_LIMIT)


async def _run_project(ctx: ToolContext, args: list[str]) -> tuple[str | None, str]:
    if not ctx.workdir:
        return None, "no candidate Cargo project is available"
    cargo = shutil.which("cargo")
    if cargo is None:
        return None, "cargo is unavailable"
    try:
        process = await asyncio.create_subprocess_exec(
            cargo,
            *args,
            cwd=ctx.workdir,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        out, err = await run_subprocess(process, timeout=30)
    except (OSError, subprocess.SubprocessError, TimeoutError) as error:
        return None, str(error)
    if process.returncode != 0:
        return None, (
            err or out or f"cargo exited with status {process.returncode}"
        ).strip()
    return out, ""


async def _list_dependencies(args: list[str], ctx: ToolContext) -> str:
    out, err = await _run_project(ctx, ["tree", "--depth", "1"])
    return (
        f"error: could not list Cargo dependencies: {err}"
        if out is None
        else truncate(out.strip())
    )


async def _show_dependency(args: list[str], ctx: ToolContext) -> str:
    if not args:
        return "error: show-dependency needs a crate name, e.g. $ show-dependency serde"
    name = args[0].strip()
    if not _cargo_package_name(name):
        return f"error: invalid crate name: {name}"
    out, err = await _run_project(ctx, ["tree", "--depth", "1", "-i", name])
    if out is None:
        return f"error: could not look up {name}: {err}"
    return truncate(out.strip())


async def _list_symbols(args: list[str], ctx: ToolContext) -> str:
    if not ctx.workdir:
        return "error: no candidate Rust project is available"
    module = args[0].strip() if args else "lib"
    module = "lib" if module == "crate" else module
    if module not in {"lib", "main"}:
        return f"error: unknown Rust module: {module}"
    filename = os.path.join(ctx.workdir, "src", f"{module}.rs")
    try:
        source = read_file(filename)
    except OSError as error:
        return f"error: could not read Rust module {module}: {error}"
    if not isinstance(source, str):
        return f"error: could not read Rust module {module}"
    symbols = re.findall(
        r"(?m)^\s*pub(?:\([^)]*\))?\s+(?:async\s+)?(?:fn|struct|enum|trait|type|const|static|mod)\s+([A-Za-z_]\w*)",
        source,
    )
    return truncate("\n".join(symbols) if symbols else "(no public symbols found)")


async def _show_symbol(args: list[str], ctx: ToolContext) -> str:
    if len(args) < 2:
        return "error: show-symbol needs a module and symbol, e.g. $ show-symbol lib calculate"
    module, symbol = args[0].strip(), args[1].strip()
    module = "lib" if module == "crate" else module
    if module not in {"lib", "main"} or not re.fullmatch(r"[A-Za-z_]\w*", symbol):
        return "error: invalid Rust module or symbol"
    filename = os.path.join(ctx.workdir or "", "src", f"{module}.rs")
    try:
        source = read_file(filename)
    except OSError as error:
        return f"error: could not read Rust module {module}: {error}"
    if not isinstance(source, str):
        return f"error: could not read Rust module {module}"
    matches = [
        f"{index}: {line}"
        for index, line in enumerate(source.splitlines(), 1)
        if re.search(rf"\b{re.escape(symbol)}\b", line)
    ]
    return truncate(
        "\n".join(
            matches) if matches else f"error: {module} has no symbol {symbol}"
    )


class RustBackend(LanguageBackend):
    """Generate one Cargo crate per Marsha input file."""

    id = "rust"
    aliases: tuple[str, ...] = ()
    code_fence_lang = "rust"

    def __init__(self, target_version: str | None = None) -> None:
        self._rustc: str | None = None
        try:
            self.target_version = self.resolve_target_version(target_version)
        except RuntimeError:
            if target_version is not None:
                raise
            # Keep target discovery usable without Rust installed; compilation setup
            # reports the toolchain as unavailable before generation begins.
            self.target_version = "unknown"

    def resolve_target_version(self, requested: str | None) -> str:
        if requested is not None:
            try:
                requested_tuple = _version_tuple(requested)
            except ValueError:
                raise ValueError(
                    f"Invalid target version: {requested!r} "
                    "(expected a stable Rust X.Y.Z version)"
                ) from None
        installed = _rustc_version()
        if requested is None:
            return installed
        if requested_tuple > _version_tuple(installed):
            raise RuntimeError(
                f"Rust toolchain unavailable: requested {requested}, installed rustc is {installed}"
            )
        return requested

    def tool_commands(self, ctx: ToolContext) -> dict[str, ToolCommand]:
        commands = super().tool_commands(ctx)
        commands.update(
            {
                "search-dependencies": ToolCommand(
                    "search-dependencies",
                    CATEGORY_REGISTRY,
                    '$ search-dependencies "query"',
                    "search crates.io for Rust dependencies",
                    lambda args, _ctx=ctx: _crate_search(args, _ctx),
                ),
                "dependency-docs": ToolCommand(
                    "dependency-docs",
                    CATEGORY_REGISTRY,
                    "$ dependency-docs <crate> [version]",
                    "fetch crate metadata and documentation links",
                    lambda args, _ctx=ctx: _crate_docs(args, _ctx),
                ),
                "list-dependencies": ToolCommand(
                    "list-dependencies",
                    CATEGORY_INSTALLED_ENV,
                    "$ list-dependencies",
                    "list dependencies in the candidate Cargo project",
                    lambda args, _ctx=ctx: _list_dependencies(args, _ctx),
                ),
                "show-dependency": ToolCommand(
                    "show-dependency",
                    CATEGORY_INSTALLED_ENV,
                    "$ show-dependency <crate>",
                    "show a dependency in the candidate Cargo project",
                    lambda args, _ctx=ctx: _show_dependency(args, _ctx),
                ),
                "list-symbols": ToolCommand(
                    "list-symbols",
                    CATEGORY_INSTALLED_ENV,
                    "$ list-symbols [crate|lib|main]",
                    "list public Rust symbols in a candidate module",
                    lambda args, _ctx=ctx: _list_symbols(args, _ctx),
                ),
                "show-symbol": ToolCommand(
                    "show-symbol",
                    CATEGORY_INSTALLED_ENV,
                    "$ show-symbol <module> <symbol>",
                    "show lines containing a Rust symbol in a candidate module",
                    lambda args, _ctx=ctx: _show_symbol(args, _ctx),
                ),
            }
        )
        return commands

    def installed_env_usable(self, ctx: ToolContext) -> bool:
        return bool(
            ctx.workdir and os.path.isfile(
                os.path.join(ctx.workdir, "Cargo.toml"))
        )

    def source_name(self, fn: str) -> str:
        return "src/lib.rs"

    def test_name(self, fn: str) -> str:
        return "src/lib.rs"

    def manifest_name(self) -> str:
        return "Cargo.toml"

    def artifact_contract(self, fn: str) -> list[tuple[str, str]]:
        return [
            ("source", "src/lib.rs"),
            ("test", "src/lib.rs"),
            ("cli", "src/main.rs"),
            ("manifest", "Cargo.toml"),
        ]

    def oracle_prompt(self, meta: MarshaMeta) -> str:
        return f"""You are a senior Rust engineer writing the oracle tests for a generated Cargo project.
Write faithful Rust unit tests for the Marsha assignment and examples. {void_note(meta)}
The tests belong in `src/lib.rs` as an inline `#[cfg(test)] mod tests` module, and will be
composed after the implementation. Import functions and types from the crate with `use super::*`.
Use idiomatic Rust and ensure each test corresponds only to stated behavior.
Return exactly one markdown section headed `src/lib.rs` containing a `rust` code fence.
Do not add commentary or other sections.
"""

    def impl_prompt(self, meta: MarshaMeta) -> str:
        return f"""You are a senior Rust engineer implementing the following Marsha assignment.
Target stable Rust {self.target_version}. Convert Marsha record definitions to idiomatic Rust
structs with appropriate derives (at least Debug, Clone, PartialEq, Serialize, Deserialize when
needed). Keep items requiring the same impl block together. Use serde for JSON-compatible values.
The Cargo project is named `{meta.filename}`. Return exactly these sections:
1. `src/lib.rs`: public implementation functions and target-language record types only.
2. `Cargo.toml`: a valid package manifest with edition = "2021", rust-version = "{self.target_version}",
   and dependencies for every used crate. Include clap with derive, serde with derive, serde_json,
   and tiny_http; add only additional dependencies actually needed.
3. `src/main.rs`: a complete runnable CLI and blocking tiny_http server implementing all behavior
   below. Do not rely on source translation or reflection. Emit static function dispatch and typed
   serde deserialization based on the declared signatures. Use Clap's native invalid `--func`
   selection diagnostic on stderr with its normal failure status.
CLI: choose `-c/--func` or default to the last generated function in source order; support -j/--force-json,
-t/--force-text (JSON wins if both), -i/--stdin, -f/--infile, -o/--outfile, and -s/--serve PORT
(serving ignores other options). Detect a serve option and start the server before Clap validates any
other arguments, so even an invalid --func or unrelated malformed option cannot prevent serving.
Input precedence: stdin, file, then positional. Forced JSON parses the whole stdin/file payload or
each positional token; forced text passes one raw stdin/file string or positional strings. JSON takes
precedence if both force flags are set. Automatic input parsing tries the whole stdin/file payload as
one JSON value and falls back to one raw string; positional tokens are parsed individually as JSON
where possible and otherwise passed as strings. Deserialize JSON into declared parameter types; raw
text is only suitable for String parameters. Reject extra inputs; omitted trailing parameters are
permitted only when their signature is Option<T>. For each omitted optional parameter, pass `None`
in static dispatch. Count errors use `expected N arguments, got M` when the count must be exact, or
`expected between N and M arguments, got K` when optional parameters allow a range.
Catch panics from generated function execution and convert them to a clear execution error; suppress
the default panic hook so no panic details or traceback reach stderr. Input, count, deserialization,
and execution errors print `error: <message>\\n` to stderr only, status 1, no traceback.
Output mode: `--force-json` selects JSON; `--force-text` selects text unless JSON is also present.
Without either flag, stdin/file input selects JSON output when the entire payload parses as JSON and
text output otherwise. positional input selects JSON output when at least one argument parses as JSON; otherwise text output. With no positional arguments, use text output. JSON output is compact JSON;
text output prints String results verbatim and other results as compact JSON. Write the selected output
bytes without adding a newline; route to the outfile or stdout.
HTTP exposes `/<function-name>` for every function. GET invokes only zero-argument functions;
nonzero functions return 400, and unknown functions return 404. Treat GET as a JSON request;
for other methods, determine JSON mode from the case-insensitive `application/json` media type,
ignoring parameters. Unknown-function, input, and execution errors use the request's error format:
JSON requests return exactly `{{"error":"..."}}` and raw requests return plain text. POST accepts
JSON arrays as positional arguments and other JSON values as one argument; other media types pass
the full UTF-8 body as one raw string. JSON success returns JSON; raw success uses text output rules.
Invalid JSON UTF-8 is `Invalid JSON provided`. Invalid raw UTF-8 returns
`Invalid UTF-8 request body (base64: <standard padded base64>)`.
Use tiny_http's blocking API. Return one markdown document containing the required sections/fences only.
"""

    def diagnose_prompt(self) -> str:
        return """You are debugging a Rust Cargo project against its Marsha assignment and oracle.
Determine whether the implementation or oracle is at fault. The assignment is authoritative;
do not demand unstated behavior. Respond with only {"fault":"implementation","reason":"..."}
or {"fault":"test","reason":"..."} as JSON."""

    def fix_impl_prompt(self, meta: MarshaMeta) -> str:
        return f"""Fix only the Rust implementation so it satisfies the Marsha assignment and oracle.
Keep the Cargo project layout and CLI/server contract in the original implementation prompt.
Target stable Rust {self.target_version}; preserve the oracle. Return the complete required
`src/lib.rs`, `Cargo.toml`, and `src/main.rs` markdown sections and nothing else."""

    def correct_test_prompt(self, meta: MarshaMeta) -> str:
        return f"""Correct only oracle tests that contradict the Marsha assignment. Keep tests inline
in `src/lib.rs` under `#[cfg(test)] mod tests`, using Rust idioms. {void_note(meta)}
Return only the complete `src/lib.rs` section and its Rust fence."""

    def lint_fix_prompt(self, filename: str) -> str:
        return f"""Fix the Rust lint findings in `{filename}`. Preserve behavior and project layout.
Return only the complete `{filename}` section and its Rust code fence."""

    @staticmethod
    def _rust_code_without_comments_or_strings(source: str) -> str:
        """Mask Rust comments and literals before checking crate references."""
        masked = list(source)

        def mask(start: int, end: int) -> None:
            for position in range(start, end):
                if masked[position] != "\n":
                    masked[position] = " "

        index = 0
        while index < len(source):
            if source.startswith("//", index):
                end = source.find("\n", index)
                end = len(source) if end == -1 else end
                mask(index, end)
                index = end
                continue

            if source.startswith("/*", index):
                depth = 1
                end = index + 2
                while end < len(source) and depth:
                    if source.startswith("/*", end):
                        depth += 1
                        end += 2
                    elif source.startswith("*/", end):
                        depth -= 1
                        end += 2
                    else:
                        end += 1
                mask(index, end)
                index = end
                continue

            literal_start = index
            raw_prefix_end = index
            if source.startswith("br", index) or source.startswith("cr", index):
                raw_prefix_end += 2
            elif source[index] == "r":
                raw_prefix_end += 1
            else:
                raw_prefix_end = -1

            if raw_prefix_end >= 0:
                quote_index = raw_prefix_end
                while quote_index < len(source) and source[quote_index] == "#":
                    quote_index += 1
                if quote_index < len(source) and source[quote_index] == '"':
                    terminator = '"' + "#" * (quote_index - raw_prefix_end)
                    closing = source.find(terminator, quote_index + 1)
                    end = len(source) if closing == - \
                        1 else closing + len(terminator)
                    mask(literal_start, end)
                    index = end
                    continue

            quote_index = index + 1 if (
                source.startswith(('b"', 'c"'), index)
            ) else index
            if source[quote_index] == '"':
                end = quote_index + 1
                escaped = False
                while end < len(source):
                    char = source[end]
                    if escaped:
                        escaped = False
                    elif char == "\\":
                        escaped = True
                    elif char == '"':
                        end += 1
                        break
                    end += 1
                mask(literal_start, end)
                index = end
                continue

            char_quote = index + 1 if source.startswith("b'", index) else index
            if source[char_quote] == "'":
                char_literal = re.match(
                    r"'(?:\\\\.|[^'\\\\\\n])'", source[char_quote:]
                )
                if char_literal is not None:
                    end = char_quote + len(char_literal.group())
                    mask(index, end)
                    index = end
                    continue

            index += 1

        return "".join(masked)

    @classmethod
    def _crate_is_used(cls, crate: str, sources: str) -> bool:
        crate_name = re.escape(crate.replace("-", "_"))
        code = cls._rust_code_without_comments_or_strings(sources)
        return re.search(
            rf"\b(?:use|extern\s+crate)\s+{crate_name}\b"
            rf"|\b{crate_name}\s*::",
            code,
        ) is not None

    def _valid_manifest(self, text: str, name: str, sources: str) -> bool:
        data = _parse_manifest(text)
        if data is None:
            return False
        package = data.get("package")
        if not isinstance(package, dict):
            return False
        package_name = package.get("name")
        if not isinstance(package_name, str) or package_name.replace(
            "-", "_"
        ) != name.replace("-", "_"):
            return False
        if package.get("edition") != "2021":
            return False
        if package.get("rust-version") != self.target_version:
            return False
        dependencies = data.get("dependencies")
        if not isinstance(dependencies, dict):
            return False
        if not _REQUIRED_DEPENDENCIES.issubset(dependencies):
            return False
        for dependency in ("clap", "serde"):
            declaration = dependencies.get(dependency)
            if not isinstance(declaration, dict):
                return False
            features = declaration.get("features")
            if not isinstance(features, list) or "derive" not in features:
                return False
        return all(
            dependency in _REQUIRED_DEPENDENCIES
            or self._crate_is_used(dependency, sources)
            for dependency in dependencies
        )

    def compose(self, impl: str, oracle: str) -> dict[str, str]:
        implementation = _sections(impl)
        oracle_sections = _sections(oracle)
        files: dict[str, str] = {
            name: content for name, content in implementation}
        test_content = next(
            (content for name, content in oracle_sections if name == "src/lib.rs"), None
        )
        if test_content is None:
            return files
        source = files.get("src/lib.rs")
        if source is None:
            return files
        files["src/lib.rs"] = source.rstrip() + "\n\n" + test_content.lstrip()
        return files

    def project_dir(self, code_file: str) -> str:
        project_dir = os.path.dirname(os.path.abspath(code_file))
        if os.path.basename(project_dir) == "src":
            return os.path.dirname(project_dir)
        return project_dir

    def correction_context(self, source: str, oracle: str) -> tuple[str, str]:
        implementation, tests = _rust_test_parts(source)
        return implementation, tests or ""

    def replace_oracle_source(self, source: str, markdown: str) -> str:
        implementation, _tests = _rust_test_parts(source)
        tests = _markdown_code(markdown)
        return f"{implementation}\n\n{tests}\n"

    def write_corrected_oracle(
        self, markdown: str, source: str, test_file: str, project_dir: str
    ) -> None:
        from marsha.utils import write_file

        write_file(test_file, self.replace_oracle_source(source, markdown))

    def write_corrected_implementation(
        self, markdown: str, source: str, project_dir: str
    ) -> None:
        from marsha.parse import write_files_from_markdown
        from marsha.utils import write_file

        write_files_from_markdown(markdown, subdir=project_dir)
        lib_path = os.path.join(project_dir, "src", "lib.rs")
        raw_source = read_file(lib_path)
        implementation_source = raw_source if isinstance(
            raw_source, str) else ""
        implementation, _generated_tests = _rust_test_parts(
            implementation_source)
        _original_implementation, tests = _rust_test_parts(source)
        if tests is not None:
            write_file(lib_path, f"{implementation}\n\n{tests}\n")

    def validate_markdown(self, doc: str, kind: str, name: str) -> bool:
        sections = _sections(doc)
        if kind == "unit":
            return len(sections) == 1 and sections[0][0] == name
        if kind == "oracle":
            return len(sections) == 1 and sections[0][0] == "src/lib.rs"
        if kind != "impl":
            return False
        expected = {"src/lib.rs", "src/main.rs", "Cargo.toml"}
        by_name = dict(sections)
        return (
            len(sections) == len(expected)
            and set(by_name) == expected
            and self._valid_manifest(
                by_name["Cargo.toml"],
                name,
                by_name["src/lib.rs"] + "\n" + by_name["src/main.rs"],
            )
        )

    def format_files(self, paths: list[str]) -> None:
        rustfmt = shutil.which("rustfmt")
        if rustfmt is None:
            raise RuntimeError(
                "Rust toolchain unavailable: rustfmt is not installed")
        for path in paths:
            if path.endswith(".rs"):
                subprocess.run(
                    [rustfmt, path], check=True, capture_output=True, text=True
                )

    def lint_files(self, paths: list[str]) -> dict[str, list[str]]:
        findings: dict[str, list[str]] = {path: [] for path in paths}
        if not paths:
            return findings
        cargo = shutil.which("cargo")
        if cargo is None:
            for path in paths:
                findings[path].append("cargo clippy is unavailable")
            return findings
        project_dir = os.path.dirname(os.path.abspath(paths[0]))
        if os.path.basename(project_dir) == "src":
            project_dir = os.path.dirname(project_dir)
        result = subprocess.run(
            [
                cargo,
                "clippy",
                "--message-format=short",
                "--all-targets",
                "--",
                "-D",
                "warnings",
            ],
            cwd=project_dir,
            check=False,
            capture_output=True,
            text=True,
        )
        if result.returncode:
            output_lines = (result.stdout + result.stderr).splitlines()
            rust_paths = {
                os.path.normcase(os.path.abspath(path)): path
                for path in paths
                if path.endswith(".rs")
            }
            fallback = next(iter(rust_paths.values()), paths[0])
            unmatched: list[str] = []
            for line in output_lines:
                location = re.search(
                    r"(?P<file>.+?\.rs):\d+:\d+:", line
                )
                if location is None:
                    unmatched.append(line)
                    continue
                source_path = location.group("file")
                if not os.path.isabs(source_path):
                    source_path = os.path.join(project_dir, source_path)
                target = rust_paths.get(
                    os.path.normcase(os.path.abspath(source_path)))
                if target is None:
                    unmatched.append(line)
                else:
                    findings[target].append(line)
            findings[fallback].extend(unmatched or (
                [] if output_lines else ["cargo clippy failed"]))
        return findings

    async def run_tests(
        self, code_file: str, test_file: str, manifest: str | None, debug: bool = False
    ) -> tuple[bool | None, str]:
        rustc = shutil.which("rustc")
        cargo = shutil.which("cargo")
        if rustc is None or cargo is None:
            return None, "Rust toolchain unavailable: rustc and cargo are required"
        project_dir = os.path.dirname(os.path.abspath(code_file))
        if os.path.basename(project_dir) == "src":
            project_dir = os.path.dirname(project_dir)
        try:
            process = await asyncio.create_subprocess_exec(
                cargo,
                "test",
                "--manifest-path",
                os.path.join(project_dir, "Cargo.toml"),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, stderr = await run_subprocess(process, timeout=180)
        except (TimeoutError, OSError, subprocess.SubprocessError) as error:
            return None, f"could not run cargo test: {error}"
        results = (stdout + stderr).strip()
        if process.returncode is None:
            return None, results or "cargo test did not complete"
        if process.returncode != 0:
            dependency_errors = (
                "failed to get ",
                "failed to fetch ",
                "failed to download ",
                "failed to select a version ",
                "no matching package named ",
                "unable to update ",
            )
            if any(marker in results.lower() for marker in dependency_errors):
                return None, f"could not resolve Cargo dependencies:\n{results}"
            return False, results
        return True, results

    def make_executable(self, path: str) -> None:
        # The CLI is a first-class src/main.rs artifact; do not append source glue.
        return None

    def persona_guidance(self) -> str:
        return (
            f"Target stable Rust {self.target_version}. Use idiomatic ownership and types, "
            "serde for JSON values, and keep Cargo dependencies in Cargo.toml. Rust oracle "
            "tests are inline in src/lib.rs; src/main.rs is the runnable CLI and HTTP server."
        )

    def toolchain(self) -> str:
        if self._rustc is None:
            rustc = shutil.which("rustc")
            if rustc is None:
                raise RuntimeError("Rust toolchain not found")
            self._rustc = rustc
        return self._rustc

    def toolchain_ok(self) -> bool:
        try:
            _rustc_version()
        except RuntimeError:
            return False
        return all(
            shutil.which(tool) is not None
            for tool in ("cargo", "rustfmt", "cargo-clippy")
        )
