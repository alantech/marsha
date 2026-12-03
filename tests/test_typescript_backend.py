"""Regression coverage for the TypeScript language backend."""

from __future__ import annotations

import http.client
import json
import os
import shutil
import socket
import subprocess
import time
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest

from marsha.backends.typescript import TypeScriptBackend
from marsha.meta import MarshaMeta
from marsha.tools import CATEGORY_INSTALLED_ENV, CATEGORY_REGISTRY, ToolContext


def make_meta(filename: str = "example") -> MarshaMeta:
    meta = MarshaMeta(f"{filename}.mrsh")
    meta.filename = filename
    meta.functions = []
    meta.void_funcs = []
    meta.types = None
    return meta


def backend_at(version: tuple[int, int, int] = (5, 6, 3)) -> TypeScriptBackend:
    with patch.object(TypeScriptBackend, "_compiler", return_value=("tsc", version)):
        return TypeScriptBackend()


def test_backend_names_artifact_contract_and_alias() -> None:
    backend = backend_at()
    assert backend.id == "typescript"
    assert backend.aliases == ("ts",)
    assert backend.code_fence_lang == "ts"
    assert backend.target_version == "5.6.3"
    assert backend.source_name("example") == "example.ts"
    assert backend.test_name("example") == "example.test.ts"
    assert backend.manifest_name() == "package.json"
    assert backend.artifact_contract("example") == [
        ("source", "example.ts"),
        ("test", "example.test.ts"),
        ("manifest", "package.json"),
        ("project", "tsconfig.json"),
        ("cli", "cli.ts"),
    ]


def test_target_version_defaults_to_installed_compiler() -> None:
    backend = backend_at((5, 6, 7))
    assert backend.target_version == "5.6.7"


def test_target_version_accepts_installed_or_older_patch_only() -> None:
    with patch.object(TypeScriptBackend, "_compiler", return_value=("tsc", (5, 6, 7))):
        assert TypeScriptBackend("5.6.7").target_version == "5.6.7"
        assert TypeScriptBackend("5.6.1").target_version == "5.6.1"


@pytest.mark.parametrize(
    "requested",
    ["5", "5.6", "5.6.3-rc.1", "v5.6.3", "05.6.3",
        "5.06.3", "5.6.3.1", "٥.6.3", "5.6.3٢", ""],
)
def test_target_version_rejects_malformed_or_prerelease(requested: str) -> None:
    with patch.object(TypeScriptBackend, "_compiler", return_value=("tsc", (5, 6, 7))):
        with pytest.raises(Exception, match="Invalid target version"):
            TypeScriptBackend(requested)


@pytest.mark.parametrize("requested", ["4.9.9", "5.7.0"])
def test_target_version_rejects_major_or_minor_mismatch(requested: str) -> None:
    with patch.object(TypeScriptBackend, "_compiler", return_value=("tsc", (5, 6, 7))):
        with pytest.raises(Exception, match="Invalid target version"):
            TypeScriptBackend(requested)


def test_target_version_newer_patch_is_unavailable() -> None:
    with patch.object(TypeScriptBackend, "_compiler", return_value=("tsc", (5, 6, 7))):
        with pytest.raises(Exception, match="toolchain unavailable"):
            TypeScriptBackend("5.6.8")


def test_version_requires_available_typescript_compiler() -> None:
    with patch.object(
        TypeScriptBackend, "_compiler", side_effect=Exception("not found")
    ):
        backend = TypeScriptBackend()
        assert backend.target_version == ""
        assert not backend.toolchain_ok()


def test_compose_builds_all_generated_project_files() -> None:
    backend = backend_at()
    impl = "# example.ts\n\n```ts\nexport function greet(name: string): string { return name; }\n```\n"
    oracle = '# example.test.ts\n\n```ts\nimport { test } from "node:test";\ntest("ok", () => {});\n```\n'
    files = backend.compose(impl, oracle)
    assert set(files) == {
        "example.ts",
        "example.test.ts",
        "package.json",
        "tsconfig.json",
        "cli.ts",
    }
    package = json.loads(files["package.json"])
    assert package["dependencies"]["commander"]
    assert {"typescript", "@types/node", "oxfmt", "oxlint"} <= set(
        package["devDependencies"]
    )
    assert package["scripts"]["test"] == (
        "npm run build && node --test dist/example.test.js"
    )
    tsconfig = json.loads(files["tsconfig.json"])
    assert tsconfig["compilerOptions"]["strict"] is True
    assert "example.ts" in files
    assert "from './example'" in files["cli.ts"]
    assert "new Command()" in files["cli.ts"]
    assert "createServer" in files["cli.ts"]


def test_compose_preserves_empty_artifact_behavior() -> None:
    backend = backend_at()
    impl = "# example.ts\n\n```ts\nexport const value = 1;\n```\n"
    oracle = "# example.test.ts\n\n```ts\n```\n"
    files = backend.compose(impl, oracle)
    assert "example.test.ts" not in files
    assert "example.ts" in files


def test_markdown_validators() -> None:
    backend = backend_at()
    impl = "# example.ts\n\n```ts\nexport const value = 1;\n```\n"
    oracle = '# example.test.ts\n\n```ts\nimport { test } from "node:test";\n```\n'
    assert backend.validate_markdown(impl, "impl", "example")
    assert not backend.validate_markdown(impl, "impl", "wrong")
    assert backend.validate_markdown(oracle, "oracle", "example")
    assert not backend.validate_markdown(oracle, "oracle", "wrong")
    assert backend.validate_markdown(
        "# /tmp/unit.ts\n\n```ts\nconst x = 1;\n```\n", "unit", "/tmp/unit.ts"
    )
    assert not backend.validate_markdown(impl, "unknown", "example")


def test_prompts_describe_typescript_record_and_signature_rules() -> None:
    backend = backend_at()
    prompt = backend.impl_prompt(make_meta())
    assert "interface`s" in prompt
    assert "class`es" in prompt
    assert "__marshaSignatures" in prompt
    assert "TypeScript 5.6.3" in prompt
    assert "exported functions" in backend.fix_impl_prompt(make_meta())
    assert "Node" in backend.oracle_prompt(make_meta())


def test_fake_terminal_includes_six_language_specific_commands() -> None:
    backend = backend_at()
    commands = backend.tool_commands(ToolContext("impl-opt", workdir="/tmp"))
    assert {
        "search-dependencies",
        "dependency-docs",
        "list-dependencies",
        "show-dependency",
        "list-symbols",
        "show-symbol",
    } <= set(commands)
    assert commands["search-dependencies"].category == CATEGORY_REGISTRY
    assert commands["list-dependencies"].category == CATEGORY_INSTALLED_ENV
    assert set(backend.tool_commands(ToolContext("gen"))) >= {
        "search-dependencies",
        "dependency-docs",
    }


def test_toolchain_contract_reports_missing_tools() -> None:
    backend = backend_at()
    with patch.object(backend, "_compiler", side_effect=Exception("no tsc")):
        assert not backend.toolchain_ok()
    with (
        patch.object(backend, "_compiler", return_value=("tsc", (5, 6, 3))),
        patch("marsha.backends.typescript.shutil.which", return_value=None),
    ):
        assert not backend.toolchain_ok()


def test_run_tests_reports_unavailable_when_npm_is_missing(tmp_path: Any) -> None:
    backend = backend_at()
    code = tmp_path / "example.ts"
    test = tmp_path / "example.test.ts"
    code.write_text("export const x = 1;")
    test.write_text("")
    with patch("marsha.backends.typescript.shutil.which", return_value=None):
        result, output = __import__("asyncio").run(
            backend.run_tests(str(code), str(test), None)
        )
    assert result is None
    assert "unavailable" in output


def test_run_tests_reports_unsupported_node_test_runner_as_unavailable(
    tmp_path: Any,
) -> None:
    backend = backend_at()
    code = tmp_path / "example.ts"
    code.write_text("export const value = 1;", encoding="utf-8")
    with (
        patch(
            "marsha.backends.typescript.shutil.which",
            side_effect=lambda name: f"/usr/bin/{name}",
        ),
        patch.object(backend, "toolchain_ok", return_value=True),
        patch(
            "marsha.backends.typescript._run_process",
            new_callable=AsyncMock,
        ) as run_process,
    ):
        run_process.return_value = (1, "", "bad option: --test")
        result, output = __import__("asyncio").run(
            backend.run_tests(str(code), str(code), None)
        )
    assert result is None
    assert "could not run" in output.lower()
    run_process.assert_awaited_once()
    assert run_process.await_args_list[0].args[0][1:2] == ["--test"]


def test_run_tests_reports_executed_failing_suite_as_failure(tmp_path: Any) -> None:
    backend = backend_at()
    code = tmp_path / "example.ts"
    code.write_text("export const value = 1;", encoding="utf-8")
    with (
        patch(
            "marsha.backends.typescript.shutil.which",
            side_effect=lambda name: f"/usr/bin/{name}",
        ),
        patch.object(backend, "toolchain_ok", return_value=True),
        patch(
            "marsha.backends.typescript._run_process",
            new_callable=AsyncMock,
        ) as run_process,
    ):
        run_process.side_effect = [
            (0, "probe passed", ""),
            (0, "dependencies installed", ""),
            (1, "suite failed", "assertion error"),
        ]
        result, output = __import__("asyncio").run(
            backend.run_tests(str(code), str(code), None)
        )
    assert result is False
    assert "suite failed" in output
    assert "assertion error" in output
    assert run_process.await_args_list[1].args[1] == str(tmp_path)


@pytest.mark.skipif(
    shutil.which("node") is None
    or shutil.which("npm") is None
    or shutil.which("tsc") is None,
    reason="Node, npm, and TypeScript are not installed",
)
def test_generated_project_cli_and_http_when_toolchain_exists(
    tmp_path: Any,
) -> None:
    backend = backend_at()
    impl = """# example.ts

```ts
export function greet(name: string): string { return `hello ${name}`; }
export function combine(left: string, right = '!'): string { return left + right; }
export function join(left: string, right: string): string { return left + right; }
export function unionValue(value: string | number): string | number { return value; }
export function arrayEcho(values: string[]): string { return values.join(','); }
export class Counter {
  private constructor(readonly value: number) {}
  static fromJSON(value: { value: number }): Counter { return new Counter(value.value); }
  label(): string { return `counter:${this.value}`; }
}
export function unionClassValue(value: Counter | string): string {
  return typeof value === 'string' ? value : value.label();
}
export class CounterGroup {
  private constructor(readonly counters: Counter[]) {}
  static fromJSON(value: { counters: Counter[] }): CounterGroup {
    return new CounterGroup(value.counters);
  }
  label(): string { return this.counters.map((counter) => counter.label()).join('|'); }
}
export function counterLabel(counter: Counter): string { return counter.label(); }
export function countersLabel(counters: Counter[]): string {
  return counters.map((counter) => counter.label()).join('|');
}
export function groupLabel(group: CounterGroup): string { return group.label(); }
export function explode(message: string): never { throw new Error(message); }
export function answer(): number { return 42; }
export const __marshaFunctionOrder = ['greet', 'combine', 'join', 'unionValue', 'unionClassValue', 'arrayEcho', 'counterLabel', 'countersLabel', 'groupLabel', 'explode', 'answer'];
export const __marshaSignatures = {
  greet: { parameters: [{ name: 'name', type: 'string', optional: false }] },
  combine: { parameters: [
    { name: 'left', type: 'string', optional: false },
    { name: 'right', type: 'string', optional: true },
  ] },
  join: { parameters: [
    { name: 'left', type: 'string', optional: false },
    { name: 'right', type: 'string', optional: false },
  ] },
  unionValue: { parameters: [
    { name: 'value', type: 'string | number', optional: false },
  ] },
  unionClassValue: { parameters: [{
    name: 'value', type: 'Counter | string', optional: false, class: true,
    fields: { value: { name: 'value', type: 'number', optional: false } },
  }] },
  arrayEcho: { parameters: [
    { name: 'values', type: 'string[]', optional: false },
  ] },
  counterLabel: { parameters: [{
    name: 'counter', type: 'Counter', optional: false, class: true,
    fields: { value: { name: 'value', type: 'number', optional: false } },
  }] },
  countersLabel: { parameters: [{
    name: 'counters', type: 'Counter[]', optional: false,
    element: {
      name: 'counter', type: 'Counter', optional: false, class: true,
      fields: { value: { name: 'value', type: 'number', optional: false } },
    },
  }] },
  groupLabel: { parameters: [{
    name: 'group', type: 'CounterGroup', optional: false, class: true,
    fields: {
      counters: {
        name: 'counters', type: 'Counter[]', optional: false,
        element: {
          name: 'counter', type: 'Counter', optional: false, class: true,
          fields: { value: { name: 'value', type: 'number', optional: false } },
        },
      },
    },
  }] },
  explode: { parameters: [{ name: 'message', type: 'string', optional: false }] },
  answer: { parameters: [] },
};
```
"""
    oracle = """# example.test.ts

```ts
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { greet } from './example';
test('greet', () => assert.equal(greet('world'), 'hello world'));
```
"""
    files = backend.compose(impl, oracle)
    for path, content in files.items():
        target = tmp_path / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    install = subprocess.run(
        ["npm", "install", "--offline", "--no-audit", "--no-fund"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=300,
    )
    install_output = install.stdout + install.stderr
    if install.returncode and (
        "ENOTCACHED" in install_output or "cache miss" in install_output.lower()
    ):
        pytest.skip("npm dependencies are not available in the local cache")
    assert install.returncode == 0, install_output
    test_run = subprocess.run(
        ["npm", "test"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert test_run.returncode == 0, test_run.stdout + test_run.stderr

    format_run = subprocess.run(
        ["npm", "run", "format"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert format_run.returncode == 0, format_run.stdout + format_run.stderr

    lint_run = subprocess.run(
        ["npm", "run", "lint"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert lint_run.returncode == 0, lint_run.stdout + lint_run.stderr

    node = shutil.which("node")
    assert node is not None

    def run_cli(*arguments: str, input_text: str | None = None) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [node, "dist/cli.js", *arguments],
            cwd=tmp_path,
            input=input_text,
            capture_output=True,
            text=True,
            timeout=30,
        )

    default_call = run_cli()
    assert default_call.returncode == 0
    assert default_call.stdout == "42"
    optional_call = run_cli("--func", "combine", "left")
    assert optional_call.returncode == 0
    assert optional_call.stdout == "left!"
    union_string_call = run_cli("--func", "unionValue", '"value"')
    assert union_string_call.returncode == 0
    assert union_string_call.stdout == '"value"'
    union_number_call = run_cli("--func", "unionValue", "42")
    assert union_number_call.returncode == 0
    assert union_number_call.stdout == "42"
    union_class_string_call = run_cli(
        "--func", "unionClassValue", '"plain text"'
    )
    assert union_class_string_call.returncode == 0
    assert union_class_string_call.stdout == '"plain text"'
    union_class_object_call = run_cli(
        "--stdin", "--func", "unionClassValue", input_text='{"value":21}'
    )
    assert union_class_object_call.returncode == 0
    assert union_class_object_call.stdout == '"counter:21"'
    json_call = run_cli("-j", "-t", "--func", "greet", '"Ada"')
    assert json_call.returncode == 0
    assert json_call.stdout == '"hello Ada"'
    stdin_call = run_cli("--stdin", "--func", "greet", input_text='"Lin"')
    assert stdin_call.returncode == 0
    assert stdin_call.stdout == '"hello Lin"'
    stdin_array_call = run_cli(
        "--stdin", "--func", "arrayEcho", input_text='["one","two"]'
    )
    assert stdin_array_call.returncode == 0
    assert stdin_array_call.stdout == '"one,two"'
    direct_class_call = run_cli(
        "--stdin", "--func", "counterLabel", input_text='{"value":5}'
    )
    assert direct_class_call.returncode == 0
    assert direct_class_call.stdout == '"counter:5"'
    class_array_call = run_cli(
        "--stdin", "--func", "countersLabel",
        input_text='[{"value":5},{"value":8}]',
    )
    assert class_array_call.returncode == 0
    assert class_array_call.stdout == '"counter:5|counter:8"'
    nested_class_call = run_cli(
        "--stdin", "--func", "groupLabel",
        input_text='{"counters":[{"value":13}]}',
    )
    assert nested_class_call.returncode == 0
    assert nested_class_call.stdout == '"counter:13"'
    explode_call = run_cli("--func", "explode", '"boom"')
    assert explode_call.returncode == 1
    assert explode_call.stdout == ""
    assert explode_call.stderr == "error: boom\n"
    bad_input = run_cli("--func", "greet", "42")
    assert bad_input.returncode == 1
    assert bad_input.stdout == ""
    assert bad_input.stderr.startswith(
        "error: argument 1 must be string") and bad_input.stderr.endswith(chr(10))
    extra_input = run_cli("--func", "greet", "one", "two")
    assert extra_input.returncode == 1
    assert extra_input.returncode == 1
    assert "expected 1 arguments, got 2" in extra_input.stderr
    unknown_function = run_cli("--func", "missing")
    assert unknown_function.returncode != 0
    assert "Invalid choice" in unknown_function.stderr
    assert unknown_function.stdout == ""

    input_file = tmp_path / "input.json"
    input_file.write_text('"File"', encoding="utf-8")
    output_file = tmp_path / "output.json"
    file_call = run_cli(
        "--infile", str(input_file), "--outfile", str(output_file), "--func", "greet"
    )
    assert file_call.returncode == 0
    assert file_call.stdout == ""
    assert output_file.read_text(encoding="utf-8") == '"hello File"'
    input_file.write_text('["first","second"]', encoding="utf-8")
    file_array_call = run_cli(
        "--infile", str(input_file), "--func", "arrayEcho")
    assert file_array_call.returncode == 0
    assert file_array_call.stdout == '"first,second"'
    terminated_serve_option = run_cli("--func", "greet", "--", "--serve")
    assert terminated_serve_option.returncode == 0
    assert terminated_serve_option.stdout == "hello --serve"

    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    server = subprocess.Popen(
        [node, "dist/cli.js", "--serve", str(port)],
        cwd=tmp_path,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    def request(
        method: str,
        path: str,
        body: str | bytes | None = None,
        content_type: str = "application/json",
    ) -> tuple[int, str]:
        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
        connection.request(
            method,
            path,
            body=body,
            headers={"Content-Type": content_type},
        )
        response = connection.getresponse()
        result = (response.status, response.read().decode("utf-8"))
        connection.close()
        return result

    try:
        for _ in range(100):
            if server.poll() is not None:
                stdout, stderr = server.communicate()
                raise AssertionError(
                    f"generated HTTP server exited: {stdout!r} {stderr!r}"
                )
            try:
                get_answer = request("GET", "/answer")
                break
            except OSError:
                time.sleep(0.05)
        else:
            raise AssertionError("generated HTTP server did not start")

        assert get_answer == (200, "42")
        assert request("GET", "/greet") == (
            400,
            '{"error":"/greet is not a GET path"}',
        )
        assert request("GET", "/unknown")[0] == 404
        assert request("POST", "/join", '["a","b"]',
                       "Application/JSON; charset=utf-8") == (200, '"ab"')
        assert request("POST", "/greet", "Raw",
                       "text/plain") == (200, "hello Raw")
        assert request("POST", "/join", '"only-one"') == (
            400,
            '{"error":"expected 2 arguments, got 1"}',
        )
        assert request("POST", "/greet", "{", "application/json") == (
            400,
            '{"error":"Invalid JSON provided"}',
        )
        assert request("POST", "/explode", '["http boom"]', "application/json") == (
            400,
            '{"error":"http boom"}',
        )
        assert request("POST", "/explode", "raw boom", "text/plain") == (
            400,
            "raw boom",
        )
        assert request("POST", "/greet", b"\xff", "text/plain") == (
            400,
            "Invalid UTF-8 request body (base64: /w==)",
        )
        assert request("POST", "/greet", b"\xff", "application/json") == (
            400,
            '{"error":"Invalid JSON provided"}',
        )
    finally:
        server.terminate()
        server.wait(timeout=10)


def test_generated_runtime_covers_cli_and_http_contract() -> None:
    backend = backend_at()
    cli = backend.compose(
        '# example.ts\n\n```ts\nexport const example = 1;\n```\n',
        '# example.test.ts\n\n```ts\nimport { test } from "node:test";\ntest("placeholder", () => {});\n```\n',
    )['cli.ts']
    for option in (
        '-c, --func <function>', '-j, --force-json', '-t, --force-text',
        '-i, --stdin', '-f, --infile <file>', '-o, --outfile <file>',
        '-s, --serve <port>',
    ):
        assert option in cli
    assert "import process from 'node:process';" in cli
    assert '.choices(names)' in cli
    assert "arg.startsWith('--serve=')" in cli
    assert "arg.startsWith('-s') && arg.length > 2" in cli
    assert "'--serve', serveValue" in cli
    assert 'type Signature = { parameters: Parameter[] }' in cli
    assert 'type JsonValue' not in cli
    assert 'names[names.length - 1]' in cli
    assert 'expected ${maximum} arguments, got ${values.length}' in cli
    assert 'expected between ${minimum} and ${maximum} arguments, got ${values.length}' in cli
    assert 'Boolean(options.forceText) && !forceJson' in cli
    assert 'JSON.parse(argument)' in cli
    assert "split(';', 1)[0].trim().toLowerCase()" in cli
    assert "sendHttpError(response, 400, 'Invalid JSON provided', true)" in cli
    assert "Invalid UTF-8 request body (base64: ${body.toString('base64')})" in cli
    assert "compactJson({ error: message })" in cli
    assert 'server.listen(port)' in cli
    assert 'stderr.write(`error: ${messageOf(error)}\\n`)' in cli


def test_generated_package_pins_target_compiler_version() -> None:
    backend = backend_at((5, 6, 7))
    files = backend.compose(
        '# example.ts\n\n```ts\nexport const example = 1;\n```\n',
        '# example.test.ts\n\n```ts\nimport { test } from "node:test";\ntest("placeholder", () => {});\n```\n',
    )
    assert json.loads(files['package.json'])[
        'devDependencies']['typescript'] == '5.6.7'


@pytest.mark.parametrize(
    ("hook", "tool"),
    [
        ("format_files", "oxfmt"),
        ("lint_files", "oxlint"),
    ],
)
def test_project_tool_installs_dependencies_before_running(
    tmp_path: Any, hook: str, tool: str
) -> None:
    backend = backend_at()
    source = tmp_path / "example.ts"
    source.write_text("export const value = 1;\n")
    (tmp_path / "package.json").write_text("{}\n")
    commands: list[list[str]] = []

    def run(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        commands.append(command)
        if command[1:2] == ["install"]:
            binary_dir = tmp_path / "node_modules" / ".bin"
            binary_dir.mkdir(parents=True, exist_ok=True)
            executable = tool + (".cmd" if os.name == "nt" else "")
            (binary_dir / executable).write_text("")
        return subprocess.CompletedProcess(command, 0, "", "")

    with (
        patch("marsha.backends.typescript.shutil.which", return_value="npm"),
        patch("marsha.backends.typescript.subprocess.run", side_effect=run),
    ):
        getattr(backend, hook)([str(source)])

    assert commands[0][1:3] == ["install", "--no-audit"]
    assert commands[1][2] == tool


def test_project_tool_install_failure_stops_linting(tmp_path: Any) -> None:
    backend = backend_at()
    source = tmp_path / "example.ts"
    source.write_text("export const value = 1;\n")
    (tmp_path / "package.json").write_text("{}\n")
    command = subprocess.CompletedProcess(
        ["npm", "install"], 1, "", "registry unavailable"
    )
    with (
        patch("marsha.backends.typescript.shutil.which", return_value="npm"),
        patch("marsha.backends.typescript.subprocess.run", return_value=command) as run,
    ):
        with pytest.raises(RuntimeError, match="registry unavailable"):
            backend.lint_files([str(source)])

    run.assert_called_once()


def test_compose_normalizes_implementation_artifact_heading() -> None:
    backend = backend_at()
    impl = "# example.ts \n\n```ts\nexport const value = 1;\n```\n"
    oracle = (
        "# example.test.ts\n\n"
        "```ts\nimport { test } from 'node:test';\ntest('ok', () => {});\n```\n"
    )

    assert backend.validate_markdown(impl, "impl", "example")
    files = backend.compose(impl, oracle)
    assert "example.ts" in files
    assert "example.ts " not in files
    assert {"cli.ts", "package.json", "tsconfig.json"} <= set(files)


@pytest.mark.skipif(
    shutil.which("node") is None
    or shutil.which("npm") is None
    or shutil.which("tsc") is None,
    reason="Node, npm, and TypeScript are not installed",
)
def test_generated_project_with_real_failing_suite_returns_failure(
    tmp_path: Any,
) -> None:
    target = backend_at()
    files = target.compose(
        "# example.ts\n\n```ts\nexport const value = 1;\n```\n",
        (
            "# example.test.ts\n\n```ts\n"
            "import { test } from 'node:test';\n"
            "import assert from 'node:assert/strict';\n"
            "import { value } from './example';\n"
            "test('deliberately failing oracle', () => assert.equal(value, 2));\n"
            "```\n"
        ),
    )
    for relative_path, content in files.items():
        path = tmp_path / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")

    install = subprocess.run(
        ["npm", "install", "--offline", "--no-audit", "--no-fund"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=300,
    )
    install_output = install.stdout + install.stderr
    if install.returncode and (
        "ENOTCACHED" in install_output or "cache miss" in install_output.lower()
    ):
        pytest.skip("npm dependencies are not available in the local cache")
    assert install.returncode == 0, install_output

    result, output = __import__("asyncio").run(
        target.run_tests(
            str(tmp_path / "example.ts"),
            str(tmp_path / "example.test.ts"),
            str(tmp_path / "package.json"),
        )
    )
    assert result is False
    assert "deliberately failing oracle" in output
