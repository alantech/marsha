"""End-to-end smoke tests for the generated native CLI and HTTP runtimes."""
# ruff: noqa: PLW1510

from __future__ import annotations

import json
import shutil
import socket
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from marsha.backends.rust import RustBackend
from marsha.backends.typescript import TypeScriptBackend


def _write_project(root: Path, files: dict[str, str]) -> None:
    for name, content in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")


def _request(port: int, path: str, method: str = "GET",
             body: bytes | None = None, content_type: str = "") -> tuple[int, bytes]:
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}", data=body, method=method,
        headers={"Content-Type": content_type} if content_type else {},
    )
    try:
        with urllib.request.urlopen(request, timeout=2) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as error:
        return error.code, error.read()


def _port() -> int:
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        return int(listener.getsockname()[1])


def _wait_for_server(process: subprocess.Popen[str], port: int) -> None:
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise AssertionError("generated HTTP server exited during startup")
        try:
            status, body = _request(port, "/zero")
            if status == 200 and body == b"7":
                return
        except (OSError, urllib.error.URLError):
            time.sleep(0.05)
    raise AssertionError("generated HTTP server did not start")


def _assert_server_starts(command: list[str], root: Path, port: int) -> None:
    process = subprocess.Popen(
        command, cwd=root, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
        text=True,
    )
    try:
        _wait_for_server(process, port)
    finally:
        process.terminate()
        process.wait(timeout=10)


def _rust_files(backend: RustBackend) -> dict[str, str]:
    implementation = """# src/lib.rs

```rust
use serde_json::{json, Value};
use crate::marsha_runtime::{Input, MarshaFunction, Parameter};

const NONE: [Parameter; 0] = [];
const ADD: [Parameter; 2] = [
    Parameter { name: "left", type_name: "i64", optional: false },
    Parameter { name: "right", type_name: "i64", optional: false },
];
const OPTIONAL: [Parameter; 1] = [
    Parameter { name: "value", type_name: "Option<i64>", optional: true },
];
const ECHO: [Parameter; 1] = [
    Parameter { name: "value", type_name: "String", optional: false },
];

struct Zero;
struct Add;
struct Maybe;
struct Echo;

impl MarshaFunction for Zero {
    fn name(&self) -> &'static str { "zero" }
    fn parameters(&self) -> &'static [Parameter] { &NONE }
    fn invoke(&self, _: &[Input]) -> Result<Value, String> { Ok(json!(7)) }
}
impl MarshaFunction for Add {
    fn name(&self) -> &'static str { "add" }
    fn parameters(&self) -> &'static [Parameter] { &ADD }
    fn invoke(&self, args: &[Input]) -> Result<Value, String> {
        let left: i64 = serde_json::from_value(args[0].value.clone())
            .map_err(|error| error.to_string())?;
        let right: i64 = serde_json::from_value(args[1].value.clone())
            .map_err(|error| error.to_string())?;
        Ok(json!(left + right))
    }
}

fn maybe(value: Option<i64>) -> i64 {
    value.unwrap_or(42)
}

impl MarshaFunction for Maybe {
    fn name(&self) -> &'static str { "maybe" }
    fn parameters(&self) -> &'static [Parameter] { &OPTIONAL }
    fn invoke(&self, args: &[Input]) -> Result<Value, String> {
        let value = if args.is_empty() {
            None
        } else {
            Some(serde_json::from_value(args[0].value.clone())
                .map_err(|error| error.to_string())?)
        };
        let result = marsha_runtime::invoke_generated(|| maybe(value))?;
        marsha_runtime::to_value(result)
    }
}

fn echo(value: String) -> Result<Value, String> {
    if value == "explode" { return Err("function failed".to_string()); }
    if value == "panic" { panic!("generated panic"); }
    if value == "object" { return Ok(json!({"value": 7})); }
    Ok(json!(value))
}

impl MarshaFunction for Echo {
    fn name(&self) -> &'static str { "echo" }
    fn parameters(&self) -> &'static [Parameter] { &ECHO }
    fn invoke(&self, args: &[Input]) -> Result<Value, String> {
        let value = args[0].value.as_str().ok_or("expected a string")?.to_owned();
        if value == "adapter-panic" { panic!("adapter panic"); }
        marsha_runtime::invoke_generated(|| echo(value))?
    }
}

pub fn marsha_functions() -> Vec<Box<dyn MarshaFunction>> {
    vec![Box::new(Zero), Box::new(Add), Box::new(Maybe), Box::new(Echo)]
}
```

# Cargo.toml

```toml
[package]
name = "marsha_1runtime_smoke"
version = "0.1.0"
edition = "2021"

[dependencies]
base64 = "0.22"
clap = { version = "4", features = ["derive"] }
serde = { version = "1", features = ["derive"] }
serde_json = "1"
tiny_http = "0.12"
```
"""
    oracle = """# src/lib.rs

```rust
#[cfg(test)]
mod tests {}
```
"""
    return backend.compose(implementation, oracle)


@pytest.mark.skipif(not shutil.which("cargo") or not shutil.which("rustc"),
                    reason="Rust toolchain unavailable")
def test_composed_rust_cli_and_http_runtime(tmp_path: Path) -> None:
    backend = RustBackend()
    files = _rust_files(backend)
    root = tmp_path / backend.project_root("1runtime_smoke")
    assert root == tmp_path / "generated" / "1runtime_smoke"
    _write_project(root, files)
    assert 'name = "marsha_1runtime_smoke"' in (root / "Cargo.toml").read_text()
    probe_path = root / "src" / "bin" / "panic_probe.rs"
    probe_path.parent.mkdir(parents=True)
    probe_path.write_text(
        'fn main() { marsha_1runtime_smoke::marsha_runtime::invoke_generated(|| ()); '
        'panic!("outside generated boundary"); }\n',
        encoding="utf-8",
    )
    cargo = shutil.which("cargo")
    assert cargo is not None
    backend.format_files([str(root / "src" / "lib.rs"), str(root / "src" / "main.rs")])
    lint = backend.lint_files([str(root / "src" / "lib.rs"), str(root / "src" / "main.rs")])
    assert not [finding for findings in lint.values() for finding in findings]
    built = subprocess.run(
        [cargo, "test", "--manifest-path", str(root / "Cargo.toml")],
        capture_output=True, text=True, timeout=300,
    )
    assert built.returncode == 0, built.stdout + built.stderr
    built = subprocess.run(
        [cargo, "build", "--manifest-path", str(root / "Cargo.toml")],
        capture_output=True, text=True, timeout=300,
    )
    assert built.returncode == 0, built.stdout + built.stderr
    binary = root / "target" / "debug" / "marsha_1runtime_smoke"
    probe = subprocess.run(
        [str(root / "target" / "debug" / "panic_probe")],
        capture_output=True, text=True, timeout=10,
    )
    assert probe.returncode != 0
    assert "outside generated boundary" in probe.stderr

    result = subprocess.run(
        [str(binary), "-c", "add", "2", "3"], capture_output=True,
        text=True, timeout=10,
    )
    assert result.returncode == 0 and json.loads(result.stdout) == 5
    result = subprocess.run(
        [str(binary), "-c", "maybe"], capture_output=True, text=True, timeout=10,
    )
    assert result.returncode == 0 and result.stdout == "42"
    result = subprocess.run(
        [str(binary), "-c", "maybe", "9"], capture_output=True, text=True, timeout=10,
    )
    assert result.returncode == 0 and result.stdout == "9"
    result = subprocess.run(
        [str(binary), "-c", "echo", "-t", "hello"], capture_output=True,
        text=True, timeout=10,
    )
    assert result.returncode == 0 and result.stdout == "hello"
    result = subprocess.run(
        [str(binary), "-c", "echo", "-t", "object"], capture_output=True,
        text=True, timeout=10,
    )
    assert result.returncode == 0 and result.stdout == '{"value":7}'
    result = subprocess.run(
        [str(binary), "hello"], capture_output=True, text=True, timeout=10,
    )
    assert result.returncode == 0 and result.stdout == "hello"
    result = subprocess.run(
        [str(binary), "-c", "echo", "-t", "--", "--serve"],
        capture_output=True, text=True, timeout=10,
    )
    assert result.returncode == 0 and result.stdout == "--serve"
    result = subprocess.run(
        [str(binary), "-c", "echo", "-t", "--", "--serve", "123"],
        capture_output=True, text=True, timeout=10,
    )
    assert result.returncode == 1 and result.stderr == "error: expected 1 arguments, got 2\n"
    result = subprocess.run(
        [str(binary), "-c", "--serve"], capture_output=True,
        text=True, timeout=10,
    )
    assert result.returncode != 0 and "invalid port" not in result.stderr
    result = subprocess.run(
        [str(binary), "-c", "echo", '"hello"'], capture_output=True,
        text=True, timeout=10,
    )
    assert result.returncode == 0 and result.stdout == '"hello"'
    result = subprocess.run(
        [str(binary), "-c", "echo", "-i", "hello"], input='"hello"',
        capture_output=True, text=True, timeout=10,
    )
    assert result.returncode == 0 and result.stdout == '"hello"'
    stream_file = tmp_path / "input.json"
    stream_file.write_text("[2,3]", encoding="utf-8")
    for input_args, input_text in ((["-i"], "[2,3]"), (["-f", str(stream_file)], None)):
        result = subprocess.run(
            [str(binary), "-c", "add", *input_args],
            input=input_text, capture_output=True, text=True, timeout=10,
        )
        assert result.returncode == 1
        assert result.stderr == "error: expected 2 arguments, got 1\n"
    stream_file.write_text('"file"', encoding="utf-8")
    result = subprocess.run(
        [str(binary), "-c", "echo", "-i", "-f", str(stream_file), "positional"],
        input='"stdin"', capture_output=True, text=True, timeout=10,
    )
    assert result.returncode == 0 and json.loads(result.stdout) == "stdin"
    result = subprocess.run(
        [str(binary), "-c", "echo", "-f", str(stream_file), "positional"],
        capture_output=True, text=True, timeout=10,
    )
    assert result.returncode == 0 and json.loads(result.stdout) == "file"
    result = subprocess.run(
        [str(binary), "-c", "echo", "-i"], input="raw stdin",
        capture_output=True, text=True, timeout=10,
    )
    assert result.returncode == 0 and result.stdout == "raw stdin"
    stream_file.write_text("raw file", encoding="utf-8")
    result = subprocess.run(
        [str(binary), "-c", "echo", "-t", "-f", str(stream_file)],
        capture_output=True, text=True, timeout=10,
    )
    assert result.returncode == 0 and result.stdout == "raw file"
    for input_args, payload in ((["-i"], '"stdin-json"'),
                                (["-f", str(stream_file)], '"file-json"')):
        is_stdin = input_args[0] == "-i"
        if not is_stdin:
            stream_file.write_text(payload, encoding="utf-8")
        result = subprocess.run(
            [str(binary), "-j", "-c", "echo", *input_args],
            input=payload if is_stdin else None,
            capture_output=True, text=True, timeout=10,
        )
        assert result.returncode == 0 and result.stdout == payload
    for input_args in (["-i"], ["-f", str(stream_file)]):
        is_stdin = input_args[0] == "-i"
        if not is_stdin:
            stream_file.write_text("not-json", encoding="utf-8")
        result = subprocess.run(
            [str(binary), "-j", "-c", "echo", *input_args],
            input="not-json" if is_stdin else None,
            capture_output=True, text=True, timeout=10,
        )
        assert result.returncode == 1 and result.stdout == ""
        assert result.stderr == "error: Invalid JSON provided\n"
    result = subprocess.run(
        [str(binary), "-c", "echo", "-j", "-t", '"hello"'],
        capture_output=True, text=True, timeout=10,
    )
    assert result.returncode == 0 and result.stdout == '"hello"'
    result = subprocess.run(
        [str(binary), "-c", "echo", "-j", "-t", "hello"],
        capture_output=True, text=True, timeout=10,
    )
    assert result.returncode == 1 and result.stdout == ""
    assert result.stderr.startswith("error: Invalid JSON provided")
    result = subprocess.run(
        [str(binary), "-c", "maybe", "-j", '"wrong"'],
        capture_output=True, text=True, timeout=10,
    )
    assert result.returncode == 1 and result.stdout == ""
    assert result.stderr.startswith("error: invalid type:")
    result = subprocess.run(
        [str(binary), "-c", "maybe", "-t", "wrong"],
        capture_output=True, text=True, timeout=10,
    )
    assert result.returncode == 1 and result.stdout == ""
    assert result.stderr.startswith("error: invalid type:")
    result = subprocess.run(
        [str(binary), "-c", "add", "2"], capture_output=True,
        text=True, timeout=10,
    )
    assert result.returncode == 1 and "expected 2 arguments, got 1" in result.stderr
    result = subprocess.run(
        [str(binary), "-c", "add", "2", "3", "4"], capture_output=True,
        text=True, timeout=10,
    )
    assert result.returncode == 1 and "expected 2 arguments, got 3" in result.stderr
    result = subprocess.run(
        [str(binary), "-c", "echo", "explode"], capture_output=True,
        text=True, timeout=10,
    )
    assert result.returncode == 1 and result.stderr == "error: function failed\n"
    result = subprocess.run(
        [str(binary), "-c", "echo", "panic"], capture_output=True,
        text=True, timeout=10,
    )
    assert result.returncode == 1 and result.stdout == ""
    assert result.stderr == "error: generated panic\n"
    result = subprocess.run(
        [str(binary), "-c", "echo", "adapter-panic"], capture_output=True,
        text=True, timeout=10,
    )
    assert result.returncode != 0 and result.stdout == ""
    assert "panicked at" in result.stderr and "adapter panic" in result.stderr
    result = subprocess.run(
        [str(binary), "-c", "not-a-function"], capture_output=True,
        text=True, timeout=10,
    )
    assert result.returncode == 1 and result.stdout == ""
    assert result.stderr.startswith("error: invalid value 'not-a-function'")

    port = _port()
    _assert_server_starts(
        [str(binary), "-c", "not-a-function", "--serve", str(port)],
        root,
        port,
    )

    output_path = tmp_path / "result.json"
    result = subprocess.run(
        [str(binary), "-c", "add", "-o", str(output_path), "4", "5"],
        capture_output=True, text=True, timeout=10,
    )
    assert result.returncode == 0 and result.stdout == ""
    assert output_path.read_text() == "9"
    result = subprocess.run(
        [str(binary), "-c", "add", "--outfile=--serve", "4", "5"],
        cwd=tmp_path, capture_output=True, text=True, timeout=10,
    )
    assert result.returncode == 0 and result.stdout == ""
    assert (tmp_path / "--serve").read_text() == "9"

    port = _port()
    _assert_server_starts(
        [str(binary), "-c", "echo", "--serve", str(port), "ignored", "-t"],
        root,
        port,
    )

    port = _port()
    server = subprocess.Popen(
        [str(binary), "-c", "echo", "ignored", "--serve", str(port), "-t"],
        stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
    )
    try:
        _wait_for_server(server, port)
        assert _request(port, "/zero") == (200, b"7")
        assert _request(port, "/add")[0] == 400
        assert _request(port, "/add", "POST", b"[]", "application/json") == (
            400, b'{"error":"expected 2 arguments, got 0"}')
        assert _request(port, "/add", "POST", b"[2,3,4]", "application/json") == (
            400, b'{"error":"expected 2 arguments, got 3"}')
        assert _request(port, "/maybe", "POST", b"[]", "application/json") == (
            200, b"42")
        assert _request(port, "/maybe", "POST", b"[9]", "application/json") == (
            200, b"9")
        assert _request(port, "/maybe", "POST", b"[9,10]", "application/json") == (
            400, b'{"error":"expected between 0 and 1 arguments, got 2"}')
        assert _request(port, "/maybe", "POST", b'"wrong"', "application/json") == (
            400, b'{"error":"invalid type: string \\"wrong\\", expected i64"}')
        assert _request(port, "/maybe", "POST", b"wrong", "text/plain") == (
            400, b'invalid type: string "wrong", expected i64')
        assert _request(port, "/add", "POST", b"[2,3]", "Application/JSON; charset=utf-8") == (
            200, b"5")
        assert _request(port, "/echo", "POST", b'"hello"', "application/json") == (
            200, b'"hello"')
        assert _request(port, "/echo", "POST", b"{", "application/json") == (
            400, b'{"error":"Invalid JSON provided"}')
        assert _request(port, "/echo", "POST", b"hello", "text/plain") == (
            200, b"hello")
        assert _request(port, "/echo", "POST", b"object", "text/plain") == (
            200, b'{"value":7}')
        assert _request(port, "/echo", "POST", b"explode", "text/plain") == (
            400, b"function failed")
        assert _request(port, "/echo", "POST", b"panic", "text/plain") == (
            400, b"generated panic")
        assert _request(port, "/echo", "POST", b'"panic"', "application/json") == (
            400, b'{"error":"generated panic"}')
        assert _request(port, "/missing")[0] == 404
        assert _request(port, "/missing", "POST", b"ignored", "text/plain") == (
            404, b"Not found")
        assert _request(port, "/missing", "POST", b"ignored", "application/json") == (
            404, b'{"error":"Not found"}')
        assert _request(port, "/echo", "POST", b"\xff\x00\x80", "text/plain") == (
            400, b"Invalid UTF-8 request body (base64: /wCA)")
        assert _request(port, "/echo", "POST", b"\xff", "application/json") == (
            400, b'{"error":"Invalid JSON provided"}')
    finally:
        server.terminate()
        server.wait(timeout=10)


def _typescript_files(backend: TypeScriptBackend) -> dict[str, str]:
    implementation = """# src/sample.ts

```ts
import type { MarshaFunction } from './main.js';

export function zero(): number {
  return 7;
}

export function add(left: number, right: number): number {
  return left + right;
}

export function maybe(value?: number): number {
  return value ?? 42;
}

export function echo(value: string): string | { value: number } {
  if (value === 'explode') throw new Error('function failed');
  if (value === 'object') return { value: 7 };
  return value;
}

function parseNumber(value: unknown, raw: boolean): number {
  if (raw || typeof value !== 'number') throw new Error('expected a number');
  return value;
}

function parseString(value: unknown): string {
  if (typeof value !== 'string') throw new Error('expected a string');
  return value;
}

export const __marsha_functions = {
  zero: {
    parameters: [],
    parseArgument: () => undefined,
    invoke: () => zero(),
  },
  add: {
    parameters: [
      { name: 'left', type: 'number', optional: false },
      { name: 'right', type: 'number', optional: false },
    ],
    parseArgument: (_index: number, value: unknown, raw: boolean) =>
      parseNumber(value, raw),
    invoke: (args: readonly unknown[]) => add(args[0] as number, args[1] as number),
  },
  maybe: {
    parameters: [{ name: 'value', type: 'number', optional: true }],
    parseArgument: (_index: number, value: unknown, raw: boolean) =>
      parseNumber(value, raw),
    invoke: (args: readonly unknown[]) => maybe(args[0] as number | undefined),
  },
  echo: {
    parameters: [{ name: 'value', type: 'string', optional: false }],
    parseArgument: (_index: number, value: unknown) => parseString(value),
    invoke: (args: readonly unknown[]) => echo(args[0] as string),
  },
} satisfies Record<string, MarshaFunction>;
```

# package.json

```json
{
  "type": "module",
  "scripts": {
    "build": "tsc -p tsconfig.json",
    "test": "npm run build && node --test dist/sample.test.js",
    "format": "oxfmt --write src",
    "lint": "oxlint src"
  },
  "dependencies": { "commander": "^12" },
  "devDependencies": {
    "typescript": "__TS_VERSION__",
    "@types/node": "^22",
    "oxfmt": "^0.7",
    "oxlint": "^0.15"
  }
}
```

# tsconfig.json

```json
{
  "compilerOptions": {
    "target": "ES2022",
    "module": "NodeNext",
    "moduleResolution": "NodeNext",
    "strict": true,
    "rootDir": "src",
    "outDir": "dist",
    "skipLibCheck": true
  }
}
```
"""
    implementation = implementation.replace(
        "__TS_VERSION__", backend.target_version)
    oracle = """# src/sample.test.ts

```ts
import assert from 'node:assert/strict';
import test from 'node:test';
import { add } from './sample.js';

test('generated implementation works', () => {
  assert.equal(add(2, 3), 5);
});
```
"""
    return backend.compose(implementation, oracle)


@pytest.mark.skipif(not shutil.which("npm") or not shutil.which("node")
                    or not shutil.which("tsc"),
                    reason="TypeScript toolchain unavailable")
def test_composed_typescript_cli_and_http_runtime(tmp_path: Path) -> None:
    backend = TypeScriptBackend()
    backend.target_version = backend._installed_version()
    root = tmp_path / "typescript"
    _write_project(root, _typescript_files(backend))
    npm = shutil.which("npm")
    node = shutil.which("node")
    assert npm is not None and node is not None
    installed = subprocess.run(
        [npm, "install", "--no-audit", "--no-fund"], cwd=root,
        capture_output=True, text=True, timeout=300,
    )
    assert installed.returncode == 0, installed.stdout + installed.stderr
    source_files = [
        str(root / "src" / name)
        for name in ("sample.ts", "main.ts", "sample.test.ts")
    ]
    backend.format_files(source_files)
    lint = backend.lint_files(source_files)
    assert not [finding for findings in lint.values() for finding in findings]
    tested = subprocess.run(
        [npm, "test"], cwd=root, capture_output=True, text=True, timeout=180,
    )
    assert tested.returncode == 0, tested.stdout + tested.stderr
    cli = root / "dist" / "main.js"

    result = subprocess.run(
        [node, str(cli), "-c", "add", "2", "3"], capture_output=True,
        text=True, timeout=10,
    )
    assert result.returncode == 0 and json.loads(result.stdout) == 5
    result = subprocess.run(
        [node, str(cli), "-j", "-t", "-c", "add", "2", "3"],
        capture_output=True, text=True, timeout=10,
    )
    assert result.returncode == 0 and json.loads(result.stdout) == 5
    result = subprocess.run(
        [node, str(cli), "-j", "-c", "echo", "hello"],
        capture_output=True, text=True, timeout=10,
    )
    assert result.returncode == 1 and result.stdout == ""
    assert result.stderr == "error: Invalid JSON provided\n"
    result = subprocess.run(
        [node, str(cli), "default-selection"], capture_output=True,
        text=True, timeout=10,
    )
    assert result.returncode == 0 and result.stdout == "default-selection"
    result = subprocess.run(
        [node, str(cli), "-c", "maybe"], capture_output=True,
        text=True, timeout=10,
    )
    assert result.returncode == 0 and result.stdout == "42"
    result = subprocess.run(
        [node, str(cli), "-c", "maybe", "9"], capture_output=True,
        text=True, timeout=10,
    )
    assert result.returncode == 0 and result.stdout == "9"
    result = subprocess.run(
        [node, str(cli), "-c", "echo", "-t", "object"], capture_output=True,
        text=True, timeout=10,
    )
    assert result.returncode == 0 and result.stdout == '{"value":7}'
    result = subprocess.run(
        [node, str(cli), "-c", "echo", "-t", "--", "--serve"],
        capture_output=True, text=True, timeout=10,
    )
    assert result.returncode == 0 and result.stdout == "--serve"
    result = subprocess.run(
        [node, str(cli), "-c", "echo", "-t", "--", "--serve", "123"],
        capture_output=True, text=True, timeout=10,
    )
    assert result.returncode == 1 and result.stderr == (
        "error: expected 1 arguments, got 2\n"
    )
    result = subprocess.run(
        [node, str(cli), "-c", "echo", '"hello"'], capture_output=True,
        text=True, timeout=10,
    )
    assert result.returncode == 0 and result.stdout == '"hello"'
    result = subprocess.run(
        [node, str(cli), "-c", "echo", "-i", "hello"], input='"hello"',
        capture_output=True, text=True, timeout=10,
    )
    assert result.returncode == 0 and result.stdout == '"hello"'
    stream_file = tmp_path / "input.json"
    stream_file.write_text("[2,3]", encoding="utf-8")
    for input_args, input_text in ((["-i"], "[2,3]"), (["-f", str(stream_file)], None)):
        result = subprocess.run(
            [node, str(cli), "-c", "add", *input_args],
            input=input_text, capture_output=True, text=True, timeout=10,
        )
        assert result.returncode == 1
        assert result.stderr == "error: expected 2 arguments, got 1\n"
    stream_file.write_text('"file"', encoding="utf-8")
    result = subprocess.run(
        [node, str(cli), "-c", "echo", "-i", "-f", str(stream_file), "positional"],
        input='"stdin"', capture_output=True, text=True, timeout=10,
    )
    assert result.returncode == 0 and json.loads(result.stdout) == "stdin"
    result = subprocess.run(
        [node, str(cli), "-c", "echo", "-f", str(stream_file), "positional"],
        capture_output=True, text=True, timeout=10,
    )
    assert result.returncode == 0 and json.loads(result.stdout) == "file"
    result = subprocess.run(
        [node, str(cli), "-c", "echo", "-i"], input="raw stdin",
        capture_output=True, text=True, timeout=10,
    )
    assert result.returncode == 0 and result.stdout == "raw stdin"
    stream_file.write_text("raw file", encoding="utf-8")
    result = subprocess.run(
        [node, str(cli), "-c", "echo", "-t", "-f", str(stream_file)],
        capture_output=True, text=True, timeout=10,
    )
    assert result.returncode == 0 and result.stdout == "raw file"
    for input_args, payload in ((["-i"], '"stdin-json"'),
                                (["-f", str(stream_file)], '"file-json"')):
        is_stdin = input_args[0] == "-i"
        if not is_stdin:
            stream_file.write_text(payload, encoding="utf-8")
        result = subprocess.run(
            [node, str(cli), "-j", "-c", "echo", *input_args],
            input=payload if is_stdin else None,
            capture_output=True, text=True, timeout=10,
        )
        assert result.returncode == 0 and result.stdout == payload
    for input_args in (["-i"], ["-f", str(stream_file)]):
        is_stdin = input_args[0] == "-i"
        if not is_stdin:
            stream_file.write_text("not-json", encoding="utf-8")
        result = subprocess.run(
            [node, str(cli), "-j", "-c", "echo", *input_args],
            input="not-json" if is_stdin else None,
            capture_output=True, text=True, timeout=10,
        )
        assert result.returncode == 1 and result.stdout == ""
        assert result.stderr == "error: Invalid JSON provided\n"
    result = subprocess.run(
        [node, str(cli), "-c", "echo", "-j", "-t", "hello"],
        capture_output=True, text=True, timeout=10,
    )
    assert result.returncode == 1 and result.stdout == ""
    result = subprocess.run(
        [node, str(cli), "-c", "add", "2"], capture_output=True,
        text=True, timeout=10,
    )
    assert result.returncode == 1 and "expected 2 arguments, got 1" in result.stderr
    result = subprocess.run(
        [node, str(cli), "-c", "maybe", "-j", '"wrong"'],
        capture_output=True, text=True, timeout=10,
    )
    assert result.returncode == 1 and result.stdout == ""
    assert result.stderr == "error: expected a number\n"
    result = subprocess.run(
        [node, str(cli), "-c", "maybe", "-t", "wrong"],
        capture_output=True, text=True, timeout=10,
    )
    assert result.returncode == 1 and result.stdout == ""
    assert result.stderr == "error: expected a number\n"
    result = subprocess.run(
        [node, str(cli), "-c", "add", "2", "3", "4"], capture_output=True,
        text=True, timeout=10,
    )
    assert result.returncode == 1 and "expected 2 arguments, got 3" in result.stderr
    result = subprocess.run(
        [node, str(cli), "-c", "echo", "explode"], capture_output=True,
        text=True, timeout=10,
    )
    assert result.returncode == 1 and result.stderr == "error: function failed\n"
    result = subprocess.run(
        [node, str(cli), "-c", "not-a-function"], capture_output=True,
        text=True, timeout=10,
    )
    assert result.returncode == 1 and result.stdout == ""
    assert result.stderr.startswith(
        "error: option '-c, --func <name>' argument 'not-a-function' is invalid."
    )
    result = subprocess.run(
        [node, str(cli), "-c", "--serve"], capture_output=True,
        text=True, timeout=10,
    )
    assert result.returncode != 0 and result.stderr
    output_path = tmp_path / "result.json"
    result = subprocess.run(
        [node, str(cli), "-c", "add", "-o", str(output_path), "4", "5"],
        capture_output=True, text=True, timeout=10,
    )
    assert result.returncode == 0 and result.stdout == ""
    assert output_path.read_text() == "9"
    result = subprocess.run(
        [node, str(cli), "-c", "add", "--outfile=--serve", "4", "5"],
        cwd=tmp_path, capture_output=True, text=True, timeout=10,
    )
    assert result.returncode == 0 and result.stdout == ""
    assert (tmp_path / "--serve").read_text() == "9"

    port = _port()
    server = subprocess.Popen(
        [node, str(cli), "-c", "not-a-function", "--serve", str(port)],
        cwd=root, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
    )
    try:
        _wait_for_server(server, port)
    finally:
        server.terminate()
        server.wait(timeout=10)

    port = _port()
    server = subprocess.Popen(
        [node, str(cli), "-c", "echo", "--serve", str(port), "ignored", "-t"],
        cwd=root, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
    )
    try:
        _wait_for_server(server, port)
    finally:
        server.terminate()
        server.wait(timeout=10)
    server = subprocess.Popen(
        [node, str(cli), "-c", "echo", "ignored", "--serve", str(port), "-t"],
        cwd=root, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
    )
    try:
        _wait_for_server(server, port)
        assert _request(port, "/zero") == (200, b"7")
        assert _request(port, "/add")[0] == 400
        assert _request(port, "/add", "POST", b"[]", "application/json") == (
            400, b'{"error":"expected 2 arguments, got 0"}')
        assert _request(port, "/add", "POST", b"[2,3,4]", "application/json") == (
            400, b'{"error":"expected 2 arguments, got 3"}')
        assert _request(port, "/maybe", "POST", b"[]", "application/json") == (
            200, b"42")
        assert _request(port, "/maybe", "POST", b"[9]", "application/json") == (
            200, b"9")
        assert _request(port, "/maybe", "POST", b"[9,10]", "application/json") == (
            400, b'{"error":"expected between 0 and 1 arguments, got 2"}')
        assert _request(port, "/maybe", "POST", b'"wrong"', "application/json") == (
            400, b'{"error":"expected a number"}')
        assert _request(port, "/maybe", "POST", b"wrong", "text/plain") == (
            400, b"expected a number")
        assert _request(port, "/add", "POST", b"[2,3]", "Application/JSON; charset=utf-8") == (
            200, b"5")
        assert _request(port, "/echo", "POST", b'"hello"', "application/json") == (
            200, b'"hello"')
        assert _request(port, "/echo", "POST", b"{", "application/json") == (
            400, b'{"error":"Invalid JSON provided"}')
        assert _request(port, "/echo", "POST", b"hello", "text/plain") == (
            200, b"hello")
        assert _request(port, "/echo", "POST", b"object", "text/plain") == (
            200, b'{"value":7}')
        assert _request(port, "/echo", "POST", b"explode", "text/plain") == (
            400, b"function failed")
        assert _request(port, "/missing")[0] == 404
        assert _request(port, "/toString") == (404, b'{"error":"Not found"}')
        assert _request(port, "/echo", "POST", b"\xff\x00\x80", "text/plain") == (
            400, b"Invalid UTF-8 request body (base64: /wCA)")
        assert _request(port, "/echo", "POST", b"\xff", "application/json") == (
            400, b'{"error":"Invalid JSON provided"}')
    finally:
        server.terminate()
        server.wait(timeout=10)
