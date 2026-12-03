"""Regression coverage for the Rust target backend."""

from __future__ import annotations

import asyncio
import http.client
import os
import shutil
import socket
import subprocess
import time
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, patch
import pytest

from marsha.backends.rust import RustBackend
from marsha.tools import CATEGORY_INSTALLED_ENV, CATEGORY_REGISTRY, ToolContext


def backend(version: str = "1.85.1") -> RustBackend:
    with patch("marsha.backends.rust._rustc_version", return_value="1.85.1"):
        return RustBackend(version)


def section(filename: str, language: str, source: str) -> str:
    return f"# {filename}\n\n```{language}\n{source}\n```\n"


def valid_manifest(version: str = "1.85.1") -> str:
    return f"""[package]
name = "sample"
version = "0.1.0"
edition = "2021"
rust-version = "{version}"

[dependencies]
clap = {{ version = "4", features = ["derive"] }}
serde = {{ version = "1", features = ["derive"] }}
serde_json = "1"
tiny_http = "0.12"
"""


def test_rust_identity_and_full_artifact_contract() -> None:
    target = backend()
    assert target.id == "rust"
    assert target.code_fence_lang == "rust"
    assert target.source_name("example") == "src/lib.rs"
    assert target.test_name("example") == "src/lib.rs"
    assert target.manifest_name() == "Cargo.toml"
    assert target.artifact_contract("example") == [
        ("source", "src/lib.rs"),
        ("test", "src/lib.rs"),
        ("cli", "src/main.rs"),
        ("manifest", "Cargo.toml"),
    ]


def test_version_default_is_installed_rustc() -> None:
    with patch("marsha.backends.rust._rustc_version", return_value="1.93.0"):
        assert RustBackend().target_version == "1.93.0"


def test_version_accepts_stable_version_not_newer_than_compiler() -> None:
    with patch("marsha.backends.rust._rustc_version", return_value="1.85.1"):
        assert RustBackend("1.0.0").target_version == "1.0.0"
        assert RustBackend("1.85.1").target_version == "1.85.1"


def test_version_rejects_non_stable_or_malformed_versions() -> None:
    for value in (
        "1",
        "1.85",
        "1.85.1-alpha",
        "1.85.1+build",
        "v1.85.1",
        "01.85.1",
        "1.085.1",
        "1.85.01",
        "١.85.1",
        "1.85.1٢",
        "",
    ):
        with (
            patch("marsha.backends.rust._rustc_version", return_value="1.85.1"),
            pytest.raises(ValueError, match="Invalid target version"),
        ):
            RustBackend(value)


def test_version_rejects_newer_requested_toolchain() -> None:
    with (
        patch("marsha.backends.rust._rustc_version", return_value="1.85.1"),
        pytest.raises(RuntimeError, match="toolchain unavailable.*1.86.0"),
    ):
        RustBackend("1.86.0")


def test_compose_combines_implementation_and_inline_oracle_tests() -> None:
    target = backend()
    impl = (
        section("src/lib.rs", "rust",
                "pub fn add(a: i32, b: i32) -> i32 { a + b }")
        + section("src/main.rs", "rust", "fn main() {}")
        + section("Cargo.toml", "toml", valid_manifest())
    )
    oracle = section(
        "src/lib.rs",
        "rust",
        "#[cfg(test)] mod tests { use super::*; #[test] fn works() { assert_eq!(add(1, 2), 3); } }",
    )
    composed = target.compose(impl, oracle)
    assert set(composed) == {"src/lib.rs", "src/main.rs", "Cargo.toml"}
    assert "pub fn add" in composed["src/lib.rs"]
    assert "#[cfg(test)]" in composed["src/lib.rs"]
    assert "fn works" in composed["src/lib.rs"]
    assert composed["src/main.rs"] == "fn main() {}\n"
    assert list(composed) == ["src/lib.rs", "src/main.rs", "Cargo.toml"]


def test_compose_without_oracle_source_keeps_implementation() -> None:
    target = backend()
    impl = section("src/lib.rs", "rust", "pub fn answer() -> i32 { 42 }")
    assert target.compose(impl, section("other.rs", "rust", "#[test] fn no() {}")) == {
        "src/lib.rs": "pub fn answer() -> i32 { 42 }\n"
    }


def test_artifact_validation_requires_manifest_dependencies_and_project_files() -> None:
    target = backend()
    impl = (
        section("src/lib.rs", "rust", "pub fn answer() -> i32 { 42 }")
        + section("src/main.rs", "rust", "fn main() {}")
        + section("Cargo.toml", "toml", valid_manifest())
    )
    assert target.validate_markdown(impl, "impl", "sample")
    assert target.validate_markdown(
        section("src/lib.rs", "rust",
                "#[cfg(test)] mod tests {}"), "oracle", "sample"
    )
    extra_dependency = impl.replace(
        'tiny_http = "0.12"', 'tiny_http = "0.12"\nregex = "1"'
    )
    assert not target.validate_markdown(extra_dependency, "impl", "sample")
    used_extra_dependency = extra_dependency.replace(
        "fn main() {}",
        'use regex::Regex;\nfn main() { let _ = Regex::new("x"); }',
    )
    comment_only_dependency = extra_dependency.replace(
        "fn main() {}",
        "// regex::Regex is mentioned here only.\nfn main() {}",
    )
    assert not target.validate_markdown(
        comment_only_dependency, "impl", "sample")
    string_only_dependency = extra_dependency.replace(
        "fn main() {}",
        'fn main() { let _ = "regex::Regex"; }',
    )
    assert not target.validate_markdown(
        string_only_dependency, "impl", "sample")
    lifetime_dependency = extra_dependency.replace(
        "fn main() {}",
        """fn main<'a>() { let _ = regex::Regex::new("x"); let _ = 'x'; }""",
    )
    assert target.validate_markdown(lifetime_dependency, "impl", "sample")
    assert target.validate_markdown(used_extra_dependency, "impl", "sample")
    assert target.validate_markdown(
        section("src/lib.rs", "rust", "pub fn answer() {}"), "unit", "src/lib.rs"
    )
    assert not target.validate_markdown(
        impl.replace('edition = "2021"', 'edition = "2024"'), "impl", "sample"
    )
    assert not target.validate_markdown(impl, "impl", "different")
    assert not target.validate_markdown(
        impl.replace('tiny_http = "0.12"', 'other = "1"'), "impl", "sample"
    )
    assert not target.validate_markdown(
        impl.replace('rust-version = "1.85.1"', 'rust-version = "1.84.0"'),
        "impl",
        "sample",
    )
    assert not target.validate_markdown(
        impl.replace(section("src/main.rs", "rust", "fn main() {}"), ""),
        "impl",
        "sample",
    )
    assert not target.validate_markdown(
        impl.replace('features = ["derive"]',
                     'features = []', 1), "impl", "sample"
    )
    serde_without_derive = impl.replace(
        'features = ["derive"]', 'features = []', 2
    )
    assert not target.validate_markdown(serde_without_derive, "impl", "sample")


def test_tool_commands_layer_all_six_rust_commands() -> None:
    target = backend()
    commands = target.tool_commands(ToolContext("gen", backend=target))
    expected = {
        "search-dependencies",
        "dependency-docs",
        "list-dependencies",
        "show-dependency",
        "list-symbols",
        "show-symbol",
    }
    assert expected <= set(commands)
    assert commands["search-dependencies"].category == CATEGORY_REGISTRY
    assert commands["dependency-docs"].category == CATEGORY_REGISTRY
    for name in ("list-dependencies", "show-dependency", "list-symbols", "show-symbol"):
        assert commands[name].category == CATEGORY_INSTALLED_ENV


def test_rust_symbol_tools_read_public_items(tmp_path: Any) -> None:
    source_dir = tmp_path / "src"
    source_dir.mkdir()
    (source_dir / "lib.rs").write_text(
        "pub struct Record;\npub fn compute() -> i32 { 1 }\nfn hidden() {}\n",
        encoding="utf-8",
    )
    target = backend()
    context = ToolContext("impl-opt", workdir=str(tmp_path), backend=target)
    commands = target.tool_commands(context)
    assert asyncio.run(
        commands["list-symbols"].handler(["lib"])) == "Record\ncompute"
    assert "pub fn compute" in asyncio.run(
        commands["show-symbol"].handler(["lib", "compute"])
    )


def test_installed_env_requires_candidate_manifest(tmp_path: Any) -> None:
    target = backend()
    context = ToolContext("impl-opt", workdir=str(tmp_path), backend=target)
    assert not target.installed_env_usable(context)
    (tmp_path / "Cargo.toml").write_text(valid_manifest(), encoding="utf-8")
    assert target.installed_env_usable(context)


def test_run_tests_reports_missing_toolchain_as_unavailable() -> None:
    target = backend()
    with patch("marsha.backends.rust.shutil.which", return_value=None):
        passed, results = asyncio.run(
            target.run_tests("src/lib.rs", "src/lib.rs", "Cargo.toml")
        )
    assert passed is None
    assert "unavailable" in results


@pytest.mark.parametrize(
    ("cargo_output", "expected_result"),
    [
        ("error: failed to get `serde` as a dependency", None),
        ("test generated_functions_match_examples ... FAILED", False),
    ],
)
def test_run_tests_distinguishes_dependency_errors_from_test_failures(
    tmp_path: Any, cargo_output: str, expected_result: bool | None
) -> None:
    target = backend()
    source = tmp_path / "src" / "lib.rs"
    source.parent.mkdir()
    source.write_text("", encoding="utf-8")
    process = SimpleNamespace(returncode=1)
    with (
        patch("marsha.backends.rust.shutil.which",
              return_value="/usr/bin/cargo"),
        patch(
            "marsha.backends.rust.asyncio.create_subprocess_exec",
            new_callable=AsyncMock,
            return_value=process,
        ),
        patch(
            "marsha.backends.rust.run_subprocess",
            new_callable=AsyncMock,
            return_value=(cargo_output, ""),
        ),
    ):
        result, output = asyncio.run(
            target.run_tests(str(source), str(source), "Cargo.toml")
        )
    assert result is expected_result
    assert cargo_output in output


def test_toolchain_detection_uses_rustc_and_cargo() -> None:
    target = backend()
    with (
        patch("marsha.backends.rust._rustc_version", return_value="1.85.1"),
        patch(
            "marsha.backends.rust.shutil.which",
            side_effect=lambda name: (
                "/usr/bin/rustc" if name == "rustc" else "/usr/bin/cargo"
            ),
        ),
    ):
        assert target.toolchain_ok()
        assert target.toolchain() == "/usr/bin/rustc"


def test_make_executable_is_a_noop(tmp_path: Any) -> None:
    target = backend()
    source = tmp_path / "src" / "lib.rs"
    source.parent.mkdir()
    source.write_text("pub fn answer() -> i32 { 42 }", encoding="utf-8")
    target.make_executable(str(source))
    assert source.read_text(
        encoding="utf-8") == "pub fn answer() -> i32 { 42 }"


def test_lint_files_routes_clippy_diagnostics_to_source_files(tmp_path: Any) -> None:
    target = backend()
    project = tmp_path
    lib = project / "src" / "lib.rs"
    main = project / "src" / "main.rs"
    lib.parent.mkdir()
    lib.write_text("", encoding="utf-8")
    main.write_text("", encoding="utf-8")
    output = (
        "src/lib.rs:3:5: warning: library diagnostic\n"
        "src/main.rs:8:2: warning: binary diagnostic\n"
        "warning: 2 warnings emitted\n"
    )
    completed = subprocess.CompletedProcess(
        ["cargo", "clippy"], 1, output, ""
    )
    with (
        patch("marsha.backends.rust.shutil.which", return_value="cargo"),
        patch("marsha.backends.rust.subprocess.run", return_value=completed),
    ):
        findings = target.lint_files([str(main), str(lib)])

    assert findings[str(lib)] == [
        "src/lib.rs:3:5: warning: library diagnostic"]
    assert findings[str(main)] == [
        "src/main.rs:8:2: warning: binary diagnostic",
        "warning: 2 warnings emitted",
    ]


def test_real_cargo_toolchain_can_run_inline_oracle_tests(tmp_path: Any) -> None:
    cargo = shutil.which("cargo")
    if cargo is None or shutil.which("rustc") is None:
        return
    root = tmp_path
    (root / "src").mkdir()
    (root / "Cargo.toml").write_text(valid_manifest(), encoding="utf-8")
    (root / "src" / "lib.rs").write_text(
        "pub fn add(a: i32, b: i32) -> i32 { a + b }\n"
        "#[cfg(test)] mod tests { use super::*; #[test] fn adds() { assert_eq!(add(1, 2), 3); } }\n",
        encoding="utf-8",
    )
    target = backend()
    with patch.dict(os.environ, {"CARGO_NET_OFFLINE": "true"}):
        passed, results = asyncio.run(
            target.run_tests(
                str(root / "src" / "lib.rs"),
                str(root / "src" / "lib.rs"),
                str(root / "Cargo.toml"),
            )
        )
    assert passed is True, results


def test_impl_prompt_requires_none_for_omitted_option_arguments() -> None:
    from marsha.meta import MarshaMeta

    meta = MarshaMeta("example.mrsh")
    meta.filename = "example"
    meta.functions = []
    meta.void_funcs = []
    meta.types = None

    prompt = backend().impl_prompt(meta)
    assert "last generated function in source order" in prompt
    assert "omitted optional parameter" in prompt
    assert "pass `None`" in prompt
    assert "`expected N arguments, got M`" in prompt
    assert "`expected between N and M arguments, got K`" in prompt
    assert "Unknown-function, input, and execution errors use the request's error format" in prompt
    assert 'JSON requests return exactly `{"error":"..."}`' in prompt
    assert "raw requests return plain text" in prompt
    assert "stdin/file input selects JSON output when the entire payload parses as JSON" in prompt
    assert "positional input selects JSON output when at least one argument parses as JSON" in prompt
    assert "no positional arguments, use text output" in prompt


def test_generated_cargo_project_cli_and_http_contract(tmp_path: Any) -> None:
    cargo = shutil.which("cargo")
    rustc = shutil.which("rustc")
    if cargo is None or rustc is None:
        pytest.skip("Rust toolchain is unavailable")

    target = RustBackend()
    root = tmp_path
    implementation = (
        section(
            "src/lib.rs",
            "rust",
            """pub fn greet(name: String) -> String {
    format!("hello {name}")
}

pub fn join(left: String, right: Option<String>) -> String {
    left + right.as_deref().unwrap_or("")
}

pub fn explode(_message: String) -> String {
    panic!("fixture panic")
}

pub fn explode_zero() -> i32 {
    panic!("zero-argument fixture panic")
}

pub fn answer() -> i32 {
    42
}

pub fn echo(values: Vec<String>) -> Vec<String> {
    values
}"""
        )
        + section(
            "src/main.rs",
            "rust",
            r'''use clap::Parser;
use serde_json::{json, Value};
use std::error::Error;
use std::fs;
use std::io::{self, Read, Write};
use tiny_http::{Header, Method, Request, Response, Server, StatusCode};

#[derive(Parser)]
struct Args {
    #[arg(short = 'c', long, value_parser = ["greet", "join", "answer", "explode", "explode_zero", "echo"])]
    func: Option<String>,
    #[arg(short = 'j', long)]
    force_json: bool,
    #[arg(short = 't', long)]
    force_text: bool,
    #[arg(short = 'i', long)]
    stdin: bool,
    #[arg(short = 'f', long)]
    infile: Option<String>,
    #[arg(short = 'o', long)]
    outfile: Option<String>,
    #[arg(short = 's', long)]
    serve: Option<u16>,
    #[arg(value_name = "ARG")]
    values: Vec<String>,
}

fn count_error(_name: &str, minimum: usize, maximum: usize, got: usize) -> String {
    if minimum == maximum {
        format!("expected {maximum} arguments, got {got}")
    } else {
        format!("expected between {minimum} and {maximum} arguments, got {got}")
    }
}

fn string_value(values: &[Value], index: usize) -> Result<String, String> {
    values
        .get(index)
        .and_then(Value::as_str)
        .map(str::to_owned)
        .ok_or_else(|| format!("argument {} must be string", index + 1))
}

fn execute(name: &str, values: Vec<Value>) -> Result<Value, String> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        match name {
            "answer" => {
                if !values.is_empty() {
                    return Err(count_error(name, 0, 0, values.len()));
                }
                Ok(json!(sample::answer()))
            }
            "explode_zero" => {
                if !values.is_empty() {
                    return Err(count_error(name, 0, 0, values.len()));
                }
                Ok(json!(sample::explode_zero()))
            }
            "explode" => {
                if values.len() != 1 {
                    return Err(count_error(name, 1, 1, values.len()));
                }
                Ok(json!(sample::explode(string_value(&values, 0)?)))
            }
            "greet" => {
                if values.len() != 1 {
                    return Err(count_error(name, 1, 1, values.len()));
                }
                Ok(json!(sample::greet(string_value(&values, 0)?)))
            }
            "echo" => {
                if values.len() != 1 {
                    return Err(count_error(name, 1, 1, values.len()));
                }
                let values: Vec<String> = serde_json::from_value(values[0].clone())
                    .map_err(|_| "argument 1 must be an array of strings".to_owned())?;
                Ok(json!(sample::echo(values)))
            }
            "join" => {
                if !(1..=2).contains(&values.len()) {
                    return Err(count_error(name, 1, 2, values.len()));
                }
                let left = string_value(&values, 0)?;
                let right = match values.get(1) {
                    None | Some(Value::Null) => None,
                    Some(Value::String(value)) => Some(value.clone()),
                    Some(_) => return Err("argument 2 must be string or null".to_owned()),
                };
                Ok(json!(sample::join(left, right)))
            }
            _ => Err(format!("unknown function: {name}")),
        }
    }))
    .unwrap_or_else(|_| Err("function execution panicked".to_owned()))
}

fn split_json(value: Value) -> Vec<Value> {
    match value {
        Value::Array(values) => values,
        value => vec![value],
    }
}

fn read_payload(payload: &str, force_json: bool, force_text: bool) -> Result<(Vec<Value>, bool), String> {
    if force_json {
        let value = serde_json::from_str(payload).map_err(|error| error.to_string())?;
        return Ok((vec![value], true));
    }
    if force_text {
        return Ok((vec![Value::String(payload.to_owned())], false));
    }
    match serde_json::from_str(payload) {
        Ok(value) => Ok((vec![value], true)),
        Err(_) => Ok((vec![Value::String(payload.to_owned())], false)),
    }
}

fn cli_values(args: &Args) -> Result<(Vec<Value>, bool), String> {
    if args.stdin {
        let mut payload = String::new();
        io::stdin()
            .read_to_string(&mut payload)
            .map_err(|error| error.to_string())?;
        return read_payload(&payload, args.force_json, args.force_text);
    }
    if let Some(path) = &args.infile {
        let payload = fs::read_to_string(path).map_err(|error| error.to_string())?;
        return read_payload(&payload, args.force_json, args.force_text);
    }

    let mut values = Vec::new();
    let mut saw_json = args.force_json;
    for argument in &args.values {
        if args.force_json {
            values.push(serde_json::from_str(argument).map_err(|error| error.to_string())?);
        } else if args.force_text {
            values.push(Value::String(argument.clone()));
        } else if let Ok(value) = serde_json::from_str(argument) {
            values.push(value);
            saw_json = true;
        } else {
            values.push(Value::String(argument.clone()));
        }
    }
    Ok((values, saw_json))
}

fn render(value: &Value, text_mode: bool) -> String {
    if text_mode {
        if let Value::String(text) = value {
            return text.clone();
        }
    }
    serde_json::to_string(value).expect("JSON value serializes")
}

fn run_cli(args: Args) -> Result<(), String> {
    let name = args.func.as_deref().unwrap_or("echo");
    let (values, input_is_json) = cli_values(&args)?;
    let json_output = args.force_json || (!args.force_text && input_is_json);
    let value = execute(name, values)?;
    let output = render(&value, !json_output);
    if let Some(path) = args.outfile {
        fs::write(path, output).map_err(|error| error.to_string())?;
    } else {
        io::stdout()
            .write_all(output.as_bytes())
            .map_err(|error| error.to_string())?;
    }
    Ok(())
}

fn base64(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut output = String::new();
    for chunk in bytes.chunks(3) {
        let first = usize::from(chunk[0]);
        let second = chunk.get(1).map_or(0, |byte| usize::from(*byte));
        let third = chunk.get(2).map_or(0, |byte| usize::from(*byte));
        output.push(TABLE[first >> 2] as char);
        output.push(TABLE[((first & 3) << 4) | (second >> 4)] as char);
        if chunk.len() > 1 {
            output.push(TABLE[((second & 15) << 2) | (third >> 6)] as char);
        } else {
            output.push('=');
        }
        if chunk.len() > 2 {
            output.push(TABLE[third & 63] as char);
        } else {
            output.push('=');
        }
    }
    output
}

fn send(
    request: Request,
    status: u16,
    body: String,
    content_type: &str,
) -> Result<(), Box<dyn Error>> {
    let response = Response::from_string(body)
        .with_status_code(StatusCode(status))
        .with_header(Header::from_bytes("Content-Type", content_type).unwrap());
    request.respond(response)?;
    Ok(())
}

fn serve(port: u16) -> Result<(), String> {
    let server = Server::http(format!("127.0.0.1:{port}"))
        .map_err(|error| error.to_string())?;
    for mut request in server.incoming_requests() {
        let path = request.url().trim_start_matches('/').to_owned();
        let is_json = request.method() == &Method::Get || request
            .headers()
            .iter()
            .find(|header| {
                header
                    .field
                    .to_string()
                    .eq_ignore_ascii_case("Content-Type")
            })
            .map(|header| {
                header
                    .value
                    .as_str()
                    .split(';')
                    .next()
                    .unwrap_or("")
                    .trim()
                    .eq_ignore_ascii_case("application/json")
            })
            .unwrap_or(false);
        if !["answer", "greet", "join", "explode", "explode_zero", "echo"].contains(&path.as_str()) {
            let (body, content_type) = if is_json {
                (json!({"error": "Not found"}).to_string(), "application/json")
            } else {
                ("Not found".to_owned(), "text/plain")
            };
            send(request, 404, body, content_type)
                .map_err(|error| error.to_string())?;
            continue;
        }
        if request.method() == &Method::Get {
            if path != "answer" && path != "explode_zero" {
                let message = format!("/{path} is not a GET path");
                send(
                    request,
                    400,
                    json!({"error": message}).to_string(),
                    "application/json",
                )
                .map_err(|error| error.to_string())?;
                continue;
            }
            match execute(&path, Vec::new()) {
                Ok(value) => send(request, 200, render(&value, false), "application/json"),
                Err(message) => send(
                    request,
                    400,
                    json!({"error": message}).to_string(),
                    "application/json",
                ),
            }
            .map_err(|error| error.to_string())?;
            continue;
        }
        if request.method() != &Method::Post {
            send(request, 405, "Method not allowed".to_owned(), "text/plain")
                .map_err(|error| error.to_string())?;
            continue;
        }

        let is_json = request
            .headers()
            .iter()
            .find(|header| {
                header
                    .field
                    .to_string()
                    .eq_ignore_ascii_case("Content-Type")
            })
            .map(|header| {
                header
                    .value
                    .as_str()
                    .split(';')
                    .next()
                    .unwrap_or("")
                    .trim()
                    .eq_ignore_ascii_case("application/json")
            })
            .unwrap_or(false);
        let mut body = Vec::new();
        if request.as_reader().read_to_end(&mut body).is_err() {
            let (status, output, content_type) = if is_json {
                (400, json!({"error": "Invalid JSON provided"}).to_string(), "application/json")
            } else {
                (400, "Could not read request body".to_owned(), "text/plain")
            };
            send(request, status, output, content_type)
                .map_err(|error| error.to_string())?;
            continue;
        }

        if is_json {
            let parsed = match serde_json::from_slice::<Value>(&body) {
                Ok(value) => value,
                Err(_) => {
                    send(
                        request,
                        400,
                        json!({"error": "Invalid JSON provided"}).to_string(),
                        "application/json",
                    )
                    .map_err(|error| error.to_string())?;
                    continue;
                }
            };
            let values = split_json(parsed);
            match execute(&path, values) {
                Ok(value) => send(request, 200, render(&value, false), "application/json"),
                Err(message) => send(
                    request,
                    400,
                    json!({"error": message}).to_string(),
                    "application/json",
                ),
            }
            .map_err(|error| error.to_string())?;
        } else {
            let text = match String::from_utf8(body.clone()) {
                Ok(text) => text,
                Err(_) => {
                    let message = format!(
                        "Invalid UTF-8 request body (base64: {})",
                        base64(&body)
                    );
                    send(request, 400, message, "text/plain")
                        .map_err(|error| error.to_string())?;
                    continue;
                }
            };
            match execute(&path, vec![Value::String(text)]) {
                Ok(value) => send(request, 200, render(&value, true), "text/plain"),
                Err(message) => send(request, 400, message, "text/plain"),
            }
            .map_err(|error| error.to_string())?;
        }
    }
    Ok(())
}

fn main() {
    std::panic::set_hook(Box::new(|_| {}));
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let terminator = arguments
        .iter()
        .position(|argument| argument == "--")
        .unwrap_or(arguments.len());
    let pre_terminator_arguments = &arguments[..terminator];
    let serve_port = pre_terminator_arguments
        .iter()
        .enumerate()
        .find_map(|(index, argument)| {
            let value = if argument == "--serve" || argument == "-s" {
                pre_terminator_arguments.get(index + 1).map(String::as_str)
            } else if let Some(value) = argument.strip_prefix("--serve=") {
                Some(value)
            } else {
                argument.strip_prefix("-s").filter(|value| !value.is_empty())
            };
            value.and_then(|value| value.parse::<u16>().ok())
        });
    if let Some(port) = serve_port {
        if let Err(error) = serve(port) {
            eprintln!("error: {error}");
            std::process::exit(1);
        }
        return;
    }
    let args = Args::parse();
    if let Err(message) = run_cli(args) {
        eprintln!("error: {message}");
        std::process::exit(1);
    }
}''',
        )
        + section("Cargo.toml", "toml", valid_manifest(target.target_version))
    )
    oracle = section(
        "src/lib.rs",
        "rust",
        """#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generated_functions_match_examples() {
        assert_eq!(greet("Ada".to_owned()), "hello Ada");
        assert_eq!(join("a".to_owned(), Some("b".to_owned())), "ab");
        assert_eq!(answer(), 42);
    }
}""",
    )
    for path, content in target.compose(implementation, oracle).items():
        destination = root / path
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(content, encoding="utf-8")

    build = subprocess.run(
        [cargo, "build", "--quiet"],
        cwd=root,
        env={**os.environ, "CARGO_NET_OFFLINE": "true"},
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert build.returncode == 0, build.stdout + build.stderr

    executable = root / "target" / "debug" / (
        "sample.exe" if os.name == "nt" else "sample"
    )

    def run_cli(*arguments: str, input_text: str | None = None) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [str(executable), *arguments],
            cwd=root,
            input=input_text,
            capture_output=True,
            text=True,
            timeout=30,
        )
    default_call = run_cli('["default"]')
    assert default_call.returncode == 0
    assert default_call.stdout == '["default"]'
    assert default_call.stderr == ""
    json_call = run_cli("-j", "-t", "--func", "greet", '"Ada"')
    assert json_call.returncode == 0
    assert json_call.stdout == '"hello Ada"'
    text_call = run_cli("-t", "--func", "greet", "Ada")
    assert text_call.returncode == 0
    assert text_call.stdout == "hello Ada"
    optional_call = run_cli("--func", "join", '"left"')
    assert optional_call.returncode == 0
    assert optional_call.stdout == '"left"'

    stdin_call = run_cli("--stdin", "--func", "greet", input_text='"Lin"')
    assert stdin_call.returncode == 0
    assert stdin_call.stdout == '"hello Lin"'
    stdin_array = run_cli("--stdin", "--func", "echo",
                          input_text='["red","blue"]')
    assert stdin_array.returncode == 0
    assert stdin_array.stdout == '["red","blue"]'
    terminator_serve_value = run_cli("--func", "greet", "--", "--serve", "1")
    assert terminator_serve_value.returncode == 1
    assert "expected 1 arguments, got 2" in terminator_serve_value.stderr
    bad_input = run_cli("--func", "greet", "42")
    assert bad_input.returncode == 1
    assert bad_input.stdout == ""
    assert bad_input.stderr.startswith("error: argument 1 must be string\n")
    extra_input = run_cli("--func", "greet", "one", "two")
    assert extra_input.returncode == 1
    assert "expected 1 arguments, got 2" in extra_input.stderr
    unknown = run_cli("--func", "missing")
    assert unknown.returncode != 0
    assert "invalid value" in unknown.stderr.lower()
    assert unknown.stdout == ""

    panicked = run_cli("--func", "explode", '"boom"')
    assert panicked.returncode == 1
    assert panicked.stdout == ""
    assert panicked.stderr == "error: function execution panicked\n"

    array_input_path = root / "array.json"
    array_input_path.write_text('["red","blue"]', encoding="utf-8")
    array_file_call = run_cli(
        "--func", "echo", "--infile", str(array_input_path))
    assert array_file_call.returncode == 0
    assert array_file_call.stdout == '["red","blue"]'

    outfile = root / "result.txt"
    (root / "input.txt").write_text("File", encoding="utf-8")
    file_call = run_cli(
        "--func", "greet", "--infile", str(root /
                                           "input.txt"), "--outfile", str(outfile)
    )
    assert file_call.returncode == 0
    assert outfile.read_text(encoding="utf-8") == "hello File"

    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    server = subprocess.Popen(
        [str(executable), "--serve", str(port),
         "--force-json", "--func", "missing"],
        cwd=root,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    def request(
        method: str,
        path: str,
        body: str | bytes | None = None,
        content_type: str | None = None,
    ) -> tuple[int, str]:
        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        headers = {} if content_type is None else {"Content-Type": content_type}
        connection.request(method, path, body=body, headers=headers)
        response = connection.getresponse()
        result = (response.status, response.read().decode("utf-8"))
        connection.close()
        return result

    try:
        for _ in range(100):
            if server.poll() is not None:
                stdout, stderr = server.communicate()
                raise AssertionError(
                    f"generated server exited: {stdout!r} {stderr!r}"
                )
            try:
                get_answer = request("GET", "/answer")
                break
            except OSError:
                time.sleep(0.05)
        else:
            raise AssertionError("generated HTTP server did not start")

        assert get_answer == (200, "42")
        assert request("GET", "/explode_zero") == (
            400,
            '{"error":"function execution panicked"}',
        )
        assert request("GET", "/greet") == (
            400,
            '{"error":"/greet is not a GET path"}',
        )
        assert request("GET", "/missing") == (
            404,
            '{"error":"Not found"}',
        )
        assert request("POST", "/missing", "{}", "application/json") == (
            404,
            '{"error":"Not found"}',
        )
        assert request("POST", "/missing", "body", "text/plain") == (
            404,
            "Not found",
        )
        assert request(
            "POST",
            "/join",
            '["a","b"]',
            "Application/JSON; charset=utf-8",
        ) == (200, '"ab"')
        assert request("POST", "/greet", "Raw", "text/plain") == (
            200,
            "hello Raw",
        )
        assert request("POST", "/join", '"only-one"', "application/json") == (
            200,
            '"only-one"',
        )
        assert request("POST", "/explode", '"boom"', "application/json") == (
            400,
            '{"error":"function execution panicked"}',
        )
        assert request("POST", "/explode", "boom", "text/plain") == (
            400,
            "function execution panicked",
        )
        assert request("POST", "/greet", "{", "application/json") == (
            400,
            '{"error":"Invalid JSON provided"}',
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


def test_real_rust_formatter_and_clippy_hooks(tmp_path: Any) -> None:
    cargo = shutil.which("cargo")
    rustfmt = shutil.which("rustfmt")
    if cargo is None or rustfmt is None:
        pytest.skip("Rust formatting and Cargo tools are unavailable")
    clippy = subprocess.run(
        [cargo, "clippy", "--version"],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    if clippy.returncode != 0:
        pytest.skip("Cargo Clippy component is unavailable")

    root = tmp_path
    source_dir = root / "src"
    source_dir.mkdir()
    (root / "Cargo.toml").write_text(
        '[package]\nname = "hook_check"\nversion = "0.1.0"\nedition = "2021"\n',
        encoding="utf-8",
    )
    lib = source_dir / "lib.rs"
    main = source_dir / "main.rs"
    lib.write_text("pub fn answer()->u32{42}\n", encoding="utf-8")
    main.write_text(
        "fn main(){let _answer=hook_check::answer();}\n", encoding="utf-8")

    target = backend()
    target.format_files([str(lib), str(main)])
    assert "pub fn answer() -> u32 {" in lib.read_text(encoding="utf-8")
    assert "fn main() {" in main.read_text(encoding="utf-8")

    findings = target.lint_files([str(lib), str(main)])
    assert findings == {str(lib): [], str(main): []}


@pytest.mark.parametrize("missing_tool", ["rustc", "cargo", "rustfmt", "cargo-clippy"])
def test_toolchain_detection_requires_every_rust_tool(
    missing_tool: str,
) -> None:
    target = backend()

    def available_tool(name: str) -> str | None:
        return None if name == missing_tool else f"/usr/bin/{name}"

    with (
        patch(
            "marsha.backends.rust._rustc_version",
            side_effect=(
                RuntimeError("rustc unavailable")
                if missing_tool == "rustc"
                else lambda: "1.85.1"
            ),
        ),
        patch("marsha.backends.rust.shutil.which", side_effect=available_tool),
    ):
        assert not target.toolchain_ok()


def test_rust_backend_owns_inline_oracle_correction(tmp_path: Any) -> None:
    target = backend()
    source = """pub fn answer() -> i32 { 42 }

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn old_test() { assert_eq!(answer(), 42); }
}
"""
    implementation, oracle = target.correction_context(
        source, "external oracle")
    assert implementation == "pub fn answer() -> i32 { 42 }"
    assert oracle is not None and "old_test" in oracle

    lib = tmp_path / "src" / "lib.rs"
    lib.parent.mkdir()
    lib.write_text(source, encoding="utf-8")
    target.write_corrected_oracle(
        "# src/lib.rs\n\n```rust\n#[cfg(test)] mod tests { #[test] fn new_test() {} }\n```\n",
        source,
        str(lib),
        str(tmp_path),
    )
    corrected = lib.read_text(encoding="utf-8")
    assert "pub fn answer()" in corrected
    assert "new_test" in corrected
    assert "old_test" not in corrected

    implementation_project = tmp_path / "implementation"
    implementation_markdown = (
        section("src/lib.rs", "rust", "pub fn answer() -> i32 { 43 }")
        + section("src/main.rs", "rust", "fn main() {}")
        + section("Cargo.toml", "toml", valid_manifest())
    )
    target.write_corrected_implementation(
        implementation_markdown, source, str(implementation_project)
    )
    rewritten = (implementation_project / "src" / "lib.rs").read_text(
        encoding="utf-8"
    )
    assert "pub fn answer() -> i32 { 43 }" in rewritten
    assert "old_test" in rewritten


def test_real_failing_cargo_suite_is_reported_as_failure(tmp_path: Any) -> None:
    cargo = shutil.which("cargo")
    if cargo is None or shutil.which("rustc") is None:
        pytest.skip("Rust toolchain is unavailable")

    source_dir = tmp_path / "src"
    source_dir.mkdir()
    (tmp_path / "Cargo.toml").write_text(
        '[package]\nname = "failing_suite"\nversion = "0.1.0"\nedition = "2021"\n',
        encoding="utf-8",
    )
    source = source_dir / "lib.rs"
    source.write_text(
        "#[cfg(test)] mod tests { #[test] fn failing_oracle() { "
        'assert_eq!(1, 2); } }\n',
        encoding="utf-8",
    )

    with patch.dict(os.environ, {"CARGO_NET_OFFLINE": "true"}):
        passed, results = asyncio.run(
            backend().run_tests(str(source), str(source), None)
        )

    assert passed is False
    assert "failing_oracle" in results
    assert "FAILED" in results
