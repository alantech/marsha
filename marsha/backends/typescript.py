"""The TypeScript language backend and generated-project runtime."""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import subprocess
import tempfile
import urllib.parse
from mistletoe import ast_renderer
from mistletoe.block_token import Document

from marsha.backends.base import LanguageBackend
from marsha.meta import MarshaMeta, void_note
from marsha.tools import (
    CATEGORY_INSTALLED_ENV,
    CATEGORY_REGISTRY,
    SEARCH_RESULT_COUNT,
    ToolCommand,
    ToolContext,
    http_get,
    truncate,
)
from marsha.utils import run_subprocess


def _sections(markdown: str) -> list[tuple[str, str]]:
    """Extract non-empty fenced artifacts in document order."""
    ast = ast_renderer.get_ast(Document(markdown))
    result: list[tuple[str, str]] = []
    filename = ""
    for section in ast["children"]:
        if section["type"] == "Heading":
            filename = section["children"][0]["content"].strip()
        elif section["type"] == "CodeFence":
            content = section["children"][0]["content"]
            if content:
                result.append((filename, content))
    return result


def _single_artifact(markdown: str, filename: str) -> bool:
    ast = ast_renderer.get_ast(Document(markdown))
    if len(ast["children"]) != 2:
        return False
    heading, fence = ast["children"]
    return (
        heading["type"] == "Heading"
        and fence["type"] == "CodeFence"
        and heading["children"][0]["content"].strip() == filename
        and bool(fence["children"][0]["content"])
    )


async def _npm_registry_search(args: list[str]) -> str:
    query = " ".join(args).strip()
    if not query:
        return "error: search-dependencies needs a query"
    url = "https://registry.npmjs.org/-/v1/search?" + urllib.parse.urlencode(
        {"text": query, "size": SEARCH_RESULT_COUNT}
    )
    try:
        _status, _content_type, body = await http_get(url)
        data = json.loads(body.decode("utf-8", "replace"))
    except Exception as exc:
        return f"error: could not search npm registry: {exc}"
    objects = data.get("objects", []) if isinstance(data, dict) else []
    lines = [f'Packages matching "{query}" (from npm):']
    for item in objects[:SEARCH_RESULT_COUNT]:
        package = item.get("package", {}) if isinstance(item, dict) else {}
        if isinstance(package, dict) and package.get("name"):
            name = package["name"]
            description = package.get("description", "")
            lines.append(f"- {name} — https://www.npmjs.com/package/{name}")
            if description:
                lines.append(f"    {description}")
    if len(lines) == 1:
        return "error: no matching packages found on npm"
    return truncate("\n".join(lines))


async def _npm_package_docs(args: list[str]) -> str:
    if not args or not args[0].strip():
        return "error: dependency-docs needs a package name"
    name = args[0].strip()
    version = args[1].strip() if len(args) > 1 else "latest"
    package_path = urllib.parse.quote(name, safe="@/")
    version_path = urllib.parse.quote(version, safe="")
    try:
        _status, _content_type, body = await http_get(
            f"https://registry.npmjs.org/{package_path}/{version_path}"
        )
        data = json.loads(body.decode("utf-8", "replace"))
    except Exception as exc:
        return f"error: could not fetch metadata for {name}: {exc}"
    if not isinstance(data, dict):
        return f"error: invalid npm metadata for {name}"
    lines = [
        f"Package: {data.get('name', name)} {data.get('version', version)}"]
    if data.get("description"):
        lines.append(f"Description: {data['description']}")
    if data.get("homepage"):
        lines.append(f"Homepage: {data['homepage']}")
    readme = data.get("readme")
    if isinstance(readme, str) and readme.strip():
        lines.extend(["README extract:", readme[:8000]])
    return truncate("\n".join(lines))


async def _run_process(
    argv: list[str],
    cwd: str,
    timeout: float = 30,
) -> tuple[int | None, str, str]:
    try:
        process = await asyncio.create_subprocess_exec(
            *argv,
            cwd=cwd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await run_subprocess(process, timeout)
        return process.returncode, stdout, stderr
    except Exception as exc:
        return None, "", str(exc)


def _ensure_project_tool(tool: str, cwd: str) -> None:
    """Install generated-project dependencies before using a local npm tool."""
    manifest = os.path.join(cwd, "package.json")
    if not os.path.isfile(manifest):
        return

    binary_dir = os.path.join(cwd, "node_modules", ".bin")
    local_tool = os.path.join(binary_dir, tool)
    if os.name == "nt":
        local_tool += ".cmd"
    if os.path.isfile(local_tool):
        return

    npm = shutil.which("npm")
    if npm is None:
        raise RuntimeError(
            f"Cannot install project dependencies before running {tool}: npm is unavailable")

    try:
        result = subprocess.run(
            [npm, "install", "--no-audit", "--no-fund"],
            cwd=cwd,
            capture_output=True,
            text=True,
            check=False,
            timeout=300,
        )
    except Exception as exc:
        raise RuntimeError(
            f"Cannot install project dependencies before running {tool}: {exc}") from exc

    if result.returncode != 0:
        raise RuntimeError(
            f"Cannot install project dependencies before running {tool}: "
            f"{result.stdout}{result.stderr}"
        )
    if not os.path.isfile(local_tool):
        raise RuntimeError(
            f"Cannot run project tool {tool}: npm install did not provide {tool}"
        )


async def _npm_list(args: list[str], ctx: ToolContext | None) -> str:
    if not ctx or not ctx.workdir:
        return "error: no generated-project directory is available"
    code, stdout, stderr = await _run_process(
        ["npm", "ls", "--json", "--depth=0"], ctx.workdir
    )
    if code is None or code != 0:
        return f"error: could not list installed dependencies: {stderr or stdout}"
    try:
        data = json.loads(stdout)
        dependencies = data.get("dependencies", {})
        return (
            "\n".join(
                f"{name}@{info.get('version', 'unknown')}"
                for name, info in sorted(dependencies.items())
            )
            or "No dependencies installed."
        )
    except Exception as exc:
        return f"error: could not parse npm dependency list: {exc}"


async def _npm_show_dependency(args: list[str], ctx: ToolContext | None) -> str:
    if not args:
        return "error: show-dependency needs a package name"
    if not ctx or not ctx.workdir:
        return "error: no generated-project directory is available"
    code, stdout, stderr = await _run_process(
        ["npm", "ls", "--json", "--depth=0", args[0]], ctx.workdir
    )
    if code is None:
        return f"error: could not inspect installed dependency: {stderr}"
    try:
        data = json.loads(stdout)
        info = data.get("dependencies", {}).get(args[0])
        if not info:
            return f"not installed: {args[0]}"
        lines = [f"{args[0]}@{info.get('version', 'unknown')}"]
        if info.get("resolved"):
            lines.append(f"Resolved: {info['resolved']}")
        return "\n".join(lines)
    except Exception:
        return f"not installed: {args[0]}"


async def _npm_symbols(args: list[str], ctx: ToolContext | None) -> str:
    if not args:
        return "error: list-symbols needs a module name"
    cwd = ctx.workdir if ctx and ctx.workdir else ""
    script = (
        "const m=require(process.argv[1]); "
        'console.log(Object.keys(m).sort().join("\\n"))'
    )
    code, stdout, stderr = await _run_process(
        ["node", "-e", script, "--", args[0]], cwd
    )
    return (
        stdout.strip()
        if code == 0
        else f"error: could not load module: {stderr.strip()}"
    )


async def _npm_symbol(args: list[str], ctx: ToolContext | None) -> str:
    if len(args) < 2:
        return "error: show-symbol needs a module and symbol name"
    cwd = ctx.workdir if ctx and ctx.workdir else ""
    script = (
        "const m=require(process.argv[1]); const x=m[process.argv[2]]; "
        'if(x===undefined){console.log("not found");process.exit(0)} '
        "console.log(String(x)); if(x&&x.toString!==Function.prototype.toString) "
        "console.log(x.toString())"
    )
    code, stdout, stderr = await _run_process(
        ["node", "-e", script, "--", args[0], args[1]], cwd
    )
    return (
        stdout.strip()
        if code == 0
        else f"error: could not inspect symbol: {stderr.strip()}"
    )


def _generated_cli(filename: str) -> str:
    """Return the project-owned CLI and HTTP server for a generated module."""
    return f"""#!/usr/bin/env node
import {{ Command, Option }} from 'commander';
import {{ readFileSync, writeFileSync }} from 'node:fs';
import process from 'node:process';
import {{ createServer, IncomingMessage, ServerResponse }} from 'node:http';
import {{ Buffer }} from 'node:buffer';
import {{ TextDecoder }} from 'node:util';
import {{ __marshaFunctionOrder, __marshaSignatures }} from './{filename}';

type Parameter = {{
  name: string;
  type: string;
  optional: boolean;
  class?: boolean;
  fields?: Record<string, Parameter>;
  optionalFields?: string[];
  element?: Parameter;
}};
type Signature = {{ parameters: Parameter[] }};
type Options = {{
  func: string;
  forceJson?: boolean;
  forceText?: boolean;
  stdin?: boolean;
  infile?: string;
  outfile?: string;
  serve?: string;
}};
const names = [...__marshaFunctionOrder];
const signatures = __marshaSignatures as Record<string, Signature>;
const defaultFunction = names[names.length - 1];
const compactJson = (value: unknown): string => JSON.stringify(value) ?? 'null';
const messageOf = (error: unknown): string =>
  error instanceof Error ? error.message : String(error);

function argumentBounds(signature: Signature): {{ minimum: number; maximum: number }} {{
  const parameters = signature.parameters;
  let minimum = 0;
  for (let index = parameters.length - 1; index >= 0; index -= 1) {{
    if (!parameters[index].optional) {{
      minimum = index + 1;
      break;
    }}
  }}
  return {{ minimum, maximum: parameters.length }};
}}

function deserializeValue(
  value: unknown,
  parameter: Parameter,
  index: number,
  generated: Record<string, unknown>,
): unknown {{
  const alternatives = parameter.type.split('|').map((type) => type.trim());
  if (alternatives.length > 1) {{
    for (const type of alternatives) {{
      const isClassAlternative = parameter.class
        && typeof generated[type] === 'function';
      const narrowed = {{
        ...parameter,
        type,
        class: isClassAlternative,
      }};
      try {{
        return deserializeValue(value, narrowed, index, generated);
      }} catch {{
        // Try the next declared union alternative.
      }}
    }}
    throw new Error(`argument ${{index + 1}} must be ${{parameter.type}}`);
  }}

  const expected = parameter.type.toLowerCase().replace(/\\s+/g, '');
  const valid =
    expected === 'string' ? typeof value === 'string' :
    expected === 'number' ? typeof value === 'number' && Number.isFinite(value) :
    expected === 'boolean' ? typeof value === 'boolean' :
    expected === 'null' ? value === null :
    expected === 'array' || expected.endsWith('[]') ? Array.isArray(value) :
    expected === 'unknown' ? true :
    typeof value === 'object' && value !== null && !Array.isArray(value);
  if (!valid) throw new Error(`argument ${{index + 1}} must be ${{parameter.type}}`);

  let converted = value;
  if (Array.isArray(value) && parameter.element) {{
    converted = value.map((item) =>
      deserializeValue(item, parameter.element!, index, generated));
  }}
  if (parameter.fields && typeof value === 'object' && value !== null && !Array.isArray(value)) {{
    const record = value as Record<string, unknown>;
    const convertedRecord: Record<string, unknown> = {{ ...record }};
    const optionalFields = parameter.optionalFields ?? [];
    for (const [field, fieldParameter] of Object.entries(parameter.fields)) {{
      if (!(field in record)) {{
        if (optionalFields.includes(field) || fieldParameter.optional) continue;
        throw new Error(`argument ${{index + 1}} is missing field "${{field}}"`);
      }}
      convertedRecord[field] = deserializeValue(
        record[field], fieldParameter, index, generated);
    }}
    converted = convertedRecord;
  }}
  if (parameter.class) {{
    const classExport = generated[parameter.type];
    if (typeof classExport !== 'function') {{
      throw new Error(`class ${{parameter.type}} is unavailable`);
    }}
    const fromJSON = (classExport as unknown as {{
      fromJSON?: (input: unknown) => unknown;
    }}).fromJSON;
    if (typeof fromJSON !== 'function') {{
      throw new Error(`class ${{parameter.type}} must provide static fromJSON(value)`);
    }}
    converted = fromJSON.call(classExport, converted);
  }}
  return converted;
}}

function prepareArguments(
  name: string,
  values: unknown[],
  generated: Record<string, unknown>,
): unknown[] {{
  const signature = signatures[name];
  const {{ minimum, maximum }} = argumentBounds(signature);
  if (values.length < minimum || values.length > maximum) {{
    const message = minimum === maximum
      ? `expected ${{maximum}} arguments, got ${{values.length}}`
      : `expected between ${{minimum}} and ${{maximum}} arguments, got ${{values.length}}`;
    throw new Error(message);
  }}
  return values.map((value, index) =>
    deserializeValue(value, signature.parameters[index], index, generated));
}}

async function invoke(name: string, values: unknown[]): Promise<unknown> {{
  const generated = await import('./{filename}') as unknown as Record<string, unknown>;
  const args = prepareArguments(name, values, generated);
  const exported = generated[name];
  if (typeof exported !== 'function') throw new Error(`function ${{name}} is unavailable`);
  return await (exported as (...items: unknown[]) => unknown)(...args);
}}

function textOutput(value: unknown): string {{
  return typeof value === 'string' ? value : compactJson(value);
}}

function classifyPayload(payload: string, options: Options): {{
  values: unknown[];
  jsonInput: boolean;
}} {{
  const forceJson = Boolean(options.forceJson);
  const forceText = Boolean(options.forceText) && !forceJson;
  if (options.stdin || options.infile !== undefined) {{
    if (forceText) return {{ values: [payload], jsonInput: false }};
    try {{
      const value: unknown = JSON.parse(payload);
      return {{ values: [value], jsonInput: true }};
    }} catch (error) {{
      if (forceJson) throw new Error(`Invalid JSON input: ${{messageOf(error)}}`);
      return {{ values: [payload], jsonInput: false }};
    }}
  }}
  const rawArgs = (globalThis as typeof globalThis & {{ __marshaArgs?: string[] }}).__marshaArgs ?? [];
  if (forceText) return {{ values: rawArgs, jsonInput: false }};
  const values: unknown[] = [];
  let parsedAny = false;
  for (const argument of rawArgs) {{
    try {{
      values.push(JSON.parse(argument) as unknown);
      parsedAny = true;
    }} catch {{
      if (forceJson) throw new Error(`Invalid JSON input: ${{argument}}`);
      values.push(argument);
    }}
  }}
  return {{ values, jsonInput: forceJson || parsedAny }};
}}

function send(response: ServerResponse, status: number, contentType: string, body: string): void {{
  response.writeHead(status, {{ 'Content-Type': contentType }});
  response.end(body);
}}

function sendHttpError(
  response: ServerResponse,
  status: number,
  message: string,
  jsonRequest: boolean,
): void {{
  send(response, status, jsonRequest ? 'application/json; charset=utf-8' : 'text/plain; charset=utf-8',
    jsonRequest ? compactJson({{ error: message }}) : message);
}}

async function readBody(request: IncomingMessage): Promise<Buffer> {{
  const chunks: Buffer[] = [];
  for await (const chunk of request) {{
    chunks.push(Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk));
  }}
  return Buffer.concat(chunks);
}}

function isJsonRequest(request: IncomingMessage): boolean {{
  const contentType = request.headers['content-type'];
  const mediaType = (Array.isArray(contentType) ? contentType[0] : contentType ?? '')
    .split(';', 1)[0].trim().toLowerCase();
  return mediaType === 'application/json';
}}

function serve(port: number): void {{
  const server = createServer(async (request, response) => {{
    const jsonRequest = request.method === 'GET' || isJsonRequest(request);
    const pathname = new URL(request.url ?? '/', 'http://localhost').pathname;
    const name = pathname.startsWith('/') ? pathname.slice(1) : pathname;
    if (!names.includes(name)) {{
      sendHttpError(response, 404, `${{pathname}} does not exist`, jsonRequest);
      return;
    }}
    const signature = signatures[name];
    if (request.method === 'GET') {{
      if (signature.parameters.length !== 0) {{
        sendHttpError(response, 400, `${{pathname}} is not a GET path`, true);
        return;
      }}
      try {{
        send(response, 200, 'application/json; charset=utf-8', compactJson(await invoke(name, [])));
      }} catch (error) {{
        sendHttpError(response, 400, messageOf(error), true);
      }}
      return;
    }}
    if (request.method !== 'POST') {{
      sendHttpError(response, 404, `${{pathname}} does not exist`, jsonRequest);
      return;
    }}

    let body: Buffer;
    try {{
      body = await readBody(request);
    }} catch (error) {{
      sendHttpError(response, 400, messageOf(error), jsonRequest);
      return;
    }}
    let payload: string;
    try {{
      payload = new TextDecoder('utf-8', {{ fatal: true }}).decode(body);
    }} catch {{
      if (jsonRequest) {{
        sendHttpError(response, 400, 'Invalid JSON provided', true);
      }} else {{
        sendHttpError(response, 400,
          `Invalid UTF-8 request body (base64: ${{body.toString('base64')}})`, false);
      }}
      return;
    }}

    let values: unknown[];
    if (jsonRequest) {{
      try {{
        const value: unknown = JSON.parse(payload);
        values = Array.isArray(value) ? value : [value];
      }} catch {{
        sendHttpError(response, 400, 'Invalid JSON provided', true);
        return;
      }}
    }} else {{
      values = [payload];
    }}
    try {{
      const output = await invoke(name, values);
      send(response, 200,
        jsonRequest ? 'application/json; charset=utf-8' : 'text/plain; charset=utf-8',
        jsonRequest ? compactJson(output) : textOutput(output));
    }} catch (error) {{
      sendHttpError(response, 400, messageOf(error), jsonRequest);
    }}
  }});
  server.listen(port);
}}

async function runCli(params: string[], options: Options): Promise<void> {{
  try {{
    if (options.serve !== undefined) {{
      serve(Number(options.serve));
      return;
    }}
    let payload: string | undefined;
    if (options.stdin) {{
      const chunks: Buffer[] = [];
      for await (const chunk of process.stdin) chunks.push(Buffer.from(chunk));
      payload = Buffer.concat(chunks).toString('utf8');
    }} else if (options.infile !== undefined) {{
      payload = readFileSync(options.infile, 'utf8');
    }}
    (globalThis as typeof globalThis & {{ __marshaArgs?: string[] }}).__marshaArgs = params;
    const input = classifyPayload(payload ?? '', options);
    const asJson = Boolean(options.forceJson)
      || (!options.forceText && input.jsonInput);
    const result = await invoke(options.func, input.values);
    const output = asJson ? compactJson(result) : textOutput(result);
    if (options.outfile !== undefined) writeFileSync(options.outfile, output, 'utf8');
    else process.stdout.write(output);
  }} catch (error) {{
    process.stderr.write(`error: ${{messageOf(error)}}\\n`);
    process.exitCode = 1;
  }}
}}

async function main(): Promise<void> {{
  const serveArgs = process.argv.slice(2);
  const terminatorIndex = serveArgs.indexOf('--');
  const optionArgs = terminatorIndex < 0 ? serveArgs : serveArgs.slice(0, terminatorIndex);
  const serveIndex = optionArgs.findIndex((arg) =>
    arg === '-s' || arg === '--serve' || arg.startsWith('--serve=')
      || (arg.startsWith('-s') && arg.length > 2));
  const serveOption = serveIndex >= 0 ? serveArgs[serveIndex] : undefined;
  const attachedServeValue = serveOption?.startsWith('--serve=')
    ? serveOption.slice('--serve='.length)
    : serveOption?.startsWith('-s') && serveOption !== '-s'
      ? serveOption.slice(2)
      : undefined;
  const serveValue = attachedServeValue ?? serveArgs[serveIndex + 1] ?? '';
  const parseArgs = serveIndex >= 0
    ? [...process.argv.slice(0, 2), '--serve', serveValue]
    : process.argv;
  const program = new Command();
  program
    .name('{filename}')
    .description('Marsha-generated TypeScript CLI options')
    .addOption(new Option('-c, --func <function>', 'Specifies the function to call')
      .choices(names)
      .default(defaultFunction))
    .option('-j, --force-json', 'Forces arguments, files, or stdin to be parsed as JSON')
    .option('-t, --force-text', 'Forces arguments, files, or stdin to be parsed as raw text')
    .option('-i, --stdin', 'Ignores CLI parameters in favor of stdin')
    .option('-f, --infile <file>', 'Reads one input payload from the specified file')
    .option('-o, --outfile <file>', 'Writes the result to a file instead of stdout')
    .option('-s, --serve <port>', 'Starts the HTTP server; other options are ignored')
    .argument('[params...]', 'Arguments to the generated function')
    .action(async (params: string[]) => {{
      await runCli(params ?? [], program.opts<Options>());
    }});
  await program.parseAsync(parseArgs);
}}

void main().catch((error: unknown) => {{
  process.stderr.write(`error: ${{messageOf(error)}}\\n`);
  process.exitCode = 1;
}});
"""


def _package_json(filename: str, test_name: str, target_version: str) -> str:
    package_name = re.sub(r"[^a-z0-9._-]+", "-", filename.lower()).strip("-")
    if not package_name:
        package_name = "marsha-generated"
    test_js = test_name.removesuffix(".ts") + ".js"
    data = {
        "name": package_name,
        "version": "0.1.0",
        "private": True,
        "type": "commonjs",
        "bin": {package_name: "dist/cli.js"},
        "scripts": {
            "build": "tsc -p tsconfig.json",
            "test": f"npm run build && node --test dist/{test_js}",
            "start": "npm run build && node dist/cli.js",
            "format": "oxfmt --write *.ts",
            "lint": "oxlint *.ts",
        },
        "dependencies": {"commander": "*"},
        "devDependencies": {
            "@types/node": "*",
            "oxfmt": "*",
            "oxlint": "*",
            "typescript": target_version,
        },
    }
    return json.dumps(data, indent=2) + "\n"


class TypeScriptBackend(LanguageBackend):
    """Generate and verify a self-contained npm/TypeScript project."""

    id = "typescript"
    aliases = ("ts",)
    code_fence_lang = "ts"

    def __init__(self, target_version: str | None = None) -> None:
        self._toolchain: str | None = None
        self._compiler_version: tuple[int, int, int] | None = None
        if target_version is None:
            try:
                self.target_version = self.resolve_target_version(None)
            except Exception:
                # Keep the backend registry importable without a local toolchain;
                # compile setup reports this through toolchain_ok().
                self.target_version = ""
        else:
            self.target_version = self.resolve_target_version(target_version)

    def _compiler(self) -> tuple[str, tuple[int, int, int]]:
        if self._toolchain is not None and self._compiler_version is not None:
            return self._toolchain, self._compiler_version
        executable = shutil.which("tsc")
        if executable is None:
            raise Exception("TypeScript compiler not found")
        try:
            result = subprocess.run(
                [executable, "--version"],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
        except Exception as exc:
            raise Exception(
                f"Could not query TypeScript compiler: {exc}") from exc
        match = re.fullmatch(
            r"\s*Version\s+(\d+)\.(\d+)\.(\d+)\s*", result.stdout)
        if result.returncode != 0 or match is None:
            raise Exception(
                "Could not determine installed TypeScript compiler version")
        component_list = [int(part) for part in match.groups()]
        version = (component_list[0], component_list[1], component_list[2])
        self._toolchain = executable
        self._compiler_version = version
        return executable, version

    def resolve_target_version(self, requested: str | None) -> str:
        if requested is not None and not re.fullmatch(
            r"(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)", requested
        ):
            raise Exception(
                f"Invalid target version: {requested!r} (expected a stable TypeScript version, e.g. 5.6.3)"
            )
        try:
            _compiler, installed = self._compiler()
        except Exception as exc:
            if requested is not None:
                raise Exception(
                    f"TypeScript toolchain unavailable: {exc}") from exc
            raise
        installed_text = ".".join(str(part) for part in installed)
        if requested is None:
            return installed_text
        requested_parts = tuple(int(part) for part in requested.split("."))
        if requested_parts[:2] != installed[:2]:
            raise Exception(
                f"Invalid target version: {requested!r} (major and minor must match installed TypeScript {installed_text})"
            )
        if requested_parts[2] > installed[2]:
            raise Exception(
                f"TypeScript toolchain unavailable: requested {requested}, installed {installed_text}"
            )
        return requested

    def source_name(self, fn: str) -> str:
        return f"{fn}.ts"

    def test_name(self, fn: str) -> str:
        return f"{fn}.test.ts"

    def manifest_name(self) -> str:
        return "package.json"

    def artifact_contract(self, fn: str) -> list[tuple[str, str]]:
        return [
            ("source", self.source_name(fn)),
            ("test", self.test_name(fn)),
            ("manifest", self.manifest_name()),
            ("project", "tsconfig.json"),
            ("cli", "cli.ts"),
        ]

    def oracle_prompt(self, meta: MarshaMeta) -> str:
        return f"""You are a senior TypeScript engineer writing the oracle test suite for the assignment.
The assignment is authoritative; tests must correspond only to stated behavior and examples.
Use Node's built-in `node:test` and `node:assert/strict`; do not add dependencies merely for testing.
The generated implementation module is `{meta.filename}.ts`; import its exported functions and types.
Write `{meta.filename}.test.ts` as a single TypeScript test file. Include all needed imports.
{void_note(meta)}
Return only a markdown artifact with the exact first header and one `ts` code fence:
# {meta.filename}.test.ts
```ts
<tests>
```
"""

    def impl_prompt(self, meta: MarshaMeta) -> str:
        return f"""You are a senior TypeScript engineer implementing the Marsha assignment for TypeScript {self.target_version}.
Produce idiomatic, complete TypeScript; do not translate another language's source mechanically.
The implementation file must be exactly `{meta.filename}.ts`, exporting every required function and type.
Convert passive Marsha record definitions into TypeScript `interface`s. Use `class`es when the assignment requires controlled mutation or encapsulated state.
Keep types and functions needed by the assignment together in this implementation file. Add JSDoc descriptions where helpful.
Export `__marshaFunctionOrder` as an array listing every function, in source order.
Export `__marshaSignatures` as a record keyed by function name. Each entry has `parameters`, an array of objects `{{ name: string, type: string, optional: boolean, class?: boolean, fields?: Record<string, Parameter>, optionalFields?: string[], element?: Parameter }}` in declaration order. Use `string`, `number`, `boolean`, `null`, `array`, or `unknown` for primitive types, and use the exact named interface or class for records. For each record parameter, `fields` maps every property to its own parameter descriptor, `optionalFields` lists optional property names, and each nested record descriptor includes its own `fields`. For arrays, set `element` to the element descriptor, recursively for nested arrays or record elements. Mark every class-typed descriptor with `class: true`, including nested fields and array elements; every such exported class must provide `static fromJSON(value): Class` to validate and materialize its JSON shape. Mark parameter optional only for a declared default or TypeScript optional parameter; optional parameters must be trailing.
The CLI uses these descriptors to deserialize JSON into declared parameter types, reject incompatible values, and validate argument counts.
The oracle test suite already exists in `{meta.filename}.test.ts`; the assignment is authoritative if a test conflicts with it.
Return only a markdown document containing the implementation artifact:
# {meta.filename}.ts
```ts
<implementation and exported metadata>
```
"""

    def diagnose_prompt(self) -> str:
        return """You are debugging a TypeScript project. The assignment is authoritative, except when a test asserts behavior the assignment does not require. Determine whether the implementation or test is at fault. Respond with only {"fault":"implementation","reason":"..."} or {"fault":"test","reason":"..."}.
"""

    def fix_impl_prompt(self, meta: MarshaMeta) -> str:
        return f"""Fix only the TypeScript implementation `{meta.filename}.ts`; the oracle must not be changed.
Honor the assignment, use idiomatic TypeScript, and keep `__marshaFunctionOrder` and `__marshaSignatures` accurate for the exported functions and their argument types/defaults.
Return only a markdown document with the exact artifact header and one `ts` code fence.
"""

    def correct_test_prompt(self, meta: MarshaMeta) -> str:
        return f"""Correct only the TypeScript oracle `{meta.filename}.test.ts` when its assertions contradict the Marsha assignment. The assignment is authoritative. Do not change the implementation. Return only a markdown artifact with the exact filename header and a single `ts` code fence.
"""

    def lint_fix_prompt(self, filename: str) -> str:
        return f"""Fix the Oxlint findings in the TypeScript file `{filename}` without changing its required behavior or public interfaces. Return only the corrected file as one markdown artifact with the exact filename header and a `ts` code fence.
"""

    def compose(self, impl: str, oracle: str) -> dict[str, str]:
        files = dict(_sections(impl))
        files.update(_sections(oracle))
        source_files = [
            name
            for name in files
            if name.endswith(".ts")
            and not name.endswith(".test.ts")
            and name != "cli.ts"
        ]
        if source_files:
            source_name = source_files[0]
            source_stem = source_name.removesuffix(".ts")
            test_name = self.test_name(source_stem)
            files["cli.ts"] = _generated_cli(source_stem)
            files["package.json"] = _package_json(
                source_stem, test_name, self.target_version
            )
            files["tsconfig.json"] = (
                json.dumps(
                    {
                        "compilerOptions": {
                            "target": "ES2022",
                            "module": "CommonJS",
                            "moduleResolution": "Node",
                            "strict": True,
                            "esModuleInterop": True,
                            "forceConsistentCasingInFileNames": True,
                            "skipLibCheck": True,
                            "rootDir": ".",
                            "outDir": "dist",
                            "types": ["node"],
                        },
                        "include": ["*.ts"],
                        "exclude": ["node_modules", "dist"],
                    },
                    indent=2,
                )
                + "\n"
            )
        return files

    @staticmethod
    def source_name_from_impl(impl: str) -> str:
        sections = _sections(impl)
        return sections[0][0] if sections else ""

    def validate_markdown(self, doc: str, kind: str, name: str) -> bool:
        if kind == "impl":
            sections = _sections(doc)
            return len(sections) == 1 and sections[0][0].strip() == self.source_name(
                name
            )
        if kind == "oracle":
            return _single_artifact(doc, self.test_name(name))
        if kind == "unit":
            return _single_artifact(doc, name)
        return False

    def format_files(self, paths: list[str]) -> None:
        sources = [
            path
            for path in paths
            if path.endswith((".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs"))
        ]
        if not sources:
            return
        cwd = os.path.dirname(os.path.abspath(sources[0])) or "."
        _ensure_project_tool("oxfmt", cwd)
        result = subprocess.run(
            [
                "npx",
                "--no-install",
                "oxfmt",
                "--write",
                *[os.path.abspath(path) for path in sources],
            ],
            cwd=cwd,
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode != 0:
            raise Exception(f"Oxfmt failed: {result.stdout}{result.stderr}")

    def lint_files(self, paths: list[str]) -> dict[str, list[str]]:
        findings: dict[str, list[str]] = {path: [] for path in paths}
        sources = [
            path
            for path in paths
            if path.endswith((".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs"))
        ]
        if not sources:
            return findings
        cwd = os.path.dirname(os.path.abspath(sources[0])) or "."
        _ensure_project_tool("oxlint", cwd)
        result = subprocess.run(
            [
                "npx",
                "--no-install",
                "oxlint",
                *[os.path.abspath(path) for path in sources],
            ],
            cwd=cwd,
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode != 0:
            messages = [
                line
                for line in (result.stdout + result.stderr).splitlines()
                if line.strip()
            ]
            for path in sources:
                findings[path].extend(messages)
        return findings

    async def run_tests(
        self,
        code_file: str,
        test_file: str,
        manifest: str | None,
        debug: bool = False,
    ) -> tuple[bool | None, str]:
        node = shutil.which("node")
        npm = shutil.which("npm")
        cwd = os.path.dirname(os.path.abspath(code_file))
        if node is None or npm is None or not self.toolchain_ok():
            return (
                None,
                "Could not run TypeScript tests: node, npm, or tsc is unavailable.",
            )
        with tempfile.TemporaryDirectory(prefix="marsha-node-test-") as probe_dir:
            probe_file = os.path.join(probe_dir, "node-test-probe.test.mjs")
            try:
                with open(probe_file, "w", encoding="utf-8") as probe:
                    probe.write(
                        "import { test } from 'node:test';\n"
                        "test('node:test runner is available', () => {});\n"
                    )
            except OSError as error:
                return None, f"Could not probe TypeScript test runner: {error}"
            runner_code, _runner_out, runner_err = await _run_process(
                [node, "--test", probe_file], probe_dir, timeout=10
            )
            if runner_code is None or runner_code != 0:
                return None, (
                    "Could not run TypeScript tests: installed Node.js does not support "
                    "`node --test`."
                    + (f"\n{runner_err}" if runner_err else "")
                )
        install_code, install_out, install_err = await _run_process(
            [npm, "install", "--no-audit", "--no-fund"], cwd, timeout=300
        )
        if install_code is None or install_code != 0:
            return None, (
                "Could not install generated-project dependencies:\n"
                + install_out
                + install_err
            )
        test_code, test_out, test_err = await _run_process(
            [npm, "test"], cwd, timeout=300
        )
        if test_code is None:
            return None, f"Could not run TypeScript test suite: {test_err}"
        return test_code == 0, test_out + test_err

    def make_executable(self, path: str) -> None:
        # The project artifact already includes cli.ts; unlike Python, no source
        # post-processing is required.
        return

    def persona_guidance(self) -> str:
        return (
            "This project targets TypeScript. Prefer strict, idiomatic TypeScript; "
            "use interfaces for passive record shapes and classes for encapsulated "
            "state or controlled mutation. The generated npm project uses Commander, "
            "Node built-ins, Oxfmt, and Oxlint."
        )

    def toolchain(self) -> str:
        executable, _version = self._compiler()
        return executable

    def toolchain_ok(self) -> bool:
        try:
            self._compiler()
            return shutil.which("node") is not None and shutil.which("npm") is not None
        except Exception:
            return False

    def tool_commands(self, ctx: ToolContext) -> dict[str, ToolCommand]:
        commands = super().tool_commands(ctx)
        commands["search-dependencies"] = ToolCommand(
            "search-dependencies",
            CATEGORY_REGISTRY,
            '$ search-dependencies "query"',
            "search npm packages for a dependency",
            lambda args, _ctx=ctx: _npm_registry_search(args),
        )
        commands["dependency-docs"] = ToolCommand(
            "dependency-docs",
            CATEGORY_REGISTRY,
            "$ dependency-docs <package> [version]",
            "fetch npm package metadata and README documentation",
            lambda args, _ctx=ctx: _npm_package_docs(args),
        )
        commands["list-dependencies"] = ToolCommand(
            "list-dependencies",
            CATEGORY_INSTALLED_ENV,
            "$ list-dependencies",
            "list packages installed in the candidate npm project",
            lambda args, _ctx=ctx: _npm_list(args, _ctx),
        )
        commands["show-dependency"] = ToolCommand(
            "show-dependency",
            CATEGORY_INSTALLED_ENV,
            "$ show-dependency <package>",
            "show an installed npm package version and metadata",
            lambda args, _ctx=ctx: _npm_show_dependency(args, _ctx),
        )
        commands["list-symbols"] = ToolCommand(
            "list-symbols",
            CATEGORY_INSTALLED_ENV,
            "$ list-symbols <module>",
            "list the exported symbols of a module in the candidate npm project",
            lambda args, _ctx=ctx: _npm_symbols(args, _ctx),
        )
        commands["show-symbol"] = ToolCommand(
            "show-symbol",
            CATEGORY_INSTALLED_ENV,
            "$ show-symbol <module> <symbol>",
            "show an exported module symbol in the candidate npm project",
            lambda args, _ctx=ctx: _npm_symbol(args, _ctx),
        )
        return commands

    def installed_env_usable(self, ctx: ToolContext) -> bool:
        return (
            bool(ctx.workdir)
            and shutil.which("node") is not None
            and os.path.isdir(os.path.join(ctx.workdir or "", "node_modules"))
        )
