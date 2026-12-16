"""Deterministic TypeScript CLI and HTTP runtime for generated projects."""

from __future__ import annotations

import json


def render_typescript_runtime(module_name: str) -> str:
    """Render the checked-in CLI/server around a typed generated adapter registry."""
    module = json.dumps(f"./{module_name}.js")
    return f"""import {{ Command, Option }} from 'commander';
import {{ createServer, type IncomingMessage, type ServerResponse }} from 'node:http';
import {{ readFileSync, writeFileSync }} from 'node:fs';
import {{ fileURLToPath }} from 'node:url';
import {{ resolve }} from 'node:path';
import {{ __marsha_functions }} from {module};

export interface MarshaParameter {{
  readonly name: string;
  readonly type: string;
  readonly optional: boolean;
}}

export interface MarshaFunction {{
  readonly parameters: readonly MarshaParameter[];
  readonly parseArgument: (index: number, value: unknown, raw: boolean) => unknown;
  readonly invoke: (args: readonly unknown[]) => unknown | Promise<unknown>;
}}

interface Input {{
  readonly value: unknown;
  readonly raw: boolean;
}}
type AdapterMap = Record<string, MarshaFunction>;

function adapterMap(): AdapterMap {{
  return __marsha_functions;
}}

function requiredCount(adapter: MarshaFunction): number {{
  let required = adapter.parameters.length;
  while (required > 0 && adapter.parameters[required - 1].optional) required -= 1;
  return required;
}}

function validateCount(adapter: MarshaFunction, count: number): void {{
  const maximum = adapter.parameters.length;
  const minimum = requiredCount(adapter);
  if (count > maximum || count < minimum) {{
    const expected = minimum === maximum
      ? `expected ${{maximum}} arguments, got ${{count}}`
      : `expected between ${{minimum}} and ${{maximum}} arguments, got ${{count}}`;
    throw new Error(expected);
  }}
}}

function jsonValue(text: string): unknown {{
  try {{
    return JSON.parse(text) as unknown;
  }} catch {{
    throw new Error('Invalid JSON provided');
  }}
}}

function parsePositionals(
  values: readonly string[],
  forceJson: boolean,
  forceText: boolean,
): {{ inputs: Input[]; anyJson: boolean }} {{
  let anyJson = false;
  const inputs = values.map((text) => {{
    if (forceText) return {{ value: text, raw: true }};
    try {{
      const value = JSON.parse(text) as unknown;
      anyJson = true;
      return {{ value, raw: false }};
    }} catch {{
      if (forceJson) throw new Error('Invalid JSON provided');
      return {{ value: text, raw: true }};
    }}
  }});
  return {{ inputs, anyJson }};
}}

function parseStream(
  text: string,
  forceJson: boolean,
  forceText: boolean,
): {{ inputs: Input[]; json: boolean }} {{
  if (forceText) return {{ inputs: [{{ value: text, raw: true }}], json: false }};
  try {{
    const parsed = JSON.parse(text) as unknown;
    return {{ inputs: [{{ value: parsed, raw: false }}], json: true }};
  }} catch {{
    if (forceJson) throw new Error('Invalid JSON provided');
    return {{ inputs: [{{ value: text, raw: true }}], json: false }};
  }}
}}

function coerceInputs(adapter: MarshaFunction, inputs: readonly Input[]): unknown[] {{
  validateCount(adapter, inputs.length);
  return inputs.map((input, index) => {{
    try {{
      return adapter.parseArgument(index, input.value, input.raw);
    }} catch (error) {{
      throw new Error(error instanceof Error ? error.message : String(error));
    }}
  }});
}}

async function invoke(adapter: MarshaFunction, inputs: readonly Input[]): Promise<unknown> {{
  const parsed = coerceInputs(adapter, inputs);
  try {{
    return await adapter.invoke(parsed);
  }} catch (error) {{
    throw new Error(error instanceof Error ? error.message : String(error));
  }}
}}

function compactJson(value: unknown): string {{
  return JSON.stringify(value) ?? 'null';
}}

function textResult(value: unknown): string {{
  return typeof value === 'string' ? value : compactJson(value);
}}

function send(
  response: ServerResponse,
  status: number,
  contentType: string,
  body: string,
): void {{
  response.writeHead(status, {{ 'content-type': contentType }});
  response.end(body);
}}

function sendJsonError(response: ServerResponse, status: number, message: string): void {{
  send(response, status, 'application/json; charset=utf-8', compactJson({{ error: message }}));
}}

async function readRequest(request: IncomingMessage): Promise<Buffer> {{
  const chunks: Buffer[] = [];
  for await (const chunk of request) {{
    chunks.push(Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk));
  }}
  return Buffer.concat(chunks);
}}

function isJsonRequest(request: IncomingMessage): boolean {{
  const contentType = String(request.headers['content-type'] ?? '');
  return contentType.split(';', 1)[0].trim().toLowerCase() === 'application/json';
}}

async function handleHttp(request: IncomingMessage, response: ServerResponse): Promise<void> {{
  const pathname = new URL(request.url ?? '/', 'http://localhost').pathname;
  const name = pathname.startsWith('/') ? pathname.slice(1) : pathname;
  const adapters = adapterMap();
  const adapter = Object.prototype.hasOwnProperty.call(adapters, name)
    ? adapters[name]
    : undefined;
  const method = request.method ?? '';
  const isJson = isJsonRequest(request);

  if (!adapter || (method !== 'GET' && method !== 'POST')) {{
    const message = 'Not found';
    if (method === 'POST' && !isJson) {{
      send(response, 404, 'text/plain; charset=utf-8', message);
    }} else {{
      sendJsonError(response, 404, message);
    }}
    return;
  }}

  if (method === 'GET') {{
    if (adapter.parameters.length !== 0) {{
      sendJsonError(response, 400, 'GET requires a zero-argument function');
      return;
    }}
    try {{
      const result = await invoke(adapter, []);
      send(response, 200, 'application/json; charset=utf-8', compactJson(result));
    }} catch (error) {{
      sendJsonError(response, 400, error instanceof Error ? error.message : String(error));
    }}
    return;
  }}

  let body: Buffer;
  try {{
    body = await readRequest(request);
  }} catch (error) {{
    const message = error instanceof Error ? error.message : String(error);
    if (isJson) sendJsonError(response, 400, message);
    else send(response, 400, 'text/plain; charset=utf-8', message);
    return;
  }}

  let inputs: Input[];
  if (isJson) {{
    let text: string;
    try {{
      text = new TextDecoder('utf-8', {{ fatal: true, ignoreBOM: true }}).decode(body);
    }} catch {{
      sendJsonError(response, 400, 'Invalid JSON provided');
      return;
    }}
    try {{
      const payload = jsonValue(text);
      const values = Array.isArray(payload) ? payload : [payload];
      inputs = values.map((value: unknown) => ({{ value, raw: false }}));
    }} catch (error) {{
      sendJsonError(response, 400, error instanceof Error ? error.message : String(error));
      return;
    }}
  }} else {{
    let text: string;
    try {{
      text = new TextDecoder('utf-8', {{ fatal: true, ignoreBOM: true }}).decode(body);
    }} catch {{
      const encoded = body.toString('base64');
      send(response, 400, 'text/plain; charset=utf-8',
        `Invalid UTF-8 request body (base64: ${{encoded}})`);
      return;
    }}
    inputs = [{{ value: text, raw: true }}];
  }}

  try {{
    const result = await invoke(adapter, inputs);
    if (isJson) send(response, 200, 'application/json; charset=utf-8', compactJson(result));
    else send(response, 200, 'text/plain; charset=utf-8', textResult(result));
  }} catch (error) {{
    const message = error instanceof Error ? error.message : String(error);
    if (isJson) sendJsonError(response, 400, message);
    else send(response, 400, 'text/plain; charset=utf-8', message);
  }}
}}

function startServer(port: string): void {{
  const server = createServer((request, response) => {{
    void handleHttp(request, response).catch((error: unknown) => {{
      const message = error instanceof Error ? error.message : String(error);
      if (!response.headersSent) sendJsonError(response, 400, message);
      else response.end();
    }});
  }});
  server.listen(Number(port));
}}


export async function runCli(argv: readonly string[] = process.argv): Promise<void> {{
  const adapters = adapterMap();
  const names = Object.keys(adapters);
  const funcOption = new Option('-c, --func <name>', 'function to call')
    .default(names[names.length - 1]);
  const command = new Command()
    .allowExcessArguments(false)
    .addOption(funcOption)
    .option('-j, --force-json', 'parse input and emit JSON')
    .option('-t, --force-text', 'treat input as text and emit text')
    .option('-i, --stdin', 'read input from stdin')
    .option('-f, --infile <path>', 'read input from a file')
    .option('-o, --outfile <path>', 'write output to a file')
    .option('-s, --serve <port>', 'serve HTTP requests on a port')
    .argument('[params...]');
  command.parse(argv);
  const options = command.opts<{{
    func: string;
    forceJson?: boolean;
    forceText?: boolean;
    stdin?: boolean;
    infile?: string;
    outfile?: string;
    serve?: string;
  }}>();
  if (options.serve !== undefined) {{
    startServer(options.serve);
    return;
  }}
  if (!names.includes(options.func)) {{
    command.error(
      `option '${{funcOption.flags}}' argument '${{options.func}}' is invalid. ` +
        `Allowed choices are ${{names.join(', ')}}.`,
    );
  }}

  try {{
    const selected = adapters[options.func];
    if (!selected) throw new Error(`unknown function: ${{options.func}}`);
    let jsonOutput = false;
    let inputs: Input[] = [];
    const forceJson = Boolean(options.forceJson);
    const forceText = Boolean(options.forceText) && !forceJson;
    if (options.stdin) {{
      const parsed = parseStream(readFileSync(0, 'utf8'), forceJson, forceText);
      inputs = parsed.inputs;
      jsonOutput = forceJson || (!forceText && parsed.json);
    }} else if (options.infile !== undefined) {{
      const parsed = parseStream(
        readFileSync(options.infile, 'utf8'), forceJson, forceText,
      );
      inputs = parsed.inputs;
      jsonOutput = forceJson || (!forceText && parsed.json);
    }} else {{
      const parsed = parsePositionals(command.args, forceJson, forceText);
      inputs = parsed.inputs;
      jsonOutput = forceJson || (!forceText && parsed.anyJson);
    }}

    const result = await invoke(selected, inputs);
    const output = jsonOutput ? compactJson(result) : textResult(result);
    if (options.outfile !== undefined) writeFileSync(options.outfile, output, 'utf8');
    else process.stdout.write(output);
  }} catch (error) {{
    const message = error instanceof Error ? error.message : String(error);
    process.stderr.write(`error: ${{message}}\\n`);
    process.exitCode = 1;
  }}
}}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {{
  void runCli();
}}
"""
