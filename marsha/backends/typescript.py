"""TypeScript backend for generated npm projects."""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import subprocess
import urllib.parse
from pathlib import Path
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
from marsha.backends.typescript_runtime import render_typescript_runtime
from marsha.utils import create_subprocess_exec, run_subprocess


def _sections(markdown: str) -> list[tuple[str, str]]:
    ast = ast_renderer.get_ast(Document(markdown))
    sections: list[tuple[str, str]] = []
    name = ''
    for section in ast['children']:
        if section['type'] == 'Heading':
            name = ''.join(
                child.get('content', '') for child in section.get('children', []))
        elif section['type'] == 'CodeFence' and section.get('children'):
            content = section['children'][0].get('content') or ''
            if name and content:
                sections.append((name.strip(), content))
    return sections


def _version_tuple(value: str) -> tuple[int, int, int] | None:
    match = re.fullmatch(r'(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)', value)
    if match is None:
        return None
    values = tuple(int(part) for part in match.groups())
    return (values[0], values[1], values[2])


async def search_dependencies(args: list[str], _ctx: ToolContext) -> str:
    query = ' '.join(args).strip()
    if not query:
        return 'error: search-dependencies needs a query'
    try:
        _, _, body = await http_get(
            'https://registry.npmjs.org/-/v1/search?text='
            + urllib.parse.quote_plus(query))
        data = json.loads(body.decode('utf-8', 'replace'))
        objects = data.get('objects', []) if isinstance(data, dict) else []
        results = [
            item.get('package', {}) for item in objects
            if isinstance(item, dict) and isinstance(item.get('package'), dict)
        ]
    except Exception as exc:
        return f'error: npm registry search failed: {exc}'
    if not results:
        return 'error: no matching packages found on npm'
    lines = [f'Packages matching "{query}" (from npm):']
    for package in results[:SEARCH_RESULT_COUNT]:
        name = str(package.get('name', ''))
        version = str(package.get('version', ''))
        description = str(package.get('description', ''))
        if name:
            lines.append(f'- {name}@{version}')
            if description:
                lines.append(f'    {description[:SNIPPET_CHAR_LIMIT]}')
    return truncate('\n'.join(lines))


async def dependency_docs(args: list[str], _ctx: ToolContext) -> str:
    if not args or not args[0].strip():
        return 'error: dependency-docs needs a package name'
    name = args[0].strip()
    try:
        _, _, body = await http_get(
            f'https://registry.npmjs.org/{name.replace("/", "%2f")}')
        data = json.loads(body.decode('utf-8', 'replace'))
    except Exception as exc:
        return f'error: could not fetch npm metadata for {name}: {exc}'
    if not isinstance(data, dict):
        return f'error: invalid npm metadata for {name}'
    latest = data.get('dist-tags', {}).get('latest', '')
    version = data.get('versions', {}).get(latest, {}) if latest else {}
    if not isinstance(version, dict):
        version = {}
    lines = [f'Package: {data.get("name", name)} {latest}'.strip()]
    if version.get('description'):
        lines.append(f'Description: {version["description"]}')
    if version.get('homepage'):
        lines.append(f'Homepage: {version["homepage"]}')
    if version.get('repository'):
        repository = version['repository']
        if isinstance(repository, dict) and repository.get('url'):
            lines.append(f'Repository: {repository["url"]}')
    readme = data.get('readme')
    if isinstance(readme, str) and readme:
        lines.extend(['README extract:', truncate(readme, RESULT_CHAR_LIMIT - 500)])
    return truncate('\n'.join(lines))


def _project_dir(ctx: ToolContext) -> str | None:
    return ctx.workdir if ctx.workdir and os.path.isdir(ctx.workdir) else None


def _read_package(project: str) -> dict[str, Any] | None:
    try:
        value = json.loads(Path(project, 'package.json').read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


async def _run_node(project: str, script: str, *args: str) -> tuple[str | None, str]:
    try:
        process = await create_subprocess_exec(
            'node', '-e', script, *args,
            cwd=project, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
        out, err = await run_subprocess(process, timeout=30)
        if process.returncode != 0:
            return None, err.strip() or out.strip()
        return out.strip(), ''
    except Exception as exc:
        return None, str(exc)


async def list_dependencies(args: list[str], ctx: ToolContext) -> str:
    del args
    project = _project_dir(ctx)
    if project is None:
        return 'error: no TypeScript project is available'
    package = _read_package(project)
    if package is None:
        return 'error: could not read project package.json'
    deps: dict[str, str] = {}
    for field in ('dependencies', 'devDependencies'):
        values = package.get(field, {})
        if isinstance(values, dict):
            deps.update({str(k): str(v) for k, v in values.items()})
    return '\n'.join(f'{name}@{version}' for name, version in sorted(deps.items())) or \
        '(no dependencies declared)'


async def show_dependency(args: list[str], ctx: ToolContext) -> str:
    if not args:
        return 'error: show-dependency needs a package name'
    project = _project_dir(ctx)
    if project is None:
        return 'error: no TypeScript project is available'
    name = args[0]
    path = Path(project, 'node_modules', *name.split('/'), 'package.json')
    try:
        package = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError):
        return f'error: {name} is not installed in the candidate project'
    lines = [f'Package: {package.get("name", name)} {package.get("version", "")}'.strip()]
    if package.get('description'):
        lines.append(f'Description: {package["description"]}')
    if package.get('homepage'):
        lines.append(f'Homepage: {package["homepage"]}')
    return '\n'.join(lines)


async def list_symbols(args: list[str], ctx: ToolContext) -> str:
    if not args:
        return 'error: list-symbols needs a module name'
    project = _project_dir(ctx)
    if project is None:
        return 'error: no TypeScript project is available'
    script = (
        "import(process.argv[1]).then(m => "
        "console.log(Object.keys(m).sort().join('\\n')))"
    )
    out, err = await _run_node(project, script, args[0])
    return out if out is not None else f'error: could not list exports: {err}'


async def show_symbol(args: list[str], ctx: ToolContext) -> str:
    if len(args) < 2:
        return 'error: show-symbol needs a module and an export name'
    project = _project_dir(ctx)
    if project is None:
        return 'error: no TypeScript project is available'
    script = (
        "import(process.argv[1]).then(m => { const v=m[process.argv[2]]; "
        "if (v === undefined) { console.error('export not found'); process.exit(1); } "
        "console.log(typeof v === 'function' ? v.toString() : JSON.stringify(v)); })"
    )
    out, err = await _run_node(project, script, args[0], args[1])
    return out if out is not None else f'error: could not show export: {err}'


class TypeScriptBackend(LanguageBackend):
    """Generates a TypeScript project compiled and tested by npm and Node."""

    id = 'typescript'
    aliases = ('ts',)
    code_fence_lang = 'ts'

    def __init__(self, target_version: str | None = None) -> None:
        self._toolchain = shutil.which('tsc')
        if target_version is not None and _version_tuple(target_version) is None:
            raise Exception(
                f'Invalid target version: {target_version!r} (expected stable X.Y.Z)')
        self.target_version = target_version or ''
        if target_version is None and self._toolchain is not None:
            try:
                self.target_version = self.resolve_target_version(None)
            except Exception:
                # Optional, broken toolchains must not prevent backend registration.
                self.target_version = ''

    @staticmethod
    def _installed_version() -> str:
        executable = shutil.which('tsc')
        if executable is None:
            raise Exception('TypeScript compiler not found')
        try:
            result = subprocess.run(
                [executable, '--version'], check=True, capture_output=True,
                text=True, timeout=10)
        except (OSError, subprocess.SubprocessError) as exc:
            raise Exception(f'Could not query TypeScript compiler version: {exc}') from exc
        match = re.search(r'(?<!\d)(\d+\.\d+\.\d+)(?!\d)', result.stdout)
        if match is None or _version_tuple(match.group(1)) is None:
            raise Exception('Could not parse installed TypeScript compiler version')
        return match.group(1)

    def resolve_target_version(self, requested: str | None) -> str:
        requested_version = _version_tuple(requested) if requested is not None else None
        if requested is not None and requested_version is None:
            raise Exception(
                f'Invalid target version: {requested!r} (expected stable X.Y.Z)')
        installed = self._installed_version()
        if requested is None:
            return installed
        assert requested_version is not None
        installed_version = _version_tuple(installed)
        assert installed_version is not None
        if requested_version[:2] != installed_version[:2]:
            raise Exception(
                f'Invalid target version: {requested!r} (installed TypeScript is {installed})')
        if requested_version[2] > installed_version[2]:
            raise Exception(
                f'Toolchain unavailable: TypeScript {requested} is newer than installed {installed}')
        return requested

    def tool_commands(self, ctx: ToolContext) -> dict[str, ToolCommand]:
        commands = super().tool_commands(ctx)
        commands['search-dependencies'] = ToolCommand(
            'search-dependencies', CATEGORY_REGISTRY,
            '$ search-dependencies "query"', 'search the npm package registry',
            lambda args, _ctx=ctx: search_dependencies(args, _ctx))
        commands['dependency-docs'] = ToolCommand(
            'dependency-docs', CATEGORY_REGISTRY,
            '$ dependency-docs <package>', 'show npm package metadata and README',
            lambda args, _ctx=ctx: dependency_docs(args, _ctx))
        commands['list-dependencies'] = ToolCommand(
            'list-dependencies', CATEGORY_INSTALLED_ENV, '$ list-dependencies',
            'list project dependencies declared in package.json',
            lambda args, _ctx=ctx: list_dependencies(args, _ctx))
        commands['show-dependency'] = ToolCommand(
            'show-dependency', CATEGORY_INSTALLED_ENV, '$ show-dependency <package>',
            'show an installed package’s metadata',
            lambda args, _ctx=ctx: show_dependency(args, _ctx))
        commands['list-symbols'] = ToolCommand(
            'list-symbols', CATEGORY_INSTALLED_ENV, '$ list-symbols <module>',
            'list runtime exports from a project module or dependency',
            lambda args, _ctx=ctx: list_symbols(args, _ctx))
        commands['show-symbol'] = ToolCommand(
            'show-symbol', CATEGORY_INSTALLED_ENV, '$ show-symbol <module> <symbol>',
            'show an exported runtime value or function',
            lambda args, _ctx=ctx: show_symbol(args, _ctx))
        return commands

    def installed_env_usable(self, ctx: ToolContext) -> bool:
        project = _project_dir(ctx)
        return bool(project and os.path.isdir(os.path.join(project, 'node_modules')))

    def project_root(self, fn: str) -> str:
        return os.path.join('generated', fn)

    def source_name(self, fn: str) -> str:
        return f'src/{fn}.ts'

    def test_name(self, fn: str) -> str:
        return f'src/{fn}.test.ts'

    def manifest_name(self) -> str:
        return 'package.json'

    def artifact_contract(self, fn: str) -> list[tuple[str, str]]:
        return [
            ('source', self.source_name(fn)),
            ('cli', 'src/main.ts'),
            ('manifest', self.manifest_name()),
            ('config', 'tsconfig.json'),
            ('test', self.test_name(fn)),
        ]

    def oracle_prompt(self, meta: MarshaMeta) -> str:
        return f'''You are a senior TypeScript engineer writing the spec-anchored oracle test suite.
Create tests faithful to the assignment examples and stated behavior. Do not invent requirements or test implementation details.
{void_note(meta)}
The test file must be `{self.test_name(meta.filename)}` and use Node's built-in `node:test` and `node:assert/strict`.
Import the generated exports from `./{meta.filename}.js`. The project compiles TypeScript to dist before running `node --test`.
Respond only with markdown: one heading `{self.test_name(meta.filename)}` and one `ts` code fence.'''

    def impl_prompt(self, meta: MarshaMeta) -> str:
        return f'''You are a senior TypeScript engineer implementing this assignment directly in TypeScript.
Do not translate generated source automatically from another language. Convert passive Marsha record shapes into idiomatic `interface`s; use `class`es only when controlled mutation or encapsulated state is called for. Use explicit types and exports.
Implement every function and type in the assignment. Keep functions independently exported from `{self.source_name(meta.filename)}`. Do not place oracle tests in the implementation file.
Create `{self.test_name(meta.filename)}` only as an implementation companion when needed; oracle tests are supplied separately.
Export `__marsha_functions` from `{self.source_name(meta.filename)}` as a source-order object using `satisfies Record<string, MarshaFunction>`, where `MarshaFunction` is imported with `import type` from `./main.js`. Each entry must include ordered parameter metadata (`name`, declared TypeScript `type`, and `optional`), `parseArgument(index, value, raw)` that validates JSON values and permits raw text only for string parameters, and `invoke(args)` calling that function with correctly typed values. Mark optionality only for parameters that can actually be omitted; keep the final required parameter count explicit through metadata.
Do not generate `src/main.ts`: the backend supplies the deterministic Commander and Node HTTP runtime. Emit `{self.source_name(meta.filename)}`, `package.json`, and `tsconfig.json`.
package.json must declare runtime `commander` and development dependencies `typescript`, `@types/node`, `oxfmt`, and `oxlint`, with scripts for build, test (`npm run build && node --test dist/{meta.filename}.test.js`), format, and lint. Pin compiler to requested compatible version `{self.target_version}`. Configure strict TypeScript compilation from src to dist with Node module resolution and ES modules.
Respond only with Markdown sections in this order: `{self.source_name(meta.filename)}`, `package.json`, `tsconfig.json`, each containing its matching code fence. No prose outside code fences.'''

    def diagnose_prompt(self) -> str:
        return '''You are debugging a TypeScript project. The assignment is authoritative except for genuinely invalid tests. Decide whether the implementation or oracle is at fault, preferring implementation when uncertain. Return exactly one JSON object: {"fault":"implementation","reason":"..."} or {"fault":"test","reason":"..."} .'''

    def fix_impl_prompt(self, meta: MarshaMeta) -> str:
        return f'''Fix the TypeScript implementation to satisfy the assignment and oracle. Keep the oracle unchanged. Return implementation markdown containing only `{self.source_name(meta.filename)}`, `package.json`, and `tsconfig.json`. The CLI runtime is backend-owned and must not be included or modified.'''

    def correct_test_prompt(self, meta: MarshaMeta) -> str:
        return f'''Correct only an oracle assertion that is not required by the assignment. Keep tests spec-grounded and use node:test. Return one markdown section named `{self.test_name(meta.filename)}` with a TypeScript code fence.'''

    def lint_fix_prompt(self, filename: str) -> str:
        return f'''Fix TypeScript compiler or Oxlint errors in `{filename}` without changing required behavior or weakening the oracle. Return the complete file as a single markdown section headed `{filename}`.'''

    def compose(self, impl: str, oracle: str) -> dict[str, str]:
        sections = dict(_sections(impl) + _sections(oracle))
        source_paths = [
            path for path in sections
            if path.startswith('src/') and path.endswith('.ts')
            and path not in ('src/main.ts',) and not path.endswith('.test.ts')
        ]
        if len(source_paths) != 1:
            raise ValueError('TypeScript artifacts must include exactly one implementation source')
        source_path = source_paths[0]
        module_name = source_path.removeprefix('src/').removesuffix('.ts')
        ordered = [
            source_path,
            'src/main.ts',
            self.manifest_name(),
            'tsconfig.json',
            self.test_name(module_name),
        ]
        missing = [path for path in ordered if path not in sections and path != 'src/main.ts']
        if missing:
            raise ValueError(f'Missing TypeScript artifacts: {", ".join(missing)}')
        files = {path: sections[path] for path in ordered if path != 'src/main.ts'}
        files['src/main.ts'] = render_typescript_runtime(module_name)
        return {path: files[path] for path in ordered}

    def validate_markdown(self, doc: str, kind: str, name: str) -> bool:
        sections = _sections(doc)
        names = [filename for filename, _content in sections]
        if kind == 'oracle':
            return len(sections) == 1 and names[0] == self.test_name(name)
        if kind == 'unit':
            return len(sections) == 1 and names[0] == name
        if kind != 'impl':
            return False
        required = {self.source_name(name), self.manifest_name(), 'tsconfig.json'}
        if not required.issubset(names) or len(names) != len(set(names)):
            return False
        if set(names) != required:
            return False
        source = dict(sections)[self.source_name(name)]
        if ('__marsha_functions' not in source
                or 'satisfies Record<string, MarshaFunction>' not in source
                or 'import type' not in source):
            return False
        package_section = dict(sections)[self.manifest_name()]
        config_section = dict(sections)['tsconfig.json']
        try:
            package = json.loads(package_section)
            config = json.loads(config_section)
        except json.JSONDecodeError:
            return False
        if not isinstance(package, dict) or not isinstance(config, dict):
            return False
        deps = package.get('dependencies', {})
        dev_deps = package.get('devDependencies', {})
        scripts = package.get('scripts', {})
        options = config.get('compilerOptions')
        if not isinstance(deps, dict) or not isinstance(dev_deps, dict):
            return False
        if not isinstance(scripts, dict) or not isinstance(options, dict):
            return False
        if 'commander' not in deps:
            return False
        if not {'typescript', '@types/node', 'oxfmt', 'oxlint'}.issubset(dev_deps):
            return False
        if dev_deps['typescript'] != self.target_version:
            return False
        if package.get('type') != 'module':
            return False
        required_scripts = {'build', 'test', 'format', 'lint'}
        if not required_scripts.issubset(scripts):
            return False
        if not all(isinstance(scripts[key], str) for key in required_scripts):
            return False
        if 'tsc' not in scripts['build']:
            return False
        oracle_script = f'npm run build && node --test dist/{name}.test.js'
        if scripts['test'] != oracle_script:
            return False
        if 'oxfmt' not in scripts['format'] or 'oxlint' not in scripts['lint']:
            return False
        if options.get('strict') is not True:
            return False
        if options.get('moduleResolution') not in ('NodeNext', 'Node16'):
            return False
        if options.get('module') not in ('NodeNext', 'Node16'):
            return False
        if options.get('rootDir') != 'src' or options.get('outDir') != 'dist':
            return False
        return True

    @staticmethod
    def _ensure_project_dependencies(project: str, npm: str) -> None:
        if os.path.isdir(os.path.join(project, 'node_modules')):
            return
        try:
            result = subprocess.run(
                [npm, 'install', '--no-audit', '--no-fund'],
                cwd=project, check=False, capture_output=True, text=True, timeout=300)
        except (OSError, subprocess.SubprocessError) as exc:
            raise RuntimeError(f'npm install could not run: {exc}') from exc
        if result.returncode:
            detail = (result.stdout + result.stderr).strip()
            raise RuntimeError(detail or 'npm install failed')

    def format_files(self, paths: list[str]) -> None:
        if not paths:
            return
        project = self._project_for_file(paths[0])
        npm = shutil.which('npm')
        if project is None or npm is None:
            return
        self._ensure_project_dependencies(project, npm)
        relative = [os.path.relpath(path, project) for path in paths]
        result = subprocess.run(
            [npm, 'exec', '--', 'oxfmt', '--write', *relative],
            cwd=project, check=False, capture_output=True, text=True, timeout=120)
        if result.returncode:
            raise RuntimeError(
                (result.stdout + result.stderr).strip() or 'Oxfmt failed')

    def lint_files(self, paths: list[str]) -> dict[str, list[str]]:
        findings: dict[str, list[str]] = {path: [] for path in paths}
        if not paths:
            return findings
        project = self._project_for_file(paths[0])
        npm = shutil.which('npm')
        if project is None or npm is None:
            return findings
        try:
            self._ensure_project_dependencies(project, npm)
        except RuntimeError as exc:
            for path in paths:
                findings[path].append(f'{path}: Oxlint could not run: {exc}')
            return findings
        for path in paths:
            relative = os.path.relpath(path, project)
            try:
                result = subprocess.run(
                    [npm, 'exec', '--', 'oxlint', relative],
                    cwd=project, check=False, capture_output=True,
                    text=True, timeout=120)
            except (OSError, subprocess.SubprocessError) as exc:
                findings[path].append(f'{path}: Oxlint could not run: {exc}')
                continue
            if result.returncode:
                findings[path].extend(
                    line for line in (result.stdout + result.stderr).splitlines() if line.strip())
        return findings

    @staticmethod
    def _project_for_file(path: str) -> str | None:
        absolute = os.path.abspath(path)
        parent = os.path.dirname(absolute)
        if os.path.basename(parent) == 'src':
            return os.path.dirname(parent)
        return parent if os.path.isfile(os.path.join(parent, 'package.json')) else None

    async def run_tests(
        self, code_file: str, test_file: str, manifest: str | None,
        debug: bool = False,
    ) -> tuple[bool | None, str]:
        del test_file, manifest
        project = self._project_for_file(code_file)
        if project is None:
            return None, 'could not locate the TypeScript project root'
        npm = shutil.which('npm')
        node = shutil.which('node')
        if npm is None or node is None or self._toolchain is None:
            return None, 'could not run: npm, node, or the TypeScript compiler is unavailable'
        if not os.path.isdir(os.path.join(project, 'node_modules')):
            print('Installing TypeScript project dependencies...')
            try:
                install = await create_subprocess_exec(
                    npm, 'install', '--no-audit', '--no-fund', cwd=project,
                    stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
                stdout, stderr = await run_subprocess(install, timeout=300)
            except Exception as exc:
                if debug:
                    print(f'npm install could not run: {exc}')
                return None, f'could not run: npm install failed: {exc}'
            if install.returncode != 0:
                return None, f'could not run: npm install failed\\n{stdout}{stderr}'
        try:
            process = await create_subprocess_exec(
                npm, 'test', cwd=project, stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE)
            stdout, stderr = await run_subprocess(process, timeout=180)
        except Exception as exc:
            if debug:
                print(f'TypeScript test command could not run: {exc}')
            return None, f'could not run: {exc}'
        return process.returncode == 0, f'{stdout}{stderr}'

    def make_executable(self, path: str) -> None:
        # src/main.ts is part of the prompted project artifact, not appended to the library.
        del path

    def persona_guidance(self) -> str:
        return ('Use idiomatic strict TypeScript, interfaces for passive data records, '
                'and classes only for controlled mutation or encapsulated state. '
                'Declare npm dependencies in package.json; use Oxfmt and Oxlint.')

    def toolchain(self) -> str:
        executable = shutil.which('tsc')
        if executable is None:
            raise Exception('TypeScript compiler not found')
        return executable

    def toolchain_ok(self) -> bool:
        try:
            if shutil.which('node') is None or shutil.which('npm') is None:
                return False
            self.target_version = self.resolve_target_version(
                self.target_version or None)
            return True
        except Exception:
            return False
