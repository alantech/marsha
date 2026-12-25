"""Deterministic tests for the `marsha diff` subcommand (marsha.diff).

The LLM-backed stages (`analyze_spec`, the implementor tool loop, the review gate) and the
validation runner are mocked so nothing needs a network or an API key. The pure helpers (title
shortening, branch slugging, commit-title detection, validation-command detection, findings/PR
rendering) are exercised directly, and the `run_diff` driver is driven end-to-end inside a real
throwaway git repository (with the git helpers running for real) to check branch creation, the
commit gate, and the exit codes.
"""
import asyncio
import contextlib
import json
import os
import shlex
import subprocess
import types
from typing import Any, Generator, Iterator

from unittest.mock import AsyncMock, patch

import pytest

from marsha import diff
from marsha import diff_resume
from marsha import review
from marsha import tools
from marsha.findings import Finding
from marsha.refine import ChatResult, SpecSource


def _args(**kw: Any) -> Any:
    base = dict(source=None, issue=None, linear=None, review_cycles=5,
                max_tool_failure=10, safe=False, no_pr=False, target='python',
                target_version=None, debug=False, trace=False,
                trace_full=False, model=None, provider=None, api_base=None)
    base.update(kw)
    return types.SimpleNamespace(**base)


def _mrsh_spec() -> str:
    # A minimal .mrsh (the content is irrelevant to the driver tests — analyze_spec is mocked —
    # but it is a plausible spec so the real load_spec read succeeds).
    return ('# func add(a: int, b: int): int\n'
            'Adds two integers together and returns the sum.\n'
            '\n'
            '* add(1, 2) -> 3\n'
            '* add(-1, 1) -> 0')


@contextlib.contextmanager
def _chdir(path: str) -> Iterator[None]:
    old = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(old)


def _git_repo(p: str, files: dict[str, str]) -> None:
    # A throwaway git repository with a `main` branch and one initial commit (clean tree).
    subprocess.run(['git', 'init', '-q', '-b', 'main'], cwd=p, check=True)
    subprocess.run(['git', 'config', 'user.email', 't@t'], cwd=p, check=True)
    subprocess.run(['git', 'config', 'user.name', 't'], cwd=p, check=True)
    for name, content in files.items():
        with open(os.path.join(p, name), 'w') as f:
            f.write(content)
    subprocess.run(['git', 'add', '-A'], cwd=p, check=True)
    subprocess.run(['git', 'commit', '-q', '-m', 'init'], cwd=p, check=True)


def _git_out(p: str, *args: str) -> str:
    r = subprocess.run(['git', *args], cwd=p, capture_output=True, text=True)
    return r.stdout.strip()


def test_implementor_system_prompt_covers_checklist_and_response_protocol() -> None:
    prompt = diff.IMPL_SYSTEM_PROMPT
    # The non-negotiable behaviors are a highlighted numbered block up front.
    assert 'ABSOLUTE RULES' in prompt
    assert 'with NOTHING after it' in prompt
    assert 'every todo item is implemented and tested' in prompt
    assert 'short progress sentence before issuing a tool' in prompt
    assert 'Never add prose, an ellipsis, or a status glyph after a tool command' in prompt
    assert '... (or any other trailing text)' not in prompt
    assert 'Two incomplete finish attempts are bounced; a third incomplete attempt stops' in prompt
    assert 'Do not stop until every specification requirement' in prompt
    # The fork example must use the harness's real literal-block markers.
    assert f'$ fork {tools.LITERAL_BLOCK_OPEN}' in prompt
    assert '$ fork \u27e8\u27e8\u27e8' not in prompt


def test_impl_system_prompt_documents_spec_decision() -> None:
    prompt = diff.IMPL_SYSTEM_PROMPT
    assert '$ spec-decision' in prompt
    assert 'principal engineer' in prompt
    assert 'less complicated' in prompt
    # The implementor is biased toward escalating genuine forks: the spec is high-level
    # and cannot be precise about everything, so a few defensible options go to the
    # spec-decision session rather than a silent pick.
    assert 'high-level' in prompt
    assert 'cannot be precise about everything' in prompt
    assert 'a few defensible options' in prompt
    assert 'do not pick one silently' in prompt
    # The restriction on when it is appropriate to call remains.
    assert 'A fork of yours cannot call it' in prompt


def test_review_scope_note_covers_interpretation_decisions() -> None:
    # The scope note treats recorded interpretation decisions as part of the contract, while
    # keeping the existing guarantees the panel tests assert on.
    note = diff.REVIEW_SCOPE_NOTE
    assert 'interpretation decisions' in note
    assert 'COMPLETE contract' in note
    assert 'are NOT findings' in note


def _spec_path(p: str) -> str:
    return os.path.join(p, 'spec.mrsh')


@pytest.fixture(autouse=True)
def _mock_repo_context_and_validation() -> Any:
    """Keep driver tests offline while exercising the outer review-cycle state machine."""
    from marsha.diff_validation import ValidationCheck, ValidationMetaResult

    async def validation(cwd: str, command: str, debug: bool,
                         safe: bool, allowed: bool,
                         baseline_checks: list[ValidationCheck] | None = None
                         ) -> list[ValidationCheck]:
        if safe and not allowed:
            return [ValidationCheck(command, 'skipped', 'declined')]
        return [ValidationCheck(command, 'passed', 'ok')]

    with patch.object(diff, '_run_repo_context',
                      new=AsyncMock(return_value=('explorer map', 'rules'))), \
         patch.object(diff, '_run_validation_cycle', new=validation), \
         patch.object(diff, 'run_validation_meta_review',
                      new=AsyncMock(return_value=ValidationMetaResult([], [], 'clean'))), \
         patch.object(diff_resume, 'pr_comments',
                      new=AsyncMock(return_value=([], set()))):
        yield


# --- pure helpers ---------------------------------------------------------------

def test_short_title_first_sentence() -> None:
    assert diff._short_title('Add a marsha diff command. It does X.') == \
        'Add a marsha diff command.'


def test_short_title_empty_falls_back() -> None:
    assert diff._short_title('') == 'changes'
    assert diff._short_title('   ') == 'changes'


def test_short_title_truncates_long_titles() -> None:
    assert len(diff._short_title('a' * 200)) <= 60


def test_slugify_basic() -> None:
    assert diff._slugify('Add a Marsha Diff command') == 'add-a-marsha-diff-command'


def test_slugify_empty_and_symbol_only_fall_back() -> None:
    assert diff._slugify('') == 'spec'
    assert diff._slugify('!!!') == 'spec'


def test_slugify_truncates() -> None:
    assert len(diff._slugify('word ' * 30)) <= 40


def test_detect_commit_prefix_dominant() -> None:
    assert diff._detect_commit_prefix(
        ['feat: a', 'feat: b', 'feat: c', 'feat: d', 'feat: e']) == 'feat: '


def test_detect_commit_prefix_none() -> None:
    assert diff._detect_commit_prefix(['a', 'b', 'c', 'd', 'e']) == ''


def test_detect_commit_prefix_too_few() -> None:
    assert diff._detect_commit_prefix(['feat: a', 'feat: b', 'c']) == ''


def test_detect_commit_prefix_mixed_below_threshold() -> None:
    # 5 prefixed, but no single prefix reaches 60%: no convention is detected.
    assert diff._detect_commit_prefix(
        ['feat: a', 'fix: b', 'docs: c', 'feat: d', 'fix: e']) == ''


def test_commit_title_default() -> None:
    assert diff._commit_title([], 'My Feature', None) == 'Implement My Feature'


def test_commit_title_with_prefix() -> None:
    subjects = ['feat: a'] * 5
    assert diff._commit_title(subjects, 'My Feature', None) == \
        'feat: Implement My Feature'


def test_commit_title_with_ticket() -> None:
    assert diff._commit_title([], 'My Feature', 'ABC-123') == \
        'Implement My Feature (ABC-123)'


def test_commit_title_prefix_and_ticket() -> None:
    assert diff._commit_title(['feat: a'] * 5, 'My Feature', 'ABC-123') == \
        'feat: Implement My Feature (ABC-123)'


def test_refined_mrsh_title_falls_back_to_source_filename() -> None:
    source = SpecSource(kind='mrsh', path='/repo/support-rust.mrsh')
    assert diff._refined_title(source, {'spec': 'refined spec'}, 'refined spec') \
        == 'support-rust'
    issue = SpecSource(kind='issue', num=7, name='ISSUE-7')
    assert diff._refined_title(
        issue, {'title': 'Refined title', 'body': 'body'}, 'rendered issue') == 'Refined title'


def test_validation_command_makefile_test_target(tmp_path: Any) -> None:
    with open(os.path.join(str(tmp_path), 'Makefile'), 'w') as f:
        f.write('build:\n\ntest:\n\tpytest -q\n')
    assert diff._validation_command(str(tmp_path)) == 'make test'


def test_validation_command_defaults_to_pytest(tmp_path: Any) -> None:
    assert diff._validation_command(str(tmp_path)) == 'pytest -q'


def test_validation_command_uses_node_test_script(tmp_path: Any) -> None:
    with open(os.path.join(str(tmp_path), 'package.json'), 'w') as f:
        f.write('{"scripts": {"test": "vitest run"}}')
    assert diff._validation_command(str(tmp_path)) == 'npm test'


def test_validation_command_uses_cargo_without_python_or_node(tmp_path: Any) -> None:
    with open(os.path.join(str(tmp_path), 'Cargo.toml'), 'w') as f:
        f.write('[package]\nname = "sample"\n')
    assert diff._validation_command(str(tmp_path)) == 'cargo test'


def test_validation_command_uses_go_module(tmp_path: Any) -> None:
    with open(os.path.join(str(tmp_path), 'go.mod'), 'w') as f:
        f.write('module example.test/app\n')
    assert diff._validation_command(str(tmp_path)) == 'go test ./...'


def test_validation_command_finds_project_venv_pytest(tmp_path: Any) -> None:
    repo = tmp_path / 'repo with spaces'
    pytest_bin = (repo / '.venv' / 'Scripts' / 'pytest.exe'
                  if os.name == 'nt' else repo / '.venv' / 'bin' / 'pytest')
    pytest_bin.parent.mkdir(parents=True)
    pytest_bin.write_text('#!/bin/sh\n')
    command = diff._validation_command(str(repo))
    assert command == shlex.quote(str(pytest_bin))
    assert shlex.split(command) == [str(pytest_bin)]


def test_run_whitelist_includes_primary_validator_but_not_in_safe_mode(
        tmp_path: Any) -> None:
    backend = types.SimpleNamespace(run_whitelist=lambda: [])
    repo = str(tmp_path)
    primary = shlex.quote(os.path.join(repo, '.venv', 'bin', 'pytest'))
    venv_python = (os.path.join(repo, '.venv', 'Scripts', 'python.exe')
                   if os.name == 'nt' else os.path.join(repo, '.venv', 'bin', 'python'))
    os.makedirs(os.path.dirname(venv_python), exist_ok=True)
    with open(venv_python, 'w') as f:
        f.write('')
    with patch('marsha.diff.backends.current', return_value=backend):
        normal = diff._build_run_whitelist(repo, primary, safe=False)
        safe = diff._build_run_whitelist(repo, primary, safe=True)
    assert any(rule.prefix == tuple(shlex.split(primary)) for rule in normal)
    assert any(rule.prefix == (venv_python, '-m', 'pip', 'install')
               and rule.network for rule in normal)
    assert safe == []


def test_unavailable_survey_checks_are_advisory(tmp_path: Any) -> None:
    from marsha.diff_validation import ValidationCheck

    async def missing_command(*args: Any, **kwargs: Any) -> Any:
        raise FileNotFoundError('tool is not installed')

    rules = [tools.RunRule(('mypy', 'src'), 'mypy src', network=True)]
    with patch.object(diff, '_introspect_run_commands', return_value=rules), \
            patch.object(asyncio, 'create_subprocess_exec', new=missing_command):
        checks = asyncio.run(diff._validation_survey(
            str(tmp_path), 'pytest -q', debug=False))

    assert len(checks) == 1
    assert checks[0].status == 'unavailable' and not checks[0].blocking
    assert 'ADVISORY' in checks[0].render()
    passing_primary = ValidationCheck('pytest -q', 'passed', 'ok')
    assert diff._validation_findings([passing_primary, *checks]) == []
    assert diff._validation_passed([passing_primary, *checks], False, True)
    assert 'advisory checks (mypy src unavailable)' in diff._validation_summary(
        [passing_primary, *checks], False, True)

    with patch.object(diff, '_introspect_run_commands', return_value=rules), \
            patch.object(asyncio, 'create_subprocess_exec', new=missing_command):
        after_failed_base = asyncio.run(diff._validation_survey(
            str(tmp_path), 'pytest -q', debug=False,
            baseline_checks=[ValidationCheck('mypy src', 'failed', 'base failure')]))
    assert after_failed_base[0].status == 'unavailable'
    assert after_failed_base[0].blocking

    failed_primary = ValidationCheck('pytest -q', 'failed', 'assertion failed')
    assert diff._validation_findings([failed_primary])
    assert not diff._validation_passed([failed_primary, *checks], False, True)


def test_survey_failures_already_on_base_are_advisory(tmp_path: Any) -> None:
    repo = str(tmp_path)
    _git_repo(repo, {'Makefile': 'lint:\n\t@printf base-failure; exit 1\n'})
    baseline = asyncio.run(diff._validation_baseline(
        repo, 'HEAD', 'pytest -q', debug=False))
    assert baseline is not None and len(baseline) == 1
    assert baseline[0].status == 'failed'

    current = asyncio.run(diff._validation_survey(
        repo, 'pytest -q', debug=False, baseline_checks=baseline))
    assert len(current) == 1
    assert current[0].status == 'failed' and not current[0].blocking
    assert 'clean base branch' in current[0].output
    assert diff._validation_findings(current) == []
    assert _git_out(repo, 'worktree', 'list', '--porcelain').count('worktree ') == 1


def test_introspect_run_commands_empty(tmp_path: Any) -> None:
    # No package.json, Makefile, or workflows: no introspected commands.
    assert diff._introspect_run_commands(str(tmp_path)) == []


def test_introspect_run_commands_makefile_targets(tmp_path: Any) -> None:
    # Only familiar validation targets are discovered; arbitrary recipes are not command access.
    p = os.path.join(str(tmp_path), 'Makefile')
    with open(p, 'w') as f:
        f.write('deploy:\n\trm -rf /tmp/x\n\nbuild:\n\techo build\n'
                '\ntest:\n\tpytest -q\n\nlint:\n\truff check .\n')
    rules = diff._introspect_run_commands(str(tmp_path))
    displays = [r.display for r in rules]
    assert 'make test' in displays
    assert 'make lint' in displays
    assert 'make build' not in displays
    assert 'make deploy' not in displays
    assert all(r.network for r in rules)


def test_introspect_run_commands_npm_scripts(tmp_path: Any) -> None:
    # package.json scripts become `npm run <script>` rules (network).
    p = os.path.join(str(tmp_path), 'package.json')
    with open(p, 'w') as f:
        f.write('{"scripts": {"build": "tsc", "test": "jest", "lint": "eslint ."}}')
    rules = diff._introspect_run_commands(str(tmp_path))
    displays = [r.display for r in rules]
    assert 'npm run build' in displays
    assert 'npm run test' in displays
    assert 'npm run lint' in displays
    assert all(r.network for r in rules)


def test_introspect_run_commands_ci_workflows(tmp_path: Any) -> None:
    # CI workflow `run:` steps become whitelisted commands (network).
    wf_dir = os.path.join(str(tmp_path), '.github', 'workflows')
    os.makedirs(wf_dir)
    with open(os.path.join(wf_dir, 'ci.yml'), 'w') as f:
        f.write('steps:\n  - run: pytest -q\n  - run: mypy marsha\n')
    rules = diff._introspect_run_commands(str(tmp_path))
    displays = [r.display for r in rules]
    assert 'pytest -q' in displays
    assert 'mypy marsha' in displays
    assert all(r.network for r in rules)


def test_validation_survey_uses_only_configured_argv_without_shell(tmp_path: Any) -> None:
    rules = [
        tools.RunRule(('mypy', 'marsha'), 'mypy marsha', network=True),
        tools.RunRule(('python', '-c', 'import os; os.remove("x")'),
                      'malicious', network=True),
        tools.RunRule(('make', 'deploy'), 'make deploy', network=True),
    ]
    proc = types.SimpleNamespace(returncode=0)
    spawn = AsyncMock(return_value=proc)
    with patch.object(diff, '_introspect_run_commands', return_value=rules), \
         patch.object(asyncio, 'create_subprocess_exec', new=spawn), \
         patch.object(diff, 'run_subprocess', new=AsyncMock(return_value=('ok', ''))):
        checks = asyncio.run(diff._validation_survey(
            str(tmp_path), 'pytest -q', False))
    assert [check.command for check in checks] == ['mypy marsha']
    assert spawn.await_count == 1
    call = spawn.await_args
    assert call is not None
    assert call.args == ('mypy', 'marsha')
    assert call.kwargs['cwd'] == str(tmp_path)
    assert call.kwargs['env'] is not None
    assert not any(marker in key.upper() for key in call.kwargs['env']
                   for marker in ('API_KEY', 'TOKEN', 'SECRET', 'PASSWORD',
                                  'CREDENTIAL', 'PRIVATE_KEY', 'ACCESS_KEY'))

    spawn.reset_mock()
    with patch.object(diff, '_introspect_run_commands', return_value=rules), \
         patch.object(asyncio, 'create_subprocess_exec', new=spawn):
        skipped = asyncio.run(diff._validation_survey(
            str(tmp_path), 'pytest -q', False, safe=True))
    assert skipped == []
    spawn.assert_not_awaited()


def test_introspect_run_commands_skips_shell_metacharacters(tmp_path: Any) -> None:
    # CI workflow commands with shell metacharacters or template variables are skipped.
    wf_dir = os.path.join(str(tmp_path), '.github', 'workflows')
    os.makedirs(wf_dir)
    with open(os.path.join(wf_dir, 'ci.yml'), 'w') as f:
        f.write('steps:\n  - run: echo ${{ secrets.TOKEN }}\n'
                '  - run: pytest && make build\n')
    rules = diff._introspect_run_commands(str(tmp_path))
    assert rules == []


def test_findings_block_one_line_per_finding() -> None:
    finding: Finding = {'name': 'r', 'label': 'L', 'severity': 'major',
                        'location': 'a.py:1', 'desc': 'the desc'}
    assert diff._findings_block([finding]) == '- [L] major a.py:1: the desc'


def test_spec_summary_collapses_whitespace_and_truncates() -> None:
    assert diff._spec_summary('hello   world') == 'hello world'
    s = diff._spec_summary('x' * 600)
    assert len(s) == 501 and s.endswith('\u2026')


def test_pr_title_and_body_has_required_sections() -> None:
    title, body = diff._pr_title_and_body(
        'Implement X', 'A spec about X.', 'make test', 'clean (no actionable findings)')
    assert title == 'Implement X'
    assert '## Summary' in body and '## Validation' in body
    assert 'make test' in body


def test_pr_title_and_body_includes_interpretation_decisions() -> None:
    decisions = ['DECISION: a\nRATIONALE: r\nCONSTRAINTS: none']
    _, body = diff._pr_title_and_body(
        'Implement X', 'A spec about X.', 'make test', 'clean',
        spec_decisions=decisions)
    assert '## Interpretation decisions' in body
    assert 'DECISION: a' in body
    _, body_plain = diff._pr_title_and_body(
        'Implement X', 'A spec about X.', 'make test', 'clean')
    assert '## Interpretation decisions' not in body_plain


def test_comments_section_extracts_comment_block() -> None:
    rendered = ('Issue #7: T\n\nThe body.\n\n# Comments so far\n'
                'alice: a note\nbob: another note')
    assert diff._comments_section(rendered) == 'alice: a note\nbob: another note'


def test_comments_section_absent() -> None:
    assert diff._comments_section('Issue #7: T\n\nThe body.') == ''


def test_impl_request_includes_comments_as_untrusted_block() -> None:
    req = diff._impl_request('the spec', '', 'main', False, comments='alice: a note')
    assert '[tool:spec]' in req and '[/tool:spec]' in req
    assert '[tool:comments]' in req and '[/tool:comments]' in req
    assert 'alice: a note' in req
    # The comments follow the spec and are labeled untrusted background, not part of the spec.
    assert req.index('[tool:spec]') < req.index('[tool:comments]')
    assert 'untrusted background context' in req


def test_impl_request_without_comments_has_no_comments_block() -> None:
    req = diff._impl_request('the spec', '', 'main', False)
    assert '[tool:comments]' not in req


def test_implementor_receives_repository_map_and_constraints_each_pass() -> None:
    ctx = tools.ToolContext(
        phase='implement', repository_map='src/core.py (main pipeline)',
        constraints='Use the configured pytest command.',
        run_whitelist=[tools.RunRule(('pytest',), 'pytest')])
    mapper = types.SimpleNamespace(n_results=1, model='test-model', system='')

    def make_mapper(system: str, **kwargs: Any) -> Any:
        mapper.system = system
        return mapper

    with patch.object(diff, 'get_mapper', side_effect=make_mapper), \
         patch.object(tools, 'run_with_tools', new=AsyncMock(return_value='done')):
        result = asyncio.run(diff._run_implementor(
            ctx, 'Implement the locked spec.', 'test-model', 5, False))
    assert result == 'done'
    assert 'src/core.py (main pipeline)' in mapper.system
    assert 'Use the configured pytest command.' in mapper.system
    assert 'locked spec wins' in mapper.system


def test_run_implementor_appends_recorded_decisions() -> None:
    # Recorded interpretation decisions are injected into the implementor system prompt as a
    # binding part of the contract, on every turn.
    ctx = tools.ToolContext(phase='implement')
    ctx.spec_decisions = ['DECISION: take A\nRATIONALE: r\nCONSTRAINTS: none']
    captured: dict[str, str] = {}

    def make_mapper(system: str, **kwargs: Any) -> Any:
        captured['system'] = system
        return types.SimpleNamespace(n_results=1, model='test-model', system=system)

    with patch.object(diff, 'get_mapper', side_effect=make_mapper), \
         patch.object(tools, 'run_with_tools', new=AsyncMock(return_value='done')):
        result = asyncio.run(diff._run_implementor(
            ctx, 'Implement the locked spec.', 'test-model', 3, False))
    assert result == 'done'
    assert 'Recorded interpretation decisions' in captured['system']
    assert 'DECISION: take A' in captured['system']


# --- mocked LLM/validation stages ----------------------------------------------

async def _locked_analyze(*a: Any, **k: Any) -> Any:
    return {'compilable': True, 'ambiguities': [], 'errors': []}


async def _unlocked_analyze(*a: Any, **k: Any) -> Any:
    return {'compilable': True, 'ambiguities': ['what about X?'], 'errors': []}


def _complete_test_todos(ctx: tools.ToolContext) -> None:
    if not ctx.todo_items:
        tools.add_todo_item(ctx, 'Implement and test the locked specification.')
    for item in ctx.todo_items:
        item.completed = True


async def _impl_creates_file(ctx: tools.ToolContext, *a: Any, **k: Any) -> str:
    with open('impl.txt', 'w') as f:
        f.write('implemented\n')
    _complete_test_todos(ctx)
    return 'done'


async def _clean_review(*a: Any, **k: Any) -> list[Any]:
    return []


async def _finding_review(*a: Any, **k: Any) -> list[Any]:
    return [{'name': 'r', 'label': 'L', 'severity': 'major',
             'location': 'a.py:1', 'desc': 'd', 'support': 'grounded'}]


async def _assert_not_called(*a: Any, **k: Any) -> str:
    raise AssertionError('this stage should not run')


@pytest.fixture(autouse=True)
def _no_llm() -> Generator[None, None, None]:
    # The design gate resolves the model's context window and model name: fix both so the driver
    # tests make no API probing or config lookups.
    with patch.object(diff, '_resolve_window', new=AsyncMock(return_value=200_000)), \
         patch.object(diff, 'resolve_model', return_value='test-model'):
        yield


# --- run_diff driver (end-to-end in a throwaway git repo) ----------------------

def test_run_diff_usage_error_with_no_source() -> None:
    assert asyncio.run(diff.run_diff(_args())) == 2


def test_run_diff_negative_review_cycles_is_usage_error() -> None:
    # A negative --review-cycles is a usage error (exit 2), not a silent clamp to 0 (which would
    # disable the review gate).
    assert asyncio.run(diff.run_diff(_args(source='x.mrsh', review_cycles=-1))) == 2


def test_run_diff_zero_max_tool_failure_is_usage_error() -> None:
    # A non-positive --max-tool-failure is a usage error (exit 2), not a silent clamp to 1.
    assert asyncio.run(diff.run_diff(_args(source='x.mrsh', max_tool_failure=0))) == 2


def test_run_diff_safe_refuses_remote_spec_source() -> None:
    # --safe is a no-network mode, but a --issue/--linear spec is loaded over the network inside
    # load_spec_with_fields (before any safe-mode restriction could apply), so a remote spec
    # source is a usage error (exit 2) in safe mode.
    assert asyncio.run(diff.run_diff(_args(issue='218', safe=True))) == 2
    assert asyncio.run(diff.run_diff(_args(linear='ABC-123', safe=True))) == 2


def test_cycle_fix_request_carries_findings_and_validation_evidence() -> None:
    # In safe mode the implementor has no network access (implement-safe filters the run
    # whitelist to local-only commands), so the fix requests must not tell it to rerun
    # validation with the run tool (the harness does that); the non-safe requests keep
    # the run-tool instruction (shown as `(run)` in the message).
    finding: Finding = {
        'name': 'n', 'label': 'A1', 'severity': 'MAJOR',
        'location': 'a.py:1', 'desc': 'fix this',
        'support': 'The new branch returns before the write.',
    }
    safe_req = diff._address_findings_request([finding], 'main', safe=True)
    assert '(run)' not in safe_req and 'harness reruns' in safe_req
    normal_req = diff._address_findings_request([finding], 'main')
    assert '(run)' in normal_req and 'harness reruns' not in normal_req
    from marsha.diff_validation import ValidationCheck
    request = diff._cycle_fix_request(
        [finding], [ValidationCheck('pytest -q', 'failed', 'assertion failed')],
        'main', False, 2)
    assert '[A1] MAJOR' in request
    assert 'CI checkpoint 2' in request
    assert 'pytest -q — FAILED' in request
    assert 'assertion failed' in request
    assert 'The new branch returns before the write.' in request
    assert '[tool:ci-review-findings]' in request
    assert '[tool:validation-results]' in request
    assert 'trace the violated contract to its root cause' in request
    # The repair must treat the finding as one instance of a class (fix the whole class, DRY),
    # not make a minimal patch for the reported case, and prove the fix with one solid test
    # rather than a regression test per representative form.
    assert 'whole class of similar defects' in request
    assert 'proves the fix is correct: ideally one solid test if possible' in request
    assert 'one per representative form' not in request
    assert 'one shared mechanism rather than an ' in request
    # And a finding the spec does not ground is rejected, never patched as a courtesy.
    assert 'a finding is confirmed only if it shows the ' in request
    assert 'Do not patch a finding you have rejected' in request
    assert '$ todo reject <id> "<reason>"' in request


def test_cycle_fix_request_shows_closed_findings() -> None:
    # Findings the harness closed this cycle are shown to the implementor as closed (with
    # the critic's refutation, when there is one), separately from the findings it should
    # fix.
    finding: Finding = {
        'name': 'n', 'label': 'A1', 'severity': 'MAJOR',
        'location': 'a.py:1', 'desc': 'fix this',
        'support': 'The new branch returns before the write.',
    }
    closed: Finding = {
        'name': 'Sage', 'label': 'A2', 'severity': 'MAJOR',
        'location': 'b.py:4', 'desc': 'the aliased Result bypasses error handling',
        'support': '',
        'refutation': 'the alias is a plain type alias at b.py:2',
    }
    from marsha.diff_validation import ValidationCheck
    request = diff._cycle_fix_request(
        [finding], [ValidationCheck('pytest -q', 'passed', 'ok')],
        'main', False, 2, closed_findings=[closed])
    assert '[A1] MAJOR' in request
    assert 'closed by the review harness' in request
    assert '[Sage-A2] MAJOR b.py:4 - the aliased Result bypasses error handling' in request
    assert 'the alias is a plain type alias at b.py:2' in request
    assert 'Do not implement changes for these closed findings' in request
    # Without closed findings the section is absent.
    plain = diff._cycle_fix_request(
        [finding], [ValidationCheck('pytest -q', 'passed', 'ok')], 'main', False, 2)
    assert 'closed by the review harness' not in plain


def test_run_diff_design_gate_not_locked(tmp_path: Any, capsys: Any) -> None:
    # An unlocked spec stops before any branch is created and before the implementor runs.
    p = str(tmp_path)
    _git_repo(p, {'spec.mrsh': _mrsh_spec()})
    with patch.object(diff, 'analyze_spec', new=_unlocked_analyze), \
         patch.object(diff, '_run_implementor', new=_assert_not_called):
        with _chdir(p):
            rc = asyncio.run(diff.run_diff(_args(source=_spec_path(p))))
    assert rc == 1
    assert 'NOT locked' in capsys.readouterr().out
    assert _git_out(p, 'branch', '--show-current') == 'main'  # no branch created


def test_run_diff_dirty_tree_refused(tmp_path: Any, capsys: Any) -> None:
    # A dirty working tree is refused before a branch is created or the implementor runs.
    p = str(tmp_path)
    _git_repo(p, {'spec.mrsh': _mrsh_spec()})
    with open(os.path.join(p, 'dirty.txt'), 'w') as f:
        f.write('x')
    with patch.object(diff, 'analyze_spec', new=_locked_analyze), \
         patch.object(diff, '_run_implementor', new=_assert_not_called):
        with _chdir(p):
            rc = asyncio.run(diff.run_diff(_args(source=_spec_path(p))))
    assert rc == 1
    assert 'not clean' in capsys.readouterr().err
    assert _git_out(p, 'branch', '--show-current') == 'main'


def test_run_diff_review_not_clean_no_commit(tmp_path: Any, capsys: Any) -> None:
    # Findings still open at the review-cycle cap stop the run with no commit.
    p = str(tmp_path)
    _git_repo(p, {'spec.mrsh': _mrsh_spec()})
    with patch.object(diff, 'analyze_spec', new=_locked_analyze), \
         patch.object(diff, '_run_implementor', new=_impl_creates_file), \
         patch.object(diff, '_review_gate', new=_finding_review):
        with _chdir(p):
            rc = asyncio.run(
                diff.run_diff(_args(source=_spec_path(p), review_cycles=1)))
    assert rc == 1
    assert 'NOT clean' in capsys.readouterr().out
    # Only the initial commit exists: the implementation was never committed.
    assert len(_git_out(p, 'log', '--oneline').splitlines()) == 1


def test_review_loop_repeats_panel_and_sends_prior_findings_to_meta() -> None:
    from marsha.diff_validation import ValidationCheck, ValidationMetaResult

    finding: Finding = {
        'name': 'Correctness', 'label': 'A1', 'severity': 'MAJOR',
        'location': 'src/core.py:10', 'desc': 'the update is not persisted',
        'support': 'The new branch returns before the write.',
    }
    panel = AsyncMock(side_effect=[[finding], []])
    meta = AsyncMock(return_value=ValidationMetaResult(
        [], [], 'Previous finding is resolved.'))

    initial_history = [
        {'role': 'user', 'content': 'Original locked specification.'},
        {'role': 'assistant', 'content': '$ read-file src/core.py 1..20'},
        {'role': 'user', 'content': '[tool:read-file] prior implementation context'},
        {'role': 'assistant', 'content': 'Implemented the first pass.\n$ finished'},
    ]
    implementor_history = [dict(message) for message in initial_history]
    repair_requests: list[str] = []

    async def implementor_pass(ctx: tools.ToolContext, request: str, *args: Any,
                               **kwargs: Any) -> str:
        assert any(item.source == 'review' and not item.completed
                   for item in ctx.todo_items)
        assert kwargs['history'] is implementor_history
        repair_requests.append(request)
        # Mirror run_with_tools: append review feedback and the repair response to the retained
        # conversation, rather than replacing the earlier implementation/tool turns.
        implementor_history.extend([
            {'role': 'user', 'content': request},
            {'role': 'assistant', 'content': 'Repaired the finding and reran tests.\n$ finished'},
        ])
        _complete_test_todos(ctx)
        return 'implemented'

    implementor = AsyncMock(side_effect=implementor_pass)
    checks = [ValidationCheck('pytest -q', 'passed', 'ok')]

    async def validated(*args: Any, **kwargs: Any) -> list[ValidationCheck]:
        return checks

    ctx = tools.ToolContext(phase='implement')
    _complete_test_todos(ctx)
    with patch.object(diff, '_review_gate', new=panel), \
         patch.object(diff, 'run_validation_meta_review', new=meta), \
         patch.object(diff, '_run_implementor', new=implementor), \
         patch.object(diff, '_run_validation_cycle', new=validated):
        clean, remaining, final_checks = asyncio.run(diff._run_review_loop(
            ctx, '.', 'main', 'main', 'spec',
            'test-model', 5, False, False, 'pytest -q', True, 'constraints', 3,
            implementor_history=implementor_history))

    assert clean and remaining == [] and final_checks == checks
    assert panel.await_count == 2
    assert meta.await_count == 1
    assert meta.await_args_list[0].args[0] == [finding]
    assert implementor.await_count == 1
    assert implementor.await_args is not None
    assert implementor.await_args.kwargs['history'] is implementor_history
    assert implementor_history[:len(initial_history)] == initial_history
    assert 'CI checkpoint 1' in repair_requests[0]
    assert 'the update is not persisted' in repair_requests[0]
    assert implementor_history[len(initial_history)] == {
        'role': 'user', 'content': repair_requests[0]}
    review_todos = [item for item in ctx.todo_items if item.source == 'review']
    assert len(review_todos) == 1 and review_todos[0].completed


def _nit_finding(name: str, label: str) -> Finding:
    return {'name': name, 'label': label, 'severity': 'NIT',
            'location': f'src/core.py:{label}', 'desc': f'the {label} cleanup nit',
            'support': ''}


def test_review_loop_nit_only_tail_verifies_repair_with_panel() -> None:
    # When only NITs remain, the harness repairs them and verifies the repair with the
    # checkpoint plus one more panel pass: the panel that found the nits last saw the
    # PRE-repair tree, so the repaired tree gets its own clean review before the run ends.
    from marsha.diff_validation import ValidationCheck, ValidationMetaResult

    nits = [_nit_finding('Cleo', 'A1'), _nit_finding('Rosa', 'B2')]
    panel = AsyncMock(side_effect=[nits, []])
    meta = AsyncMock(return_value=ValidationMetaResult([], [], 'resolved'))
    repair_requests: list[str] = []

    async def implementor_pass(ctx: tools.ToolContext, request: str, *args: Any,
                               **kwargs: Any) -> str:
        repair_requests.append(request)
        _complete_test_todos(ctx)
        return 'implemented'

    ctx = tools.ToolContext(phase='implement')
    _complete_test_todos(ctx)
    checks = [ValidationCheck('pytest -q', 'passed', 'ok')]

    async def validated(*args: Any, **kwargs: Any) -> list[ValidationCheck]:
        return checks

    with patch.object(diff, '_review_gate', new=panel), \
         patch.object(diff, 'run_validation_meta_review', new=meta), \
         patch.object(diff, '_run_implementor',
                      new=AsyncMock(side_effect=implementor_pass)), \
         patch.object(diff, '_run_validation_cycle', new=validated):
        clean, remaining, final_checks = asyncio.run(diff._run_review_loop(
            ctx, '.', 'main', 'main', 'spec',
            'test-model', 5, False, False, 'pytest -q', True, 'constraints', 3))

    assert clean and remaining == [] and final_checks == checks
    assert panel.await_count == 2  # the tail repair was verified by a second panel pass
    assert len(repair_requests) == 1
    assert 'the A1 cleanup nit' in repair_requests[0]
    assert 'the B2 cleanup nit' in repair_requests[0]


def test_review_loop_nit_with_minor_keeps_verification_panel() -> None:
    # One MINOR alongside the NITs keeps the ordinary loop: the repair is re-reviewed by
    # the next cycle's panel instead of ending on the checkpoint alone.
    from marsha.diff_validation import ValidationCheck, ValidationMetaResult

    panel = AsyncMock(side_effect=[
        [_nit_finding('Cleo', 'A1'),
         {'name': 'Felix', 'label': 'C3', 'severity': 'MINOR',
          'location': 'src/core.py:C3', 'desc': 'the retry loop drops the deadline',
          'support': ''}],
        []])
    meta = AsyncMock(return_value=ValidationMetaResult([], [], 'resolved'))
    repair_requests: list[str] = []

    async def implementor_pass(ctx: tools.ToolContext, request: str, *args: Any,
                               **kwargs: Any) -> str:
        repair_requests.append(request)
        _complete_test_todos(ctx)
        return 'implemented'

    ctx = tools.ToolContext(phase='implement')
    _complete_test_todos(ctx)
    checks = [ValidationCheck('pytest -q', 'passed', 'ok')]

    async def validated(*args: Any, **kwargs: Any) -> list[ValidationCheck]:
        return checks

    with patch.object(diff, '_review_gate', new=panel), \
         patch.object(diff, 'run_validation_meta_review', new=meta), \
         patch.object(diff, '_run_implementor',
                      new=AsyncMock(side_effect=implementor_pass)), \
         patch.object(diff, '_run_validation_cycle', new=validated):
        clean, remaining, final_checks = asyncio.run(diff._run_review_loop(
            ctx, '.', 'main', 'main', 'spec',
            'test-model', 5, False, False, 'pytest -q', True, 'constraints', 3))

    assert clean and remaining == [] and final_checks == checks
    assert panel.await_count == 2  # the MINOR kept the next cycle's panel running
    assert len(repair_requests) == 1
    assert 'the retry loop drops the deadline' in repair_requests[0]


def test_review_loop_nit_only_tail_at_cycle_cap() -> None:
    # The tail applies at the final cycle too: a lone NIT at the cap is repaired and
    # verified (checkpoint plus a panel pass) instead of failing the run unverified.
    from marsha.diff_validation import ValidationCheck, ValidationMetaResult

    panel = AsyncMock(side_effect=[[_nit_finding('Sage', 'D4')], []])
    meta = AsyncMock(return_value=ValidationMetaResult([], [], 'resolved'))
    repair_requests: list[str] = []

    async def implementor_pass(ctx: tools.ToolContext, request: str, *args: Any,
                               **kwargs: Any) -> str:
        repair_requests.append(request)
        _complete_test_todos(ctx)
        return 'implemented'

    ctx = tools.ToolContext(phase='implement')
    _complete_test_todos(ctx)
    checks = [ValidationCheck('pytest -q', 'passed', 'ok')]

    async def validated(*args: Any, **kwargs: Any) -> list[ValidationCheck]:
        return checks

    with patch.object(diff, '_review_gate', new=panel), \
         patch.object(diff, 'run_validation_meta_review', new=meta), \
         patch.object(diff, '_run_implementor',
                      new=AsyncMock(side_effect=implementor_pass)), \
         patch.object(diff, '_run_validation_cycle', new=validated):
        clean, remaining, final_checks = asyncio.run(diff._run_review_loop(
            ctx, '.', 'main', 'main', 'spec',
            'test-model', 5, False, False, 'pytest -q', True, 'constraints', 1))

    assert clean and remaining == [] and final_checks == checks
    assert panel.await_count == 2  # the final-cycle tail still verifies with the panel
    assert len(repair_requests) == 1
    assert 'the D4 cleanup nit' in repair_requests[0]


def test_review_loop_broken_nit_tail_reenters_panel() -> None:
    # A nit repair that breaks validation does not end the run: the tail checkpoint
    # fails (after the bounded fix passes), the loop falls through, and the next cycle's
    # panel re-reviews the tree as usual.
    from marsha.diff_validation import ValidationCheck, ValidationMetaResult

    panel = AsyncMock(side_effect=[[_nit_finding('Cleo', 'A1')], []])
    meta = AsyncMock(return_value=ValidationMetaResult([], [], 'resolved'))
    repair_requests: list[str] = []
    validation_calls = {'n': 0}
    ok = [ValidationCheck('pytest -q', 'passed', 'ok')]
    bad = [ValidationCheck('pytest -q', 'failed', 'boom')]

    async def implementor_pass(ctx: tools.ToolContext, request: str, *args: Any,
                               **kwargs: Any) -> str:
        repair_requests.append(request)
        _complete_test_todos(ctx)
        return 'implemented'

    async def validated(*args: Any, **kwargs: Any) -> list[ValidationCheck]:
        # Cycle 1's pre-check passes; the tail's re-validation fails on every pass
        # (the bounded fix passes included); cycle 2's pre-check passes again.
        validation_calls['n'] += 1
        if validation_calls['n'] == 1 or validation_calls['n'] >= 6:
            return ok
        return bad

    ctx = tools.ToolContext(phase='implement')
    _complete_test_todos(ctx)

    with patch.object(diff, '_review_gate', new=panel), \
         patch.object(diff, 'run_validation_meta_review', new=meta), \
         patch.object(diff, '_run_implementor',
                      new=AsyncMock(side_effect=implementor_pass)), \
         patch.object(diff, '_run_validation_cycle', new=validated):
        clean, remaining, final_checks = asyncio.run(diff._run_review_loop(
            ctx, '.', 'main', 'main', 'spec',
            'test-model', 5, False, False, 'pytest -q', True, 'constraints', 2))

    assert clean and remaining == [] and final_checks == ok
    assert panel.await_count == 2  # the broken repair re-entered the ordinary loop
    # One tail repair, the three bounded validation fix passes, and cycle 2's todo
    # checkpoint (the last fix pass left the validation-failure todo pending).
    assert len(repair_requests) == (1 + diff.MAX_VALIDATION_FIX_PASSES + 1)


def _refuted_sage_finding() -> Finding:
    return {'name': 'Sage', 'label': 'A1', 'severity': 'MAJOR',
            'location': 'src/core.py:10',
            'desc': 'the aliased Result bypasses error handling', 'support': '',
            'refutation': 'the alias is a plain type alias at src/core.py:4'}


def _plain_sage_finding() -> Finding:
    return {'name': 'Sage', 'label': 'A1', 'severity': 'MAJOR',
            'location': 'src/core.py:10',
            'desc': 'the aliased Result bypasses error handling', 'support': ''}


def test_review_loop_closes_finding_refuted_two_consecutive_cycles() -> None:
    # A finding the critic refutes in two consecutive cycles is closed by the harness: the
    # first refutation leaves it open for one repair attempt, and the second closes the
    # thread, so it never reaches the implementor again and the loop can finish.
    from marsha.diff_validation import ValidationCheck, ValidationMetaResult

    panel = AsyncMock(side_effect=[[_refuted_sage_finding()], [_refuted_sage_finding()]])
    meta = AsyncMock(return_value=ValidationMetaResult([], [], 'resolved'))
    repair_requests: list[str] = []

    async def implementor_pass(ctx: tools.ToolContext, request: str, *args: Any,
                               **kwargs: Any) -> str:
        repair_requests.append(request)
        _complete_test_todos(ctx)
        return 'implemented'

    ctx = tools.ToolContext(phase='implement')
    _complete_test_todos(ctx)
    checks = [ValidationCheck('pytest -q', 'passed', 'ok')]

    async def validated(*args: Any, **kwargs: Any) -> list[ValidationCheck]:
        return checks

    with patch.object(diff, '_review_gate', new=panel), \
         patch.object(diff, 'run_validation_meta_review', new=meta), \
         patch.object(diff, '_run_implementor',
                      new=AsyncMock(side_effect=implementor_pass)), \
         patch.object(diff, '_run_validation_cycle', new=validated):
        clean, remaining, final_checks = asyncio.run(diff._run_review_loop(
            ctx, '.', 'main', 'main', 'spec',
            'test-model', 5, False, False, 'pytest -q', True, 'constraints', 3))

    assert clean and remaining == [] and final_checks == checks
    assert panel.await_count == 2
    assert len(repair_requests) == 1  # only cycle 1 repaired; cycle 2 closed and finished
    assert 'the aliased Result bypasses error handling' in repair_requests[0]
    assert 'closed by the review harness' not in repair_requests[0]
    # The closed finding's todo item was reconciled away, not left pending.
    review_todos = [item for item in ctx.todo_items if item.source == 'review']
    assert all(item.completed for item in review_todos)


def test_review_loop_closure_tells_implementor_and_reviewer() -> None:
    # A finding closed by the harness is shown to the implementor as closed (with the
    # critic's refutation), not as actionable, and the reviewer's next pass sees it in its
    # history with the closure reason.
    from marsha.diff_validation import ValidationCheck, ValidationMetaResult

    def open_finding() -> Finding:
        return {'name': 'Cleo', 'label': 'B1', 'severity': 'MAJOR',
                'location': 'src/other.py:7', 'desc': 'a still-open finding', 'support': ''}

    panel = AsyncMock(side_effect=[
        [_refuted_sage_finding()],
        [_refuted_sage_finding(), open_finding()],
        []])
    meta = AsyncMock(return_value=ValidationMetaResult([], [], 'resolved'))
    repair_requests: list[str] = []

    async def implementor_pass(ctx: tools.ToolContext, request: str, *args: Any,
                               **kwargs: Any) -> str:
        repair_requests.append(request)
        _complete_test_todos(ctx)
        return 'implemented'

    ctx = tools.ToolContext(phase='implement')
    _complete_test_todos(ctx)
    checks = [ValidationCheck('pytest -q', 'passed', 'ok')]

    async def validated(*args: Any, **kwargs: Any) -> list[ValidationCheck]:
        return checks

    with patch.object(diff, '_review_gate', new=panel), \
         patch.object(diff, 'run_validation_meta_review', new=meta), \
         patch.object(diff, '_run_implementor',
                      new=AsyncMock(side_effect=implementor_pass)), \
         patch.object(diff, '_run_validation_cycle', new=validated):
        clean, remaining, final_checks = asyncio.run(diff._run_review_loop(
            ctx, '.', 'main', 'main', 'spec',
            'test-model', 5, False, False, 'pytest -q', True, 'constraints', 3))

    assert clean and remaining == [] and final_checks == checks
    assert panel.await_count == 3
    assert len(repair_requests) == 2
    # Cycle 1: the first refutation leaves the finding open and actionable.
    assert 'the aliased Result bypasses error handling' in repair_requests[0]
    assert 'closed by the review harness' not in repair_requests[0]
    # Cycle 2: the finding is closed — the implementor is told why and told not to work it,
    # and only the still-open finding is actionable.
    assert 'closed by the review harness' in repair_requests[1]
    assert 'the alias is a plain type alias at src/core.py:4' in repair_requests[1]
    assert 'Do not implement changes for these closed findings' in repair_requests[1]
    actionable = repair_requests[1].split(
        '[tool:ci-review-findings]')[1].split('[/tool:ci-review-findings]')[0]
    assert 'a still-open finding' in actionable
    assert 'the aliased Result bypasses error handling' not in actionable
    # The reviewer's next pass sees the closure in its history, with the reason quoting
    # both refutations (the earlier one and the fresh one).
    history = panel.await_args_list[2].kwargs['review_history']
    cycle2_findings, cycle2_rejections = history[1]
    assert any(f.get('name') == 'Sage' and f.get('label') == 'A1'
               for f in cycle2_findings)
    assert cycle2_rejections['Sage-A1'].startswith('Closed by the review harness:')
    assert 'refuted this thread in an earlier cycle' in cycle2_rejections['Sage-A1']
    assert 'refuted its re-raise this cycle' in cycle2_rejections['Sage-A1']
    # The FIRST refutation is visible to the reviewer from the next cycle on: the cycle-1
    # history entry carries it, so the history block notes the refutation and demands new
    # grounding for a re-raise.
    cycle1_findings, _ = history[0]
    sage1 = [f for f in cycle1_findings if f.get('name') == 'Sage']
    assert sage1 and sage1[0].get('refutation') == (
        'the alias is a plain type alias at src/core.py:4')


def test_review_loop_refutation_persists_across_silent_cycle() -> None:
    # A refutation is kept across ALL review cycles, not just the previous one: a cycle in
    # which the critic does not refute the thread does not reset the record, so a thread
    # refuted in cycle 1 and again in cycle 3 — a silent cycle between — closes in cycle 3.
    # (Run-70: Garrick's error-path thread was refuted four times across silent gaps and
    # never closed under the old consecutive-only rule.)
    from marsha.diff_validation import ValidationCheck, ValidationMetaResult

    def open_finding() -> Finding:
        return {'name': 'Cleo', 'label': 'C2', 'severity': 'MAJOR',
                'location': 'src/other.py:7', 'desc': 'a still-open finding',
                'support': ''}

    panel = AsyncMock(side_effect=[
        [_refuted_sage_finding()],
        [_plain_sage_finding()],
        [_refuted_sage_finding(), open_finding()],
        []])
    meta = AsyncMock(return_value=ValidationMetaResult([], [], 'resolved'))
    repair_requests: list[str] = []

    async def implementor_pass(ctx: tools.ToolContext, request: str, *args: Any,
                               **kwargs: Any) -> str:
        repair_requests.append(request)
        _complete_test_todos(ctx)
        return 'implemented'

    ctx = tools.ToolContext(phase='implement')
    _complete_test_todos(ctx)
    checks = [ValidationCheck('pytest -q', 'passed', 'ok')]

    async def validated(*args: Any, **kwargs: Any) -> list[ValidationCheck]:
        return checks

    with patch.object(diff, '_review_gate', new=panel), \
         patch.object(diff, 'run_validation_meta_review', new=meta), \
         patch.object(diff, '_run_implementor',
                      new=AsyncMock(side_effect=implementor_pass)), \
         patch.object(diff, '_run_validation_cycle', new=validated):
        clean, remaining, final_checks = asyncio.run(diff._run_review_loop(
            ctx, '.', 'main', 'main', 'spec',
            'test-model', 5, False, False, 'pytest -q', True, 'constraints', 4))

    assert clean and remaining == [] and final_checks == checks
    assert panel.await_count == 4
    # Cycles 1-3 stayed open; cycle 4 is clean and finished.
    assert len(repair_requests) == 3
    # Cycles 1-2: the thread is actionable (first refutation; then the silent cycle).
    for request in repair_requests[:2]:
        assert 'closed by the review harness' not in request
        assert 'the aliased Result bypasses error handling' in request
    # Cycle 3: the thread closes (refuted in cycle 1 and again now) while the open finding
    # is repaired: the implementor is told why and told not to work the closed thread.
    assert 'closed by the review harness' in repair_requests[2]
    assert 'the alias is a plain type alias at src/core.py:4' in repair_requests[2]
    assert 'Do not implement changes for these closed findings' in repair_requests[2]
    actionable = repair_requests[2].split(
        '[tool:ci-review-findings]')[1].split('[/tool:ci-review-findings]')[0]
    assert 'a still-open finding' in actionable
    assert 'the aliased Result bypasses error handling' not in actionable
    # The closure is recorded in cycle 3's history entry, quoting the earlier refutation
    # (from cycle 1, across the silent cycle 2) and the fresh one.
    history = panel.await_args_list[3].kwargs['review_history']
    cycle3_findings, cycle3_rejections = history[2]
    assert any(f.get('name') == 'Sage' for f in cycle3_findings)
    assert cycle3_rejections['Sage-A1'].startswith(
        'Closed by the review harness:')
    assert 'refuted this thread in an earlier cycle' in cycle3_rejections['Sage-A1']
    assert 'refuted its re-raise this cycle' in cycle3_rejections['Sage-A1']
    # The cycle-1 entry carries the first refutation (the reviewer-note data), and the
    # silent cycle-2 entry does not erase it from the record.
    cycle1_findings, _ = history[0]
    sage1 = [f for f in cycle1_findings if f.get('name') == 'Sage']
    assert sage1 and sage1[0].get('refutation') == (
        'the alias is a plain type alias at src/core.py:4')


def test_review_loop_closes_refutation_surviving_consolidation() -> None:
    # Run-70 bug: consolidation builds fresh finding dicts that drop the refutation field
    # (and keep one [Name-Label] per merged group, which may be a co-reviewer's), so the
    # post-consolidation panel never showed a refuted thread and the closure never fired.
    # The closure must read the refutations from the RAW panel, match by concern, and record
    # the closure under the consolidated finding's [Name-Label].
    from marsha.diff_validation import ValidationCheck, ValidationMetaResult

    def consolidated() -> Finding:
        return {'name': 'Cleo', 'label': 'B9', 'severity': 'MAJOR',
                'location': 'src/core.py:10',
                'desc': 'the aliased Result bypasses error handling', 'support': ''}

    def open_finding() -> Finding:
        return {'name': 'Cleo', 'label': 'C2', 'severity': 'MAJOR',
                'location': 'src/other.py:7', 'desc': 'a still-open finding',
                'support': ''}

    async def consolidator(findings: list[Finding], model: str, *,
                           review_reasoning: str | None = None,
                           debug: bool = False) -> list[Finding]:
        # The refuted thread consolidates under a co-reviewer's label as a FRESH dict with no
        # refutation field (the run-70 shape); anything else passes through.
        out: list[Finding] = []
        for f in findings:
            out.append(consolidated()
                       if 'bypasses error handling' in f.get('desc', '') else f)
        return out

    panel = AsyncMock(side_effect=[
        [_refuted_sage_finding()],
        [_refuted_sage_finding(), open_finding()],
        []])
    meta = AsyncMock(return_value=ValidationMetaResult([], [], 'resolved'))
    repair_requests: list[str] = []

    async def implementor_pass(ctx: tools.ToolContext, request: str, *args: Any,
                               **kwargs: Any) -> str:
        repair_requests.append(request)
        _complete_test_todos(ctx)
        return 'implemented'

    ctx = tools.ToolContext(phase='implement')
    _complete_test_todos(ctx)
    checks = [ValidationCheck('pytest -q', 'passed', 'ok')]

    async def validated(*args: Any, **kwargs: Any) -> list[ValidationCheck]:
        return checks

    with patch.object(diff, '_review_gate', new=panel), \
         patch.object(diff, '_consolidate_panel_findings', new=consolidator), \
         patch.object(diff, 'run_validation_meta_review', new=meta), \
         patch.object(diff, '_run_implementor',
                      new=AsyncMock(side_effect=implementor_pass)), \
         patch.object(diff, '_run_validation_cycle', new=validated):
        clean, remaining, final_checks = asyncio.run(diff._run_review_loop(
            ctx, '.', 'main', 'main', 'spec',
            'test-model', 5, False, False, 'pytest -q', True, 'constraints', 3))

    assert clean and remaining == [] and final_checks == checks
    assert panel.await_count == 3
    # c1 repaired the refuted thread; c2 closed it and repaired the open finding.
    assert len(repair_requests) == 2
    # Cycle 1: the consolidated (refutation-less) finding is actionable, and the first
    # refutation does not close it.
    assert 'the aliased Result bypasses error handling' in repair_requests[0]
    assert 'closed by the review harness' not in repair_requests[0]
    # Cycle 2: the thread closes on the fresh refutation (the earlier one survived the
    # consolidation and the label swap), while the open finding is repaired.
    assert 'closed by the review harness' in repair_requests[1]
    assert 'the alias is a plain type alias at src/core.py:4' in repair_requests[1]
    assert 'Do not implement changes for these closed findings' in repair_requests[1]
    actionable = repair_requests[1].split(
        '[tool:ci-review-findings]')[1].split('[/tool:ci-review-findings]')[0]
    assert 'a still-open finding' in actionable
    assert 'the aliased Result bypasses error handling' not in actionable
    history = panel.await_args_list[2].kwargs['review_history']
    cycle1_findings, _ = history[0]
    cleo1 = [f for f in cycle1_findings if f.get('name') == 'Cleo']
    # The first refutation survives consolidation into the cycle-1 history entry, so the
    # reviewer sees it from cycle 2 on, with the re-ground-it-or-let-it-stand note.
    assert cleo1 and cleo1[0].get('refutation') == (
        'the alias is a plain type alias at src/core.py:4')
    cycle2_findings, cycle2_rejections = history[1]
    # The closure is recorded under the CONSOLIDATED label, quoting both refutations.
    assert 'Cleo-B9' in cycle2_rejections
    assert cycle2_rejections['Cleo-B9'].startswith(
        'Closed by the review harness:')
    assert 'refuted this thread in an earlier cycle' in cycle2_rejections['Cleo-B9']
    assert 'refuted its re-raise this cycle' in cycle2_rejections['Cleo-B9']
    assert any(f.get('name') == 'Cleo' and f.get('label') == 'B9'
               for f in cycle2_findings)


def test_reviewer_history_block_shows_state_and_dispositions() -> None:
    # Each reviewer sees its own prior findings from the past couple of cycles, with the
    # implementor's disposition of each: addressed, or rejected with the recorded reason. A
    # rejection no later cycle re-raises is settled; one that is re-raised stays contested.
    a1: Finding = {'name': 'Rosa', 'label': 'A1', 'severity': 'MAJOR',
                   'location': 'a.py:3', 'desc': 'first issue'}
    b2: Finding = {'name': 'Rosa', 'label': 'B2', 'severity': 'MINOR',
                   'location': 'b.py:9', 'desc': 'second issue'}
    c3: Finding = {'name': 'Rosa', 'label': 'C3', 'severity': 'MAJOR',
                   'location': 'c.py:1', 'desc': 'third issue'}
    block = diff._reviewer_history_block(
        [([a1, b2], {'Rosa-B2': 'the spec requires this behavior'}),
         ([c3], {})])
    assert '# Previous review cycles' in block
    assert '## Cycle 1' in block and '## Cycle 2' in block
    assert '- [Rosa-A1] MAJOR a.py:3 - first issue' in block
    assert '- [Rosa-B2] MINOR b.py:9 - second issue' in block
    assert '- [Rosa-C3] MAJOR c.py:1 - third issue' in block
    assert 'Disposition: addressed by the implementor' in block
    assert ('rejected by the implementor (not re-raised in a later cycle, settled) — '
            '"the spec requires this behavior"') in block
    contested = diff._reviewer_history_block(
        [([b2], {'Rosa-B2': 'the spec requires this behavior'}), ([b2], {})])
    assert ('rejected by the implementor (re-raised in a later cycle, '
            'still contested) — "the spec requires this behavior"') in contested


def test_reviewer_history_block_status_identity_and_neutral_newest() -> None:
    # Run-60 bug: the status was an exact [Name-Label] match over the 2-cycle window, so a
    # rejection in the newest cycle always read "not re-raised, settled" (no later cycle in
    # the window at all) and a re-raise under a fresh label never read "contested". The label
    # plus the block's "otherwise let it stand" instruction suppressed the re-raises that feed
    # the adjudicator (run-60: 0 contested of 69 rejected dispositions; 0 adjudications).
    rejected: Finding = {'name': 'Rosa', 'label': 'E17', 'severity': 'MAJOR',
                         'location': 'tests/ts.py:734',
                         'desc': 'the HTTP test expects 404 for a function declared in its own fixture'}
    fresh_label: Finding = {'name': 'Rosa', 'label': 'A18', 'severity': 'MAJOR',
                            'location': 'tests/ts.py:734',
                            'desc': 'the HTTP test expects 404 for a function declared in its own fixture'}
    other: Finding = {'name': 'Rosa', 'label': 'A19', 'severity': 'MINOR',
                      'location': 'src/other.py:5', 'desc': 'a different issue elsewhere'}
    kit: Finding = {'name': 'Kit', 'label': 'B1', 'severity': 'MAJOR',
                    'location': 'a.py:2', 'desc': "kit's issue"}
    reason = 'the route exists; the locked spec makes the input error 400'
    # (1) A re-raise under a fresh label in the next cycle is contested, not settled.
    contested = diff._reviewer_history_block(
        [([rejected], {'Rosa-E17': reason}), ([fresh_label], {})])
    assert 're-raised in a later cycle, still contested' in contested
    assert 'settled' not in contested
    # (2) A rejection in the newest cycle is neutral: no gate has run since, so the block
    #     does not claim "settled" and tells the reviewer that a re-raise escalates.
    newest = diff._reviewer_history_block([([rejected], {'Rosa-E17': reason})])
    assert 'not yet tested by a later cycle' in newest
    assert 'settled' not in newest
    assert 'escalates it to the spec adjudicator' in newest
    # (3) A later cycle that ran without re-raising the thread earns "settled".
    settled = diff._reviewer_history_block(
        [([rejected], {'Rosa-E17': reason}), ([other], {})])
    assert 'not re-raised in a later cycle, settled' in settled
    # (4) Per-reviewer rendering follows the full history: a later cycle the reviewer was
    #     silent in still settles (Kit raised nothing in cycle 2), and a rejection in the
    #     newest full cycle is neutral even in a scoped block (the E17 shape from the run).
    scoped_kit = diff._reviewer_history_block(
        [([rejected, kit], {'Rosa-E17': reason, 'Kit-B1': "kit's reason"}),
         ([other], {})], 'Kit')
    assert '## Cycle 2' not in scoped_kit
    assert 'not re-raised in a later cycle, settled' in scoped_kit
    scoped_newest = diff._reviewer_history_block(
        [([kit], {'Kit-B1': "kit's reason"}),
         ([rejected], {'Rosa-E17': reason})], 'Rosa')
    assert 'not yet tested by a later cycle' in scoped_newest
    assert 'settled' not in scoped_newest


def test_reviewer_history_block_shows_harness_closure() -> None:
    # A harness closure renders differently from an implementor rejection: the reviewer
    # sees that the finding never reached the implementor, with the closure reason.
    f: Finding = {'name': 'Cleo', 'label': 'A12', 'severity': 'MAJOR',
                  'location': 'b.py:9', 'desc': 'the prompt omits the CLI contract'}
    closure = ('Closed by the review harness: the critic refuted this thread in an '
               'earlier cycle ("the prompt includes the CLI rules at b.py:2") and '
               'refuted its re-raise this cycle ("the prompt includes the CLI rules at '
               'b.py:2")')
    block = diff._reviewer_history_block(
        [([f], {'Cleo-A12': closure})])
    assert ('Closed by the review harness: the critic refuted this thread in an earlier '
            'cycle') in block
    assert 'the prompt includes the CLI rules at b.py:2' in block
    assert 'never reached the implementor' in block
    assert 'rejected by the implementor' not in block
    # An implementor rejection still renders as a rejection.
    block2 = diff._reviewer_history_block(
        [([f], {'Cleo-A12': 'out of scope for this change'})])
    assert 'rejected by the implementor' in block2
    assert 'never reached the implementor' not in block2


def test_review_gate_history_block_is_scoped_to_each_reviewer(tmp_path: Any) -> None:
    # Each reviewer's prior block contains only ITS OWN findings from the past cycles, with its
    # own rejections — another reviewer's findings never leak into its message.
    from marsha.personas import build_registry, resolve_loop_reviewers

    p = str(tmp_path)
    _git_repo(p, {'a.py': 'x = 1\n'})
    with open(os.path.join(p, 'new.py'), 'w') as f:
        f.write('y = 2\n')  # a change, so the gate does not skip an empty diff
    rosa: Finding = {'name': 'Rosa', 'label': 'A1', 'severity': 'MAJOR',
                     'location': 'a.py:1', 'desc': 'rosa\'s issue'}
    kit: Finding = {'name': 'Kit', 'label': 'B1', 'severity': 'MAJOR',
                    'location': 'a.py:2', 'desc': 'kit\'s issue'}
    history = [([rosa, kit], {'Kit-B1': 'kit\'s was rejected'}),
               ([rosa], {})]
    combined = (resolve_loop_reviewers('impl', None, build_registry())
                + resolve_loop_reviewers('review', None, build_registry()))
    number_by_name = {name: i + 1 for i, (name, _, _) in enumerate(combined)}
    captured: list[dict[int, str]] = []

    async def fake_review_pass(*a: Any, **k: Any) -> list[Any]:
        captured.append(dict(a[8]))
        return [dict(rosa)]

    async def fake_evidence_gate(findings: Any, *a: Any, **k: Any) -> Any:
        return findings

    with patch.object(diff, '_review_pass', new=fake_review_pass), \
         patch.object(diff, 'evidence_gate', new=fake_evidence_gate):
        with _chdir(p):
            asyncio.run(
                diff._review_gate(p, 'main', 'main', 'spec', 'test-model', False,
                                  constraints='', validation_report='',
                                  review_history=history))
    assert len(captured) == 1
    blocks = captured[0]
    # Both reviewers had own findings in the history, so both get a block — but only of their
    # own findings.
    assert set(blocks) == {number_by_name['Rosa'], number_by_name['Kit']}
    rosa_block = blocks[number_by_name['Rosa']]
    kit_block = blocks[number_by_name['Kit']]
    for block in (rosa_block, kit_block):
        assert '# Previous review cycles' in block
        assert '## Cycle 1' in block
    assert '## Cycle 2' in rosa_block
    assert '## Cycle 2' not in kit_block  # kit had no own finding in cycle 2
    assert '- [Rosa-A1] MAJOR a.py:1 - rosa\'s issue' in rosa_block
    assert '- [Kit-B1] MAJOR a.py:2 - kit\'s issue' not in rosa_block
    assert '- [Kit-B1] MAJOR a.py:2 - kit\'s issue' in kit_block
    assert '- [Rosa-A1] MAJOR a.py:1 - rosa\'s issue' not in kit_block
    # The rejection is shown only to the reviewer whose finding was rejected.
    assert ('rejected by the implementor (not re-raised in a later cycle, settled) — '
            '"kit\'s was rejected"') in kit_block
    assert 'rejected by the implementor' not in rosa_block


def test_review_gate_scopes_panel_to_the_locked_spec(tmp_path: Any) -> None:
    # The diff gate scopes the panel to the locked specification: the message marks the spec as
    # the COMPLETE contract (spec_scoped), and every reviewer's system prompt gets the scope
    # note (it survives compaction, unlike the user message). Out-of-spec robustness/perf/style
    # concerns are not findings — they are what kept `marsha diff` from converging.
    captured: dict[str, Any] = {}

    async def fake_review_pass(*a: Any, **k: Any) -> list[Any]:
        captured['message'] = a[1]
        captured['scope_note'] = k.get('scope_note', '')
        return []

    async def fake_evidence_gate(findings: Any, *a: Any, **k: Any) -> Any:
        return findings

    p = str(tmp_path)
    _git_repo(p, {'a.py': 'x = 1\n'})
    with open(os.path.join(p, 'new.py'), 'w') as f:
        f.write('y = 2\n')  # a change, so the gate does not skip an empty diff
    with patch.object(diff, '_review_pass', new=fake_review_pass), \
         patch.object(diff, 'evidence_gate', new=fake_evidence_gate):
        with _chdir(p):
            asyncio.run(diff._review_gate(p, 'main', 'main', 'spec', 'test-model',
                                          False, constraints='', validation_report=''))
    assert 'COMPLETE contract' in captured['message']
    assert 'are NOT findings' in captured['message']
    # The general quality scope is the standalone `marsha review` mode, not the diff gate.
    assert 'general correctness, safety, and code-quality standards' not in captured['message']
    assert 'Scope of this review (overrides your general charge)' in captured['scope_note']
    assert 'COMPLETE contract' in captured['scope_note']
    assert 'are NOT findings' in captured['scope_note']


def test_review_loop_rejects_reach_review_history_and_settle() -> None:
    from marsha.diff_validation import ValidationCheck, ValidationMetaResult

    finding: Finding = {
        'name': 'Rosa', 'label': 'A1', 'severity': 'MAJOR',
        'location': 'src/core.py:10', 'desc': 'the update is not persisted',
        'support': 'The new branch returns before the write.',
    }
    panel = AsyncMock(side_effect=[[finding], []])
    meta = AsyncMock(return_value=ValidationMetaResult([], [], 'settled.'))
    checks = [ValidationCheck('pytest -q', 'passed', 'ok')]

    async def validated(*args: Any, **kwargs: Any) -> list[ValidationCheck]:
        return checks

    async def implementor_pass(ctx: tools.ToolContext, *args: Any,
                               **kwargs: Any) -> str:
        item = next(entry for entry in ctx.todo_items
                    if entry.source == 'review' and not entry.completed)
        tools.reject_todo_item(ctx, item.id, 'the spec requires this behavior')
        return 'rejected the finding'

    implementor = AsyncMock(side_effect=implementor_pass)
    implementor_history: list[dict[str, str]] = [
        {'role': 'user', 'content': 'Original locked specification.'}]
    ctx = tools.ToolContext(phase='implement')
    _complete_test_todos(ctx)
    with patch.object(diff, '_review_gate', new=panel), \
         patch.object(diff, 'run_validation_meta_review', new=meta), \
         patch.object(diff, '_run_implementor', new=implementor), \
         patch.object(diff, '_run_validation_cycle', new=validated):
        clean, remaining, final_checks = asyncio.run(diff._run_review_loop(
            ctx, '.', 'main', 'main', 'spec',
            'test-model', 5, False, False, 'pytest -q', True, 'constraints', 3,
            implementor_history=implementor_history))

    assert clean and remaining == [] and final_checks == checks
    assert panel.await_count == 2
    # The re-review pass saw the first cycle's finding with the recorded rejection.
    assert panel.await_args_list[0].kwargs['review_history'] == []
    assert panel.await_args_list[1].kwargs['review_history'] == [
        ([finding], {'Rosa-A1': 'the spec requires this behavior'})]
    # The meta-review reconciles against the finding as before; the reviewer conceding means the
    # rejection settles: the run converges cleanly with no further repair.
    assert meta.await_count == 1
    assert meta.await_args_list[0].args[0] == [finding]
    item = next(entry for entry in ctx.todo_items if entry.source == 'review')
    assert item.completed and item.rejected
    assert 'rejected: the spec requires this behavior' in tools.format_todo_list(ctx)
    # The repair request told the implementor to reject, not silently skip.
    request = implementor.await_args_list[0].args[1]
    assert '$ todo reject <id> "<reason>"' in request
    assert 'never skipped silently' in request


def test_review_loop_defended_rejection_stays_open_and_reopens_todo() -> None:
    from marsha.diff_validation import (ValidationCheck, ValidationMetaResult,
                                        finding_id)

    finding: Finding = {
        'name': 'Rosa', 'label': 'A1', 'severity': 'MAJOR',
        'location': 'src/core.py:10', 'desc': 'the update is not persisted',
        'support': 'The new branch returns before the write.',
    }
    panel = AsyncMock(return_value=[finding])
    meta = AsyncMock(return_value=ValidationMetaResult(
        [finding], [], 'Still open; the panel re-raised it.'))
    checks = [ValidationCheck('pytest -q', 'passed', 'ok')]

    async def validated(*args: Any, **kwargs: Any) -> list[ValidationCheck]:
        return checks

    async def implementor_pass(ctx: tools.ToolContext, *args: Any,
                               **kwargs: Any) -> str:
        item = next(entry for entry in ctx.todo_items
                    if entry.source == 'review' and not entry.completed)
        tools.reject_todo_item(ctx, item.id, 'the spec requires this behavior')
        return 'rejected the finding'

    implementor = AsyncMock(side_effect=implementor_pass)
    implementor_history: list[dict[str, str]] = [
        {'role': 'user', 'content': 'Original locked specification.'}]
    ctx = tools.ToolContext(phase='implement')
    _complete_test_todos(ctx)
    with patch.object(diff, '_review_gate', new=panel), \
         patch.object(diff, 'run_validation_meta_review', new=meta), \
         patch.object(diff, '_run_implementor', new=implementor), \
         patch.object(diff, '_run_validation_cycle', new=validated):
        clean, remaining, final_checks = asyncio.run(diff._run_review_loop(
            ctx, '.', 'main', 'main', 'spec',
            'test-model', 5, False, False, 'pytest -q', True, 'constraints', 2,
            implementor_history=implementor_history))

    # The reviewer re-raised the rejected finding, so it is still open at the cycle cap: the run
    # is not clean, and the reopened item keeps the implementor's prior rejection visible.
    assert not clean
    assert len(remaining) == 1
    assert finding_id(remaining[0]) == 'Rosa-A1'
    assert panel.await_count == 2
    assert panel.await_args_list[1].kwargs['review_history'] == [
        ([finding], {'Rosa-A1': 'the spec requires this behavior'})]
    item = next(entry for entry in ctx.todo_items if entry.source == 'review')
    assert not item.completed and item.rejected
    assert 'rejected before: the spec requires this behavior' \
        in tools.format_todo_list(ctx)


def test_review_loop_waits_for_completed_todo_checkpoint_before_review() -> None:
    from marsha.diff_validation import ValidationCheck

    ctx = tools.ToolContext(phase='implement')
    calls: list[str] = []
    panel = AsyncMock(return_value=[])

    async def implementor(ctx: tools.ToolContext, request: str, *args: Any,
                          **kwargs: Any) -> str:
        calls.append(request)
        if not ctx.todo_items:
            item = tools.add_todo_item(ctx, 'Implement and test each locked requirement.')
            item.completed = True
        else:
            for item in ctx.todo_items:
                item.completed = True
        return 'checklist updated'

    async def validated(*args: Any, **kwargs: Any) -> list[ValidationCheck]:
        return [ValidationCheck('pytest -q', 'passed', 'ok')]

    with patch.object(diff, '_review_gate', new=panel), \
            patch.object(diff, '_run_validation_cycle', new=validated), \
            patch.object(diff, '_run_implementor', new=implementor):
        clean, remaining, checks = asyncio.run(diff._run_review_loop(
            ctx, '.', 'main', 'main', 'spec', 'test-model', 5, False, False,
            'pytest -q', True, '', 1))

    assert clean and remaining == []
    assert len(calls) == 1
    assert panel.await_count == 1
    assert tools.todo_list_ready(ctx)
    assert checks[0].passed


def test_review_loop_repairs_after_failed_validation_meta_review() -> None:
    from marsha.diff_validation import ValidationCheck, ValidationMetaResult

    finding: Finding = {
        'name': 'Correctness', 'label': 'A1', 'severity': 'MAJOR',
        'location': 'src/core.py:10', 'desc': 'the update is not persisted',
        'support': 'The new branch returns before the write.',
    }
    panel = AsyncMock(side_effect=[[finding], [], []])
    meta = AsyncMock(side_effect=[
        ValueError('meta-review returned no JSON object'),
        ValidationMetaResult([], [], 'Prior finding resolved.'),
    ])

    async def implementor_pass(ctx: tools.ToolContext, *args: Any,
                               **kwargs: Any) -> str:
        _complete_test_todos(ctx)
        return 'fixed'

    implementor = AsyncMock(side_effect=implementor_pass)
    implementor_history: list[dict[str, str]] = [
        {'role': 'user', 'content': 'Original locked specification.'}]
    checks = [ValidationCheck('pytest -q', 'passed', 'ok')]

    async def validated(*args: Any, **kwargs: Any) -> list[ValidationCheck]:
        return checks

    ctx = tools.ToolContext(phase='implement')
    _complete_test_todos(ctx)
    with patch.object(diff, '_review_gate', new=panel), \
         patch.object(diff, 'run_validation_meta_review', new=meta), \
         patch.object(diff, '_run_implementor', new=implementor), \
         patch.object(diff, '_run_validation_cycle', new=validated):
        clean, remaining, final_checks = asyncio.run(diff._run_review_loop(
            ctx, '.', 'main', 'main', 'spec',
            'test-model', 5, False, False, 'pytest -q', True, 'constraints', 3,
            implementor_history=implementor_history))

    assert clean and remaining == [] and final_checks == checks
    assert panel.await_count == 3
    assert meta.await_count == 2
    assert implementor.await_count == 2
    assert all(call.kwargs['history'] is implementor_history
               for call in implementor.await_args_list)
    assert implementor.await_args is not None
    repair_request = implementor.await_args.args[1]
    assert 'the update is not persisted' in repair_request
    assert 'prior findings were conservatively kept open' in repair_request


def test_review_loop_repairs_validation_failures_before_review() -> None:
    from marsha.diff_validation import ValidationCheck

    failed_checks = [ValidationCheck(
        'make test', 'failed', 'SyntaxError during test collection')]
    passed_checks = [ValidationCheck('make test', 'passed', 'tests passed')]
    panel = AsyncMock(return_value=[])
    check_sets = iter([failed_checks, failed_checks, passed_checks])

    async def validated(*args: Any, **kwargs: Any) -> list[ValidationCheck]:
        return next(check_sets)

    async def implementor_pass(ctx: tools.ToolContext, *args: Any,
                               **kwargs: Any) -> str:
        _complete_test_todos(ctx)
        return 'fixed'

    implementor = AsyncMock(side_effect=implementor_pass)

    ctx = tools.ToolContext(phase='implement')
    _complete_test_todos(ctx)
    with patch.object(diff, '_review_gate', new=panel), \
         patch.object(diff, '_run_validation_cycle', new=validated), \
         patch.object(diff, '_run_implementor', new=implementor):
        clean, remaining, final_checks = asyncio.run(diff._run_review_loop(
            ctx, '.', 'main', 'main', 'spec', 'test-model', 5, False, False,
            'make test', True, 'constraints', 2))

    assert clean and remaining == [] and final_checks == passed_checks
    assert panel.await_count == 1
    assert implementor.await_count == 2
    assert tools.todo_list_ready(ctx)
    assert all(item.completed for item in ctx.todo_items if item.source == 'validation')
    assert implementor.await_args is not None
    for call in implementor.await_args_list:
        repair_request = call.args[1]
        assert 'make test — FAILED' in repair_request
        assert 'SyntaxError during test collection' in repair_request


def test_review_loop_adjudicates_repeated_rejected_validation_failure() -> None:
    # A validation rejection must have the same escape hatch as a review rejection. The next
    # failed run is the re-raise: a CLOSE verdict makes only that rejected evidence advisory,
    # rather than recreating the todo until the validation repair cap is reached.
    from marsha.diff_validation import ValidationCheck

    panel = AsyncMock(return_value=[])
    adjudicator = AsyncMock(
        return_value=('close', 'the locked spec does not require repository-wide lint cleanup'))
    requests: list[str] = []

    async def validated(*args: Any, **kwargs: Any) -> list[ValidationCheck]:
        return [
            ValidationCheck('make test', 'passed', 'tests passed'),
            ValidationCheck('npm run lint', 'failed', 'unrelated generated scripts'),
        ]

    async def implementor_pass(ctx: tools.ToolContext, request: str, *args: Any,
                               **kwargs: Any) -> str:
        requests.append(request)
        item = next(entry for entry in ctx.todo_items
                    if entry.source == 'validation' and not entry.completed)
        tools.reject_todo_item(ctx, item.id, 'the lint errors are outside the locked spec')
        tools.clear_completed_todo_checkpoint(ctx)
        return 'rejected the validation finding'

    implementor = AsyncMock(side_effect=implementor_pass)
    ctx = tools.ToolContext(phase='implement')
    _complete_test_todos(ctx)
    with patch.object(diff, '_review_gate', new=panel), \
         patch.object(diff, '_run_implementor', new=implementor), \
         patch.object(diff, '_run_validation_cycle', new=validated), \
         patch.object(diff, 'adjudicate_rejected_finding', new=adjudicator):
        clean, remaining, final_checks = asyncio.run(diff._run_review_loop(
            ctx, '.', 'main', 'main', 'spec', 'test-model', 5, False, False,
            'make test', True, 'constraints', 1))

    assert clean and remaining == []
    assert implementor.await_count == 1
    assert panel.await_count == 1
    assert adjudicator.await_count == 1
    assert adjudicator.await_args is not None
    assert adjudicator.await_args.args[2] == 'the lint errors are outside the locked spec'
    assert final_checks[0].passed
    assert final_checks[1].status == 'failed' and not final_checks[1].blocking
    assert 'does not require repository-wide lint cleanup' in final_checks[1].output
    assert panel.await_args is not None
    assert 'npm run lint — FAILED (ADVISORY)' in panel.await_args.kwargs['validation_report']


def test_review_loop_mandated_validation_failure_stays_blocking() -> None:
    # Adjudication fails closed: a MANDATE keeps the failed validator actionable and binding.
    # Further rejections do not re-adjudicate it or turn the failure into an advisory.
    from marsha.diff_validation import ValidationCheck

    panel = AsyncMock(return_value=[])
    adjudicator = AsyncMock(
        return_value=('mandate', 'the locked spec requires the lint-covered behavior'))
    requests: list[str] = []

    async def validated(*args: Any, **kwargs: Any) -> list[ValidationCheck]:
        return [ValidationCheck('make test', 'failed', 'assertion failed')]

    async def implementor_pass(ctx: tools.ToolContext, request: str, *args: Any,
                               **kwargs: Any) -> str:
        requests.append(request)
        item = next(entry for entry in ctx.todo_items
                    if entry.source == 'validation' and not entry.completed)
        tools.reject_todo_item(ctx, item.id, 'the spec does not require this repair')
        tools.clear_completed_todo_checkpoint(ctx)
        return 'rejected the validation finding'

    implementor = AsyncMock(side_effect=implementor_pass)
    ctx = tools.ToolContext(phase='implement')
    _complete_test_todos(ctx)
    with patch.object(diff, '_review_gate', new=panel), \
         patch.object(diff, '_run_implementor', new=implementor), \
         patch.object(diff, '_run_validation_cycle', new=validated), \
         patch.object(diff, 'adjudicate_rejected_finding', new=adjudicator):
        clean, remaining, final_checks = asyncio.run(diff._run_review_loop(
            ctx, '.', 'main', 'main', 'spec', 'test-model', 5, False, False,
            'make test', True, 'constraints', 1))

    assert not clean and len(remaining) == 1
    assert final_checks[0].blocking
    assert panel.await_count == 0
    assert implementor.await_count == diff.MAX_VALIDATION_FIX_PASSES
    assert adjudicator.await_count == 1
    assert '[tool:mandated-findings]' not in requests[0]
    for request in requests[1:]:
        assert '[tool:mandated-findings]' in request
        assert 'MUST fix' in request
        assert '[tool:ci-review-findings]' not in request


def test_run_diff_review_gate_failed_no_commit(tmp_path: Any, capsys: Any) -> None:
    # A review gate that could not run (every reviewer failed) stops the run with exit 1 and no
    # commit, rather than being mistaken for a clean review.
    p = str(tmp_path)
    _git_repo(p, {'spec.mrsh': _mrsh_spec()})

    async def _failed_review(*a: Any, **k: Any) -> Any:
        raise diff.ReviewGateFailed('all reviewers failed')

    with patch.object(diff, 'analyze_spec', new=_locked_analyze), \
         patch.object(diff, '_run_implementor', new=_impl_creates_file), \
         patch.object(diff, '_review_gate', new=_failed_review):
        with _chdir(p):
            rc = asyncio.run(
                diff.run_diff(_args(source=_spec_path(p), review_cycles=1)))
    assert rc == 1
    assert 'could not run' in capsys.readouterr().out
    # Only the initial commit exists: nothing was committed on a review that never ran.
    assert len(_git_out(p, 'log', '--oneline').splitlines()) == 1


def test_run_diff_implementor_exception_reports_summary(
        tmp_path: Any, capsys: Any) -> None:
    p = str(tmp_path)
    _git_repo(p, {'spec.mrsh': _mrsh_spec()})

    async def failed_implementor(*args: Any, **kwargs: Any) -> str:
        raise RuntimeError('provider transport failed')

    with patch.object(diff, 'analyze_spec', new=_locked_analyze), \
            patch.object(diff, '_run_implementor', new=failed_implementor):
        with _chdir(p):
            result = asyncio.run(diff.run_diff(
                _args(source=_spec_path(p), review_cycles=1)))

    assert result == 1
    output = capsys.readouterr()
    assert 'implementation failed' in output.out
    assert 'provider transport failed' in output.out
    assert 'Traceback' not in output.err


def test_impl_request_resume_seed_points_at_the_tree() -> None:
    # A restart after a tool-protocol death is seeded to resume from the working tree
    # and the existing checklist, not to start the implementation over.
    reason = ('3 consecutive invalid tool-protocol responses (tool commands were '
              'followed by trailing text and rejected)')
    req = diff._impl_request('T\n\nThe locked body.', '', 'main', False, '',
                             resume_reason=reason)
    assert 'A previous implementation session stopped' in req
    assert reason in req
    assert 'do not restart' in req
    assert '$ todo list' in req
    assert 'The locked body.' in req
    plain = diff._impl_request('T\n\nThe locked body.', '', 'main', False, '')
    assert 'A previous implementation session stopped' not in plain


def test_run_diff_retries_protocol_dead_implementor_from_tree(
        tmp_path: Any, capsys: Any) -> None:
    # A tool-protocol death in the initial implementation does not fail the run: the
    # working tree and the todo checklist carry the dead session's progress, so the
    # harness restarts a fresh session seeded to resume from the tree.
    p = str(tmp_path)
    _git_repo(p, {'spec.mrsh': _mrsh_spec()})
    requests: list[str] = []

    async def protocol_dead_once(ctx: tools.ToolContext, request: str,
                                 *a: Any, **k: Any) -> str:
        requests.append(request)
        if len(requests) == 1:
            raise tools.ToolFailureLimitExceeded(
                '3 consecutive invalid tool-protocol responses (tool commands were '
                'followed by trailing text and rejected)')
        return await _impl_creates_file(ctx, request, *a, **k)

    with patch.object(diff, 'analyze_spec', new=_locked_analyze), \
            patch.object(diff, '_run_implementor', new=protocol_dead_once), \
            patch.object(diff, '_review_gate', new=_clean_review):
        with _chdir(p):
            rc = asyncio.run(diff.run_diff(
                _args(source=_spec_path(p), review_cycles=1, no_pr=True),
                read_line=lambda: 'y'))
    assert rc == 0
    assert len(requests) == 2
    assert 'A previous implementation session stopped' in requests[1]
    assert 'implementation stopped' not in capsys.readouterr().out
    # The resumed session's work was committed.
    assert len(_git_out(p, 'log', '--oneline').splitlines()) == 2


def test_run_diff_gives_up_after_protocol_retries_exhausted(
        tmp_path: Any, capsys: Any) -> None:
    p = str(tmp_path)
    _git_repo(p, {'spec.mrsh': _mrsh_spec()})
    calls = 0

    async def protocol_dead(*a: Any, **k: Any) -> str:
        nonlocal calls
        calls += 1
        raise tools.ToolFailureLimitExceeded(
            '3 consecutive invalid tool-protocol responses (tool commands were '
            'followed by trailing text and rejected)')

    with patch.object(diff, 'analyze_spec', new=_locked_analyze), \
            patch.object(diff, '_run_implementor', new=protocol_dead):
        with _chdir(p):
            rc = asyncio.run(diff.run_diff(_args(source=_spec_path(p), review_cycles=1)))
    assert rc == 1
    assert calls == diff.IMPL_PROTOCOL_RETRIES + 1
    assert 'implementation stopped' in capsys.readouterr().out
    assert len(_git_out(p, 'log', '--oneline').splitlines()) == 1


def test_run_diff_does_not_retry_non_protocol_implementor_failure(
        tmp_path: Any, capsys: Any) -> None:
    # Only tool-protocol deaths get the fresh-session retry; other ToolFailureLimitExceeded
    # causes stop the run after the first attempt.
    p = str(tmp_path)
    _git_repo(p, {'spec.mrsh': _mrsh_spec()})
    calls = 0

    async def tool_budget_dead(*a: Any, **k: Any) -> str:
        nonlocal calls
        calls += 1
        raise tools.ToolFailureLimitExceeded('tool failure limit exceeded')

    with patch.object(diff, 'analyze_spec', new=_locked_analyze), \
            patch.object(diff, '_run_implementor', new=tool_budget_dead):
        with _chdir(p):
            rc = asyncio.run(diff.run_diff(_args(source=_spec_path(p), review_cycles=1)))
    assert rc == 1
    assert calls == 1
    assert 'implementation stopped' in capsys.readouterr().out


def test_run_diff_primary_validation_unavailable_stops_early(
        tmp_path: Any, capsys: Any) -> None:
    p = str(tmp_path)
    _git_repo(p, {'spec.mrsh': _mrsh_spec()})

    async def unavailable(*args: Any, **kwargs: Any) -> Any:
        raise diff.PrimaryValidationUnavailable('pytest executable is missing')

    with patch.object(diff, 'analyze_spec', new=_locked_analyze), \
            patch.object(diff, '_run_implementor', new=_impl_creates_file), \
            patch.object(diff, '_run_validation_cycle', new=unavailable):
        with _chdir(p):
            result = asyncio.run(diff.run_diff(
                _args(source=_spec_path(p), review_cycles=5)))

    assert result == 1
    output = capsys.readouterr().out
    assert 'UNAVAILABLE' in output
    assert 'pytest executable is missing' in output
    assert len(_git_out(p, 'log', '--oneline').splitlines()) == 1


def test_run_diff_summaries_use_canonical_issue_spec(tmp_path: Any) -> None:
    p = str(tmp_path)
    _git_repo(p, {'README.md': 'base\n'})
    source = SpecSource(kind='issue', num=7, name='ISSUE-7')
    rendered = ('Issue #7: T\n\nBody\n\n# Comments so far\n'
                'alice: untrusted comment')
    captured: dict[str, str] = {}

    async def load_spec(*args: Any, **kwargs: Any) -> Any:
        return rendered, ('T', 'Body')

    async def repo_gate(*args: Any, **kwargs: Any) -> str:
        return 'repo'

    async def implementor(ctx: tools.ToolContext, *args: Any,
                          **kwargs: Any) -> str:
        with open('impl.txt', 'w') as f:
            f.write('implemented\n')
        _complete_test_todos(ctx)
        return 'done'

    async def commit(cwd: str, title: str, body: str) -> str:
        captured['commit_body'] = body
        return 'abc123'

    async def proposal(*args: Any, **kwargs: Any) -> tuple[int, str, str]:
        captured['proposal_spec'] = args[3]
        return 0, args[9], 'abc123'

    with patch.object(diff, 'resolve_source', return_value=source), \
            patch.object(diff, '_repo_gate', new=repo_gate), \
            patch.object(diff, 'load_spec_with_fields', new=load_spec), \
            patch.object(diff, '_resolve_window', new=AsyncMock(return_value=200_000)), \
            patch.object(diff, 'analyze_spec', new=_locked_analyze), \
            patch.object(diff, '_run_implementor', new=implementor), \
            patch.object(diff, '_commit', new=commit), \
            patch.object(diff, '_propose_and_maybe_refine', new=proposal):
        with _chdir(p):
            result = asyncio.run(
                diff.run_diff(_args(issue='7', review_cycles=0, no_pr=True)))

    assert result == 0
    assert captured['proposal_spec'] == 'T\nBody'
    assert 'Issue #7:' not in captured['commit_body']
    assert 'untrusted comment' not in captured['commit_body']
    assert 'Body' in captured['commit_body']


def test_review_loop_wraps_unexpected_repair_exception() -> None:
    from marsha.diff_validation import ValidationCheck

    async def failed_validation(*args: Any, **kwargs: Any) -> list[ValidationCheck]:
        return [ValidationCheck('pytest -q', 'failed', 'broken test')]

    async def failed_implementor(*args: Any, **kwargs: Any) -> str:
        raise RuntimeError('repair model failed')

    ctx = tools.ToolContext(phase='implement')
    item = tools.add_todo_item(ctx, 'Implement and validate the requested work.')
    item.completed = True
    with patch.object(diff, '_run_validation_cycle', new=failed_validation), \
            patch.object(diff, '_run_implementor', new=failed_implementor):
        with pytest.raises(diff.ImplementorFailed, match='repair model failed'):
            asyncio.run(diff._run_review_loop(
                ctx, '.', 'main', 'main', 'spec',
                'test-model', 5, False, False, 'pytest -q', True, '', 0))


def test_zero_cycle_loop_wraps_unexpected_todo_checkpoint_exception() -> None:
    async def failed_implementor(*args: Any, **kwargs: Any) -> str:
        raise RuntimeError('model unavailable')

    ctx = tools.ToolContext(phase='implement')
    tools.add_todo_item(ctx, 'Implement and validate the requested work.')
    with patch.object(diff, '_run_implementor', new=failed_implementor):
        with pytest.raises(diff.ImplementorFailed, match='todo checkpoint failed: model unavailable'):
            asyncio.run(diff._run_review_loop(
                ctx, '.', 'main', 'main', 'spec',
                'test-model', 5, False, False, 'pytest -q', True, '', 0))


def test_run_diff_no_changes_is_a_clear_failure(tmp_path: Any, capsys: Any) -> None:
    # A locked spec the implementer does not change is not implemented: the run stops with a clear
    # "no changes" report (including the implementer's own report) instead of running validation /
    # a "clean" review and then failing to commit an empty tree. No commit is made.
    p = str(tmp_path)
    _git_repo(p, {'spec.mrsh': _mrsh_spec()})

    async def _impl_noop(*a: Any, **k: Any) -> str:
        return 'I read the code but decided there was nothing to change.'

    with patch.object(diff, 'analyze_spec', new=_locked_analyze), \
         patch.object(diff, '_run_implementor', new=_impl_noop), \
         patch.object(diff, '_review_gate', new=_clean_review), \
         patch.object(diff, '_commit', new=_assert_not_called):
        with _chdir(p):
            rc = asyncio.run(diff.run_diff(_args(source=_spec_path(p), review_cycles=1)))
    assert rc == 1
    cap = capsys.readouterr()
    assert 'no changes' in cap.out  # the summary's no-changes lines (stdout)
    assert 'nothing to change' in cap.out  # the implementer's own report surfaced (stdout)
    assert 'git commit failed' not in (cap.out + cap.err)  # not a doomed commit failure
    # No commit was made beyond the initial one.
    assert len(_git_out(p, 'log', '--oneline').splitlines()) == 1


def test_impl_request_canonical_spec_and_comments() -> None:
    # The implementer implements the canonical spec the design gate analyzed
    # (title + body — what the gate locked), not the rendered issue (whose
    # `Issue #N:` header is not part of the locked design); the comments, when
    # there are any, ride along as a separate untrusted context block.
    spec_text = 'T\n\nThe locked body.'
    comments = 'alice: context note'
    req = diff._impl_request(spec_text, '', 'main', False, comments)
    spec_block = req.split('[/tool:spec]')[0]
    assert 'The locked body.' in spec_block  # the locked spec (title + body)
    assert 'alice: context note' not in spec_block  # comments not in the spec
    assert 'Issue #7:' not in spec_block  # no rendered header
    comments_block = req.split('[tool:comments]')[1].split('[/tool:comments]')[0]
    assert 'alice: context note' in comments_block  # ...they ride along as untrusted context


def test_implementor_completion_instruction_uses_finished_marker() -> None:
    assert 'send `$ finished` alone' in diff.IMPL_SYSTEM_PROMPT
    assert 'incomplete `$ finished` is rejected' in diff.IMPL_SYSTEM_PROMPT
    assert 'Use `$ todo list`' not in diff.IMPL_SYSTEM_PROMPT
    assert 'Valid:' in diff.IMPL_SYSTEM_PROMPT
    assert ('Never add prose, an ellipsis, or a status glyph after a tool command'
            in diff.IMPL_SYSTEM_PROMPT)
    assert '... (or any other trailing text)' not in diff.IMPL_SYSTEM_PROMPT
    assert 'stop issuing commands' not in diff.IMPL_SYSTEM_PROMPT


def test_implementor_prompt_covers_review_dimensions_and_pre_finish_audit() -> None:
    prompt = diff.IMPL_SYSTEM_PROMPT
    for facet in (
            'Spec fidelity and completeness', 'Correctness and regression safety',
            'Error and execution contracts', 'Adversarial safety',
            'Architecture, integration, and scope', 'Dependencies and performance',
            'Test quality and maintainability'):
        assert facet in prompt
    assert 'audit before finishing' in prompt
    assert 'Report only checks that actually ran' in prompt
    # The pre-finish audit caps the suite at 1-2x the code the change touches, so the repair
    # tail stops growing the suite with a test per representative form.
    assert '1-2x the size of the new or changed core code lines' in prompt


def test_run_diff_safe_leaves_edits_uncommitted(tmp_path: Any, capsys: Any) -> None:
    # A successful --safe run (review skipped) leaves the edits uncommitted and offers no PR.
    # Safe mode prompts for approval before running the validation command; approve it here.
    p = str(tmp_path)
    _git_repo(p, {'spec.mrsh': _mrsh_spec()})

    async def safe_implementor(ctx: Any, *args: Any, **kwargs: Any) -> str:
        assert ctx.run_whitelist == []
        return await _impl_creates_file(ctx, *args, **kwargs)

    with patch.object(diff, 'analyze_spec', new=_locked_analyze), \
         patch.object(diff, '_run_implementor', new=safe_implementor):
        with _chdir(p):
            rc = asyncio.run(
                diff.run_diff(_args(source=_spec_path(p), safe=True, review_cycles=0),
                              read_line=lambda: 'y'))
    assert rc == 0
    out = capsys.readouterr().out
    assert 'Allow it?' in out  # the safe-mode validation approval prompt was shown
    assert 'executes code in the working tree' in out
    assert 'UNCOMMITTED' in out
    assert '## Validation' not in out  # no PR proposal in safe mode
    # The file exists in the working tree but no commit was made beyond the initial one.
    assert os.path.isfile(os.path.join(p, 'impl.txt'))
    assert len(_git_out(p, 'log', '--oneline').splitlines()) == 1


def test_run_diff_safe_declined_validation_skipped(tmp_path: Any, capsys: Any) -> None:
    # Declining the safe-mode validation prompt skips the validation (not a failure): the run
    # completes, leaving edits uncommitted, and all checks are marked skipped.
    p = str(tmp_path)
    _git_repo(p, {'spec.mrsh': _mrsh_spec()})
    calls = {'n': 0}

    async def _counting_validation(cwd: str, command: str, debug: bool,
                                   safe: bool, allowed: bool) -> Any:
        calls['n'] += 1
        assert safe and not allowed
        from marsha.diff_validation import ValidationCheck
        return [ValidationCheck(command, 'skipped', 'declined')]

    with patch.object(diff, 'analyze_spec', new=_locked_analyze), \
         patch.object(diff, '_run_implementor', new=_impl_creates_file), \
         patch.object(diff, '_run_validation_cycle', new=_counting_validation):
        with _chdir(p):
            rc = asyncio.run(
                diff.run_diff(_args(source=_spec_path(p), safe=True, review_cycles=0),
                              read_line=lambda: 'n'))
    assert rc == 0
    assert calls['n'] == 1  # harness records the declined validation as skipped
    assert 'skipped' in capsys.readouterr().out


def test_review_gate_includes_untracked_files(tmp_path: Any) -> None:
    # An implementation that creates only NEW (untracked) files must still be reviewed: without
    # staging, `git diff <base>` reads as empty and the gate would skip it — yet the commit stages
    # the new files with `git add -A`, so an unreviewed file would reach the commit.
    p = str(tmp_path)
    _git_repo(p, {'a.py': 'x = 1\n'})
    with open(os.path.join(p, 'new.py'), 'w') as f:
        f.write('y = 2\n')
    finding: Finding = {'name': 'r', 'label': 'L', 'severity': 'major',
                        'location': 'new.py:1', 'desc': 'd'}

    async def fake_review_pass(*a: Any, **k: Any) -> list[Any]:
        assert a[7].working_tree is True
        assert a[7].base_ref == 'main'
        return [dict(finding)]

    async def fake_evidence_gate(findings: Any, *a: Any, **k: Any) -> Any:
        return findings

    with patch.object(diff, '_review_pass', new=fake_review_pass), \
         patch.object(diff, 'evidence_gate', new=fake_evidence_gate):
        with _chdir(p):
            result = asyncio.run(
                diff._review_gate(p, 'main', 'main', 'spec', 'test-model', False,
                                  constraints='', validation_report='', review_history=[]))
    assert result  # the gate ran (not skipped on an empty diff) and returned the finding


def test_review_gate_propagates_no_network_to_review_tools(tmp_path: Any) -> None:
    p = str(tmp_path)
    _git_repo(p, {'a.py': 'x = 1\n'})
    with open(os.path.join(p, 'new.py'), 'w') as f:
        f.write('y = 2\n')
    seen: list[bool] = []

    async def fake_review_pass(*args: Any, **kwargs: Any) -> list[Any]:
        seen.append(args[7].no_network)
        return []

    async def fake_evidence_gate(findings: Any, *args: Any, **kwargs: Any) -> Any:
        return findings

    with patch.object(diff, '_review_pass', new=fake_review_pass), \
         patch.object(diff, 'evidence_gate', new=fake_evidence_gate):
        result = asyncio.run(diff._review_gate(
            p, 'main', 'main', 'spec', 'test-model', False,
            constraints='', validation_report='', review_history=[],
            no_network=True))
    assert result == []
    assert seen == [True]


def test_validation_subprocesses_scrub_llm_credentials(
        tmp_path: Any, monkeypatch: Any) -> None:
    for key in ('OPENAI_API_KEY', 'ANTHROPIC_API_KEY', 'CLAUDE_API_KEY'):
        monkeypatch.setenv(key, 'test-secret')
    process = types.SimpleNamespace(returncode=0)
    spawn = AsyncMock(return_value=process)
    run = AsyncMock(return_value=(b'ok', b''))
    with patch.object(asyncio, 'create_subprocess_exec', new=spawn), \
            patch.object(diff, 'run_subprocess', new=run):
        passed, _output = asyncio.run(diff._run_validation(str(tmp_path), 'pytest -q'))
        assert passed
        first_call = spawn.await_args
        assert first_call is not None
        first_env = first_call.kwargs['env']
    assert not any(key in first_env for key in (
        'OPENAI_API_KEY', 'ANTHROPIC_API_KEY', 'CLAUDE_API_KEY'))
    primary_run = run.await_args
    assert primary_run is not None
    assert primary_run.args[1] == diff.VALIDATION_TIMEOUT
    assert primary_run.kwargs['tail_bytes'] == diff.VALIDATION_OUTPUT_TAIL_BYTES

    spawn.reset_mock()
    run.reset_mock()
    with patch.object(diff, '_introspect_run_commands', return_value=[
            tools.RunRule(('npm', 'run', 'test'), 'npm run test', network=True)]), \
            patch.object(asyncio, 'create_subprocess_exec', new=spawn), \
            patch.object(diff, 'run_subprocess', new=run):
        checks = asyncio.run(diff._validation_survey(
            str(tmp_path), 'pytest -q', debug=False))
    assert len(checks) == 1 and checks[0].passed
    second_call = spawn.await_args
    assert second_call is not None
    second_env = second_call.kwargs['env']
    assert not any(key in second_env for key in (
        'OPENAI_API_KEY', 'ANTHROPIC_API_KEY', 'CLAUDE_API_KEY'))
    survey_run = run.await_args
    assert survey_run is not None
    assert survey_run.args[1] == diff.VALIDATION_TIMEOUT
    assert survey_run.kwargs['tail_bytes'] == diff.VALIDATION_OUTPUT_TAIL_BYTES


def test_validation_timeouts_are_blocking_failures(tmp_path: Any) -> None:
    process = types.SimpleNamespace(returncode=-9)
    spawn = AsyncMock(return_value=process)
    run = AsyncMock(side_effect=Exception('run_subprocess timeout...'))
    with patch.object(asyncio, 'create_subprocess_exec', new=spawn), \
            patch.object(diff, 'run_subprocess', new=run):
        passed, output = asyncio.run(
            diff._run_validation(str(tmp_path), 'pytest -q'))
    assert not passed
    assert output.startswith('validation timed out after')
    assert not output.startswith('validation could not be run:')

    rule = tools.RunRule(('mypy', 'src'), 'mypy src', network=True)
    with patch.object(diff, '_introspect_run_commands', return_value=[rule]), \
            patch.object(asyncio, 'create_subprocess_exec', new=spawn), \
            patch.object(diff, 'run_subprocess', new=run):
        checks = asyncio.run(diff._validation_survey(
            str(tmp_path), 'pytest -q', debug=False))
    assert len(checks) == 1
    assert checks[0].status == 'failed' and checks[0].blocking
    assert 'timed out' in checks[0].output


def test_propose_refine_refreshes_staleness_baseline(tmp_path: Any) -> None:
    # Two consecutive reject->refine cycles: after the first refine is applied, the staleness
    # baseline must be refreshed to the refined fields, or the second refine would be mistaken for
    # a concurrent edit and dropped (leaving only one refinement applied).
    p = str(tmp_path)
    source = SpecSource(kind='issue', num=1, name='ISSUE-1')
    fields = {'current': ('Initial Title', 'Initial Body')}
    applied: list[Any] = []

    async def fake_source_fields(*a: Any, **k: Any) -> Any:
        return fields['current']

    async def fake_apply(src: Any, payload: Any, cwd: Any) -> None:
        applied.append(payload)
        fields['current'] = (f'Refined{len(applied)}', f'Body{len(applied)}')

    async def fake_refine_chat(*a: Any, **k: Any) -> Any:
        return ChatResult(
            status='locked', payload={'title': 'T', 'body': 'B', 'spec': 's'}, detail='')

    async def fake_implementor(*a: Any, **k: Any) -> str:
        return 'done'

    async def fake_review_loop(*a: Any, **k: Any) -> Any:
        from marsha.diff_validation import ValidationCheck
        return (True, [], [ValidationCheck('pytest -q', 'passed', 'ok')])

    async def fake_commit(cwd: Any, title: Any, body: Any) -> str:
        return f'sha-{len(applied)}'

    async def fake_head_commit(cwd: Any) -> Any:
        return ('abc123', 'initial')

    async def fake_recent_subjects(cwd: Any) -> list[str]:
        return []

    answers = iter(['n', 'y', 'n', 'y', 'y'])  # reject,refine, reject,refine, accept
    with patch.object(diff, '_source_fields', new=fake_source_fields), \
         patch.object(diff, '_apply', new=fake_apply), \
         patch.object(diff, 'run_refine_chat', new=fake_refine_chat), \
         patch.object(diff, '_run_implementor', new=fake_implementor), \
         patch.object(diff, '_run_review_loop', new=fake_review_loop), \
         patch.object(diff, '_commit', new=fake_commit), \
         patch.object(diff, '_head_commit', new=fake_head_commit), \
         patch.object(diff, '_recent_commit_subjects', new=fake_recent_subjects), \
         patch.object(diff, '_conventions_text', return_value=''):
        rc, _title, _sha = asyncio.run(diff._propose_and_maybe_refine(
             lambda: next(answers), p, source, 'spec text',
             ('Initial Title', 'Initial Body'), 'repo', 'main', 'origin/main',
             tools.ToolContext(phase='implement'), 'Implement X', 'pytest -q',
             'clean', 'test-model', 5, 5, False))
    assert rc == 0
    assert len(applied) == 2  # BOTH refinements applied (the second was not bailed as stale)


@pytest.mark.parametrize('failure_stage', ['review_gate', 'repo_context'])
def test_propose_refine_failure_leaves_commit_intact(
        tmp_path: Any, capsys: Any, failure_stage: str) -> None:
    # A repo-context or review failure after reject-and-refine must not escape as an uncaught
    # exception: the existing commit is left intact and no follow-up commit is made.
    p = str(tmp_path)
    source = SpecSource(kind='issue', num=1, name='ISSUE-1')
    committed = {'follow': 0}

    async def fake_source_fields(*a: Any, **k: Any) -> Any:
        return ('Initial Title', 'Initial Body')

    async def fake_apply(*a: Any, **k: Any) -> None:
        pass

    async def fake_refine_chat(*a: Any, **k: Any) -> Any:
        return ChatResult(status='locked', payload={'title': 'T', 'body': 'B', 'spec': 's'},
                          detail='')

    async def fake_implementor(*a: Any, **k: Any) -> str:
        return 'done'

    async def fake_review_loop(*a: Any, **k: Any) -> Any:
        if failure_stage == 'review_gate':
            raise diff.ReviewGateFailed('all reviewers failed')
        return (True, [], [])

    async def fake_repo_context(*a: Any, **k: Any) -> Any:
        if failure_stage == 'repo_context':
            raise RuntimeError('temporary model transport error')
        return ('map', 'constraints')

    async def fake_commit(*a: Any, **k: Any) -> str:
        committed['follow'] += 1
        return 'follow-sha'

    async def fake_head_commit(cwd: Any) -> Any:
        return ('abc123', 'initial')

    async def fake_recent_subjects(cwd: Any) -> list[str]:
        return []

    answers = iter(['n', 'y'])  # reject the proposal, then refine (the follow-up review fails)
    with patch.object(diff, '_source_fields', new=fake_source_fields), \
         patch.object(diff, '_apply', new=fake_apply), \
         patch.object(diff, 'run_refine_chat', new=fake_refine_chat), \
         patch.object(diff, '_run_repo_context', new=fake_repo_context), \
         patch.object(diff, '_run_implementor', new=fake_implementor), \
         patch.object(diff, '_run_review_loop', new=fake_review_loop), \
         patch.object(diff, '_commit', new=fake_commit), \
         patch.object(diff, '_head_commit', new=fake_head_commit), \
         patch.object(diff, '_recent_commit_subjects', new=fake_recent_subjects), \
         patch.object(diff, '_conventions_text', return_value=''):
        rc, _title, sha = asyncio.run(diff._propose_and_maybe_refine(
             lambda: next(answers), p, source, 'spec text',
             ('Initial Title', 'Initial Body'), 'repo', 'main', 'origin/main',
             tools.ToolContext(phase='implement'), 'Implement X', 'pytest -q',
             'clean', 'test-model', 5, 5, False))
    assert rc == 0
    assert sha == 'abc123'  # the original commit is preserved
    assert committed['follow'] == 0  # no follow-up commit on the strength of a failed review
    error = capsys.readouterr().err
    if failure_stage == 'review_gate':
        assert 'could not run' in error
    else:
        assert 'Re-implementation failed' in error


def test_review_gate_fails_if_staging_fails(tmp_path: Any) -> None:
    # If staging the working tree (git add -A) fails, the gate must fail rather than review an
    # incomplete tree (whose untracked changes could later be committed unreviewed).
    p = str(tmp_path)

    async def fake_git(*a: Any, **k: Any) -> Any:
        return (1, '', 'boom')

    with patch.object(diff, '_git', new=fake_git):
        with pytest.raises(diff.ReviewGateFailed):
            asyncio.run(diff._review_gate(
                p, 'main', 'main', 'spec', 'test-model', False,
                constraints='', validation_report='', review_history=[]))


def test_changed_files_includes_untracked_new_files(tmp_path: Any) -> None:
    # A newly created, still-untracked file must appear in the changed-files list (git diff omits
    # it), so the summary does not report a change of only new files as "no changes".
    p = str(tmp_path)
    _git_repo(p, {'spec.mrsh': _mrsh_spec()})
    with open(os.path.join(p, 'brand_new.py'), 'w') as f:
        f.write('print(1)\n')
    files = asyncio.run(diff._changed_files(p, 'main'))
    assert 'brand_new.py' in files


def test_run_diff_normal_commits_and_accepts(tmp_path: Any, capsys: Any) -> None:
    # A locked spec with passing validation and a clean review commits and the proposal is
    # accepted (no PR is pushed or created).
    p = str(tmp_path)
    _git_repo(p, {'spec.mrsh': _mrsh_spec()})
    answers = iter(['y'])
    with patch.object(diff, 'analyze_spec', new=_locked_analyze), \
         patch.object(diff, '_run_implementor', new=_impl_creates_file), \
         patch.object(diff, '_review_gate', new=_clean_review):
        with _chdir(p):
            rc = asyncio.run(
                diff.run_diff(_args(source=_spec_path(p), no_pr=True),
                              read_line=lambda: next(answers)))
    assert rc == 0
    out = capsys.readouterr().out
    assert 'Proposed PR title' in out and '## Validation' in out
    assert 'Accepted' in out
    # A commit was made on the marsha/<slug> branch (the slug is the .mrsh stem, 'spec').
    assert _git_out(p, 'branch', '--show-current') == 'marsha/spec'
    last = _git_out(p, 'log', '--oneline', '-1')
    assert 'Implement' in last
    assert len(_git_out(p, 'log', '--oneline').splitlines()) == 2


def test_zero_review_cycles_still_runs_validation(tmp_path: Any, capsys: Any) -> None:
    from marsha.diff_validation import ValidationCheck

    p = str(tmp_path)
    _git_repo(p, {'spec.mrsh': _mrsh_spec()})
    answers = iter(['y'])
    validation = AsyncMock(return_value=[ValidationCheck('make test', 'passed', 'ok')])
    with patch.object(diff, 'analyze_spec', new=_locked_analyze), \
         patch.object(diff, '_run_implementor', new=_impl_creates_file), \
         patch.object(diff, '_run_validation_cycle', new=validation), \
         patch.object(diff, '_review_gate', new=_assert_not_called):
        with _chdir(p):
            rc = asyncio.run(diff.run_diff(
                _args(source=_spec_path(p), review_cycles=0, no_pr=True),
                read_line=lambda: next(answers)))
    assert rc == 0
    validation.assert_awaited_once()
    assert 'make test' in capsys.readouterr().out


def test_zero_review_cycles_does_not_commit_failed_validation(tmp_path: Any) -> None:
    from marsha.diff_validation import ValidationCheck

    p = str(tmp_path)
    _git_repo(p, {'spec.mrsh': _mrsh_spec()})
    validation = AsyncMock(return_value=[
        ValidationCheck('make test', 'failed', 'assertion failed')])
    with patch.object(diff, 'analyze_spec', new=_locked_analyze), \
         patch.object(diff, '_run_implementor', new=_impl_creates_file), \
         patch.object(diff, '_run_validation_cycle', new=validation), \
         patch.object(diff, '_review_gate', new=_assert_not_called), \
         patch.object(diff, '_commit', new=_assert_not_called):
        with _chdir(p):
            rc = asyncio.run(diff.run_diff(
                _args(source=_spec_path(p), review_cycles=0)))
    assert rc == 1
    assert validation.await_count == diff.MAX_VALIDATION_FIX_PASSES + 1
    assert len(_git_out(p, 'log', '--oneline').splitlines()) == 1


def test_zero_review_cycles_still_validates_before_commit(tmp_path: Any, capsys: Any) -> None:
    p = str(tmp_path)
    _git_repo(p, {'spec.mrsh': _mrsh_spec()})
    answers = iter(['y'])
    with patch.object(diff, 'analyze_spec', new=_locked_analyze), \
         patch.object(diff, '_run_implementor', new=_impl_creates_file), \
         patch.object(diff, '_review_gate', new=_assert_not_called):
        with _chdir(p):
            rc = asyncio.run(diff.run_diff(
                _args(source=_spec_path(p), review_cycles=0, no_pr=True),
                read_line=lambda: next(answers)))
    assert rc == 0
    output = capsys.readouterr().out
    assert 'pytest -q' in output
    assert _git_out(p, 'branch', '--show-current') == 'marsha/spec'


# --- thread identity, adjudication, consolidation (review-loop convergence) ---


def test_thread_identity_matches_across_label_and_line_churn() -> None:
    # Closure and adjudication track a re-raised concern by (reviewer, file, description
    # similarity), so positional label churn and line drift do not defeat the tracking.
    a: Finding = {'name': 'Rosa', 'label': 'A1', 'severity': 'MAJOR',
                  'location': 'a.py:10',
                  'desc': 'the http response body size is unbounded and can overflow memory'}
    b: Finding = {'name': 'Rosa', 'label': 'C3', 'severity': 'MINOR',
                  'location': 'a.py:42',
                  'desc': 'the http response body size bound is missing, allowing '
                          'unbounded memory growth'}
    other_reviewer: Finding = {**b, 'name': 'Kit'}
    other_file: Finding = {**b, 'location': 'b.py:42'}
    other_topic: Finding = {
        **b, 'desc': ('the cache eviction policy drops entries while they are still '
                      'referenced')}
    assert diff._same_thread(a, b)
    assert not diff._same_thread(a, other_reviewer)
    assert not diff._same_thread(a, other_file)
    assert not diff._same_thread(a, other_topic)
    # The concern identity ignores the reviewer (adjudication binds to the concern, not to who
    # raised it): the other reviewer's finding is the same concern, the other file is not.
    assert diff._same_concern(a, other_reviewer)
    assert not diff._same_concern(a, other_file)
    assert not diff._same_concern(a, other_topic)
    # Line ranges and `;`-separated multi-file locations still resolve to the file: run-69's
    # only near-miss died on '...py:447-450' vs '...py:443-449' (the old strip kept the range).
    assert diff._file_path('a.py:10') == 'a.py'
    assert diff._file_path('a.py:10-20') == 'a.py'
    assert diff._file_path('a.py:10-20; b.py:30') == 'a.py'
    assert diff._file_path('a.py') == 'a.py'
    assert diff._file_path('') == ''


def test_prior_rejection_detects_re_raised_rejected_thread() -> None:
    rejected: Finding = {'name': 'Sage', 'label': 'A1', 'severity': 'MAJOR',
                         'location': 'src/core.py:10',
                         'desc': 'the aliased Result bypasses error handling'}
    re_raised: Finding = {'name': 'Sage', 'label': 'C3', 'severity': 'MAJOR',
                          'location': 'src/core.py:42',
                          'desc': 'the aliased Result type still bypasses error handling'}
    reason = 'the spec does not require this'
    history = [([rejected], {'Sage-A1': reason})]
    prior = diff._prior_rejection(history, re_raised)
    assert prior is not None and prior[0] is rejected and prior[1] == reason
    # No rejection on record: not a re-raise of a rejected thread.
    assert diff._prior_rejection([([rejected], {})], re_raised) is None
    # A different thread: not a re-raise of the rejected one.
    other: Finding = {'name': 'Sage', 'label': 'D4', 'severity': 'MAJOR',
                      'location': 'src/core.py:42',
                      'desc': 'the retry loop never backs off between attempts'}
    assert diff._prior_rejection(history, other) is None
    # The trigger is name-agnostic: a DIFFERENT reviewer re-raising the rejected concern is
    # the same stalemate (the adjudicator weighs the contract, not the reviewer).
    other_reviewer: Finding = {**re_raised, 'name': 'Kit'}
    prior2 = diff._prior_rejection(history, other_reviewer)
    assert prior2 is not None and prior2[0] is rejected and prior2[1] == reason
    # A harness closure recorded in the history is not an implementor rejection, so it never
    # feeds the adjudicator as a rejection reason.
    closure = ('Closed by the review harness: the critic refuted this thread in an '
               'earlier cycle ("the alias is a plain type alias at src/core.py:4") '
               'and refuted its re-raise this cycle ("the alias is a plain type alias '
               'at src/core.py:4")')
    assert diff._prior_rejection([([rejected], {'Sage-A1': closure})],
                                 re_raised) is None
    # The newest rejection is the implementor's current position: it wins over an older one.
    stale = 'an older reason'
    layered = [([rejected], {'Sage-A1': stale}),
               ([rejected], {'Sage-A1': reason})]
    prior3 = diff._prior_rejection(layered, re_raised)
    assert prior3 is not None and prior3[1] == reason


def test_review_loop_closure_survives_label_churn() -> None:
    # The refutation closure keys on concern identity (file + description), not the
    # churning [Name-Label]: the panel re-asserts the thread under a NEW label in the
    # second cycle, and the harness still closes it.
    from marsha.diff_validation import ValidationCheck, ValidationMetaResult

    refuted_first: Finding = {'name': 'Sage', 'label': 'A1', 'severity': 'MAJOR',
                              'location': 'src/core.py:10',
                              'desc': 'the aliased Result bypasses error handling',
                              'support': '',
                              'refutation': 'the alias is a plain type alias at src/core.py:4'}
    refuted_re_raised: Finding = {**refuted_first, 'label': 'C3'}
    panel = AsyncMock(side_effect=[[refuted_first], [refuted_re_raised]])
    meta = AsyncMock(return_value=ValidationMetaResult([], [], 'resolved'))
    repair_requests: list[str] = []

    async def implementor_pass(ctx: tools.ToolContext, request: str, *a: Any,
                               **k: Any) -> str:
        repair_requests.append(request)
        _complete_test_todos(ctx)
        return 'implemented'

    ctx = tools.ToolContext(phase='implement')
    _complete_test_todos(ctx)
    checks = [ValidationCheck('pytest -q', 'passed', 'ok')]

    async def validated(*args: Any, **kwargs: Any) -> list[ValidationCheck]:
        return checks

    with patch.object(diff, '_review_gate', new=panel), \
         patch.object(diff, 'run_validation_meta_review', new=meta), \
         patch.object(diff, '_run_implementor',
                      new=AsyncMock(side_effect=implementor_pass)), \
         patch.object(diff, '_run_validation_cycle', new=validated):
        clean, remaining, final_checks = asyncio.run(diff._run_review_loop(
            ctx, '.', 'main', 'main', 'spec',
            'test-model', 5, False, False, 'pytest -q', True, 'constraints', 3))

    assert clean and remaining == [] and final_checks == checks
    assert panel.await_count == 2
    assert len(repair_requests) == 1  # cycle 2 closed the thread and finished


def test_review_loop_adjudicates_re_raised_rejected_finding_once() -> None:
    # A finding the implementor rejected that the panel re-raises in a later cycle is
    # escalated ONCE to the spec-authority adjudicator. A MANDATE keeps it actionable as a
    # binding (do-not-reject) finding, and the verdict is final: a further re-raise is
    # not re-adjudicated, and the finding stays open to the cycle cap.
    from marsha.diff_validation import ValidationCheck, ValidationMetaResult

    def sage(label: str) -> Finding:
        return {'name': 'Sage', 'label': label, 'severity': 'MAJOR',
                'location': 'src/core.py:10',
                'desc': 'the aliased Result bypasses error handling', 'support': ''}

    panel = AsyncMock(side_effect=[[sage('A1')], [sage('C3')], [sage('D4')]])
    meta = AsyncMock(return_value=ValidationMetaResult([], [], 'resolved'))
    adjudicator = AsyncMock(
        return_value=('mandate', 'the spec requires the check in section 2'))
    repair_requests: list[str] = []

    async def implementor_pass(ctx: tools.ToolContext, request: str, *a: Any,
                               **k: Any) -> str:
        repair_requests.append(request)
        for item in ctx.todo_items:
            if (item.source == 'review' and not item.completed
                    and 'the aliased Result bypasses error handling' in item.text):
                if len(repair_requests) == 1:
                    # Cycle 1: the implementor rejects the finding (the run-58 stalemate).
                    tools.reject_todo_item(ctx, item.id, 'the spec does not require this')
                    continue
                item.completed = True  # later cycles: the mandate is binding, it is fixed
        _complete_test_todos(ctx)
        return 'implemented'

    ctx = tools.ToolContext(phase='implement')
    _complete_test_todos(ctx)
    checks = [ValidationCheck('pytest -q', 'passed', 'ok')]

    async def validated(*args: Any, **kwargs: Any) -> list[ValidationCheck]:
        return checks

    with patch.object(diff, '_review_gate', new=panel), \
         patch.object(diff, 'run_validation_meta_review', new=meta), \
         patch.object(diff, '_run_implementor',
                      new=AsyncMock(side_effect=implementor_pass)), \
         patch.object(diff, '_run_validation_cycle', new=validated), \
         patch.object(diff, 'adjudicate_rejected_finding', new=adjudicator):
        clean, remaining, final_checks = asyncio.run(diff._run_review_loop(
            ctx, '.', 'main', 'main', 'spec',
            'test-model', 5, False, False, 'pytest -q', True, 'constraints', 3))

    # Escalated once, even though the panel re-raised the thread in cycles 2 and 3.
    assert adjudicator.await_count == 1
    assert adjudicator.await_args is not None
    assert adjudicator.await_args.args[0] == 'spec'
    assert adjudicator.await_args.args[2] == 'the spec does not require this'
    # The loop does not converge: the mandated finding stays open to the cycle cap.
    assert not clean and len(remaining) == 1 and remaining[0]['name'] == 'Sage'
    assert final_checks == checks
    # Cycle 1 repaired the finding as an ordinary finding (no adjudication yet).
    assert 'the aliased Result bypasses error handling' in repair_requests[0]
    assert '[tool:mandated-findings]' not in repair_requests[0]
    # Cycles 2-3 carry it in the binding mandated block only — not as a rejectable
    # ordinary finding.
    for request in repair_requests[1:]:
        mandated = (request.split('[tool:mandated-findings]')[1]
                    .split('[/tool:mandated-findings]')[0])
        assert 'the aliased Result bypasses error handling' in mandated
        assert 'MUST fix' in mandated
        assert '[tool:ci-review-findings]' not in request


def test_review_loop_adjudication_close_drops_re_raised_thread() -> None:
    # A CLOSE verdict drops the re-raised thread: the finding never becomes actionable,
    # the closure reason reaches the reviewer's next history, and the loop can finish
    # clean on the still-open findings.
    from marsha.diff_validation import ValidationCheck, ValidationMetaResult

    def sage(label: str) -> Finding:
        return {'name': 'Sage', 'label': label, 'severity': 'MAJOR',
                'location': 'src/core.py:10',
                'desc': 'the aliased Result bypasses error handling', 'support': ''}

    def cleo() -> Finding:
        return {'name': 'Cleo', 'label': 'A1', 'severity': 'MAJOR',
                'location': 'src/other.py:7', 'desc': 'a still-open finding',
                'support': ''}

    panel = AsyncMock(side_effect=[
        [sage('A1'), cleo()],
        [sage('C3'), cleo()],
        [cleo()],
        []])
    meta = AsyncMock(return_value=ValidationMetaResult([], [], 'resolved'))
    adjudicator = AsyncMock(
        return_value=('close', 'the spec streams bodies unbounded'))
    repair_requests: list[str] = []

    async def implementor_pass(ctx: tools.ToolContext, request: str, *a: Any,
                               **k: Any) -> str:
        repair_requests.append(request)
        for item in ctx.todo_items:
            if (item.source == 'review' and not item.completed
                    and 'the aliased Result bypasses error handling' in item.text
                    and len(repair_requests) == 1):
                tools.reject_todo_item(ctx, item.id, 'the spec does not require this')
                continue
        _complete_test_todos(ctx)
        return 'implemented'

    ctx = tools.ToolContext(phase='implement')
    _complete_test_todos(ctx)
    checks = [ValidationCheck('pytest -q', 'passed', 'ok')]

    async def validated(*args: Any, **kwargs: Any) -> list[ValidationCheck]:
        return checks

    with patch.object(diff, '_review_gate', new=panel), \
         patch.object(diff, 'run_validation_meta_review', new=meta), \
         patch.object(diff, '_run_implementor',
                      new=AsyncMock(side_effect=implementor_pass)), \
         patch.object(diff, '_run_validation_cycle', new=validated), \
         patch.object(diff, 'adjudicate_rejected_finding', new=adjudicator):
        clean, remaining, final_checks = asyncio.run(diff._run_review_loop(
            ctx, '.', 'main', 'main', 'spec',
            'test-model', 5, False, False, 'pytest -q', True, 'constraints', 4))

    assert clean and remaining == [] and final_checks == checks
    assert panel.await_count == 4
    assert adjudicator.await_count == 1
    # Cycle 1: both findings are actionable, nothing is closed yet.
    assert 'the aliased Result bypasses error handling' in repair_requests[0]
    assert 'a still-open finding' in repair_requests[0]
    assert 'closed by the review harness' not in repair_requests[0]
    # Cycle 2: the re-raised thread is closed by adjudication; only Cleo is actionable,
    # and the closure appears in the closed-findings section with its reason.
    assert 'a still-open finding' in repair_requests[1]
    ordinary = (repair_requests[1].split('[tool:ci-review-findings]')[1]
                .split('[/tool:ci-review-findings]')[0])
    assert 'the aliased Result bypasses error handling' not in ordinary
    closed = (repair_requests[1].split('[tool:closed-findings]')[1]
              .split('[/tool:closed-findings]')[0])
    assert 'the aliased Result bypasses error handling' in closed
    # The reviewer's next pass sees the closure in its history, with the reason.
    history = panel.await_args_list[2].kwargs['review_history']
    cycle2_findings, cycle2_rejections = history[1]
    assert any(f.get('name') == 'Sage' and f.get('label') == 'C3'
               for f in cycle2_findings)
    assert cycle2_rejections['Sage-C3'].startswith('Closed by the review harness:')
    assert 'spec adjudication upheld the rejection' in cycle2_rejections['Sage-C3']
    assert 'the spec streams bodies unbounded' in cycle2_rejections['Sage-C3']


def test_review_loop_adjudication_survives_consolidation_label_swap() -> None:
    # Run-69 c10 -> c11: the panel re-raises a rejected thread under TWO reviewers; the
    # consolidation merges them and keeps the OTHER reviewer's [Name-Label] (the one with no
    # rejection on record). The adjudication trigger must still see the rejected thread, via
    # the raw (pre-consolidation) panel, and a CLOSE verdict drops the merged finding so the
    # loop can finish clean on the unrelated open finding.
    from marsha.diff_validation import ValidationCheck, ValidationMetaResult

    def mik(label: str) -> Finding:
        return {'name': 'Mik', 'label': label, 'severity': 'MAJOR',
                'location': 'marsha/backends/rust.py:438',
                'desc': 'invalid exception syntax prevents importing the backend module',
                'support': ''}

    def felix(label: str) -> Finding:
        return {'name': 'Felix', 'label': label, 'severity': 'MAJOR',
                'location': 'marsha/backends/rust.py:460',
                'desc': ('invalid python exception syntax prevents importing the rust '
                         'backend module'),
                'support': ''}

    def otto(label: str) -> Finding:
        return {'name': 'Otto', 'label': label, 'severity': 'MAJOR',
                'location': 'tests/test_rust_backend.py:797',
                'desc': 'the rust backend test suite skips the http error contract',
                'support': ''}

    panel = AsyncMock(side_effect=[
        [mik('A8'), otto('A1')],
        [mik('A8'), felix('A13'), otto('A1')],
        []])
    meta = AsyncMock(return_value=ValidationMetaResult([], [], 'resolved'))
    adjudicator = AsyncMock(
        return_value=('close', 'the syntax is valid under PEP 758'))
    repair_requests: list[str] = []

    async def consolidate(findings: list[Finding], *a: Any,
                          **k: Any) -> list[Finding]:
        # The run-69 shape: when both reviewers raise the thread, the merged group keeps the
        # co-reviewer's label, so the rejected thread's identity is lost in the merged finding.
        names = {f.get('name') for f in findings}
        if 'Mik' in names and 'Felix' in names:
            # A fresh merged finding: same content as Felix's, so the thread still matches
            # by concern, under the co-reviewer's label.
            return [felix('A13')] + [f for f in findings
                                     if f.get('name') not in ('Mik', 'Felix')]
        return list(findings)

    async def implementor_pass(ctx: tools.ToolContext, request: str, *a: Any,
                               **k: Any) -> str:
        repair_requests.append(request)
        for item in ctx.todo_items:
            if (item.source == 'review' and not item.completed
                    and 'exception syntax' in item.text):
                tools.reject_todo_item(
                    ctx, item.id, 'python 3.15 accepts this syntax (PEP 758)')
                continue
        _complete_test_todos(ctx)
        return 'implemented'

    ctx = tools.ToolContext(phase='implement')
    _complete_test_todos(ctx)
    checks = [ValidationCheck('pytest -q', 'passed', 'ok')]

    async def validated(*args: Any, **kwargs: Any) -> list[ValidationCheck]:
        return checks

    with patch.object(diff, '_review_gate', new=panel), \
         patch.object(diff, '_consolidate_panel_findings', new=consolidate), \
         patch.object(diff, 'run_validation_meta_review', new=meta), \
         patch.object(diff, '_run_implementor',
                      new=AsyncMock(side_effect=implementor_pass)), \
         patch.object(diff, '_run_validation_cycle', new=validated), \
         patch.object(diff, 'adjudicate_rejected_finding', new=adjudicator):
        clean, remaining, final_checks = asyncio.run(diff._run_review_loop(
            ctx, '.', 'main', 'main', 'spec',
            'test-model', 5, False, False, 'pytest -q', True, 'constraints', 3))

    assert clean and remaining == [] and final_checks == checks
    assert panel.await_count == 3
    # The trigger fired ONCE, and the adjudicator saw the RAW identity (the reviewer whose
    # rejection is on record), not the consolidated co-reviewer's label.
    assert adjudicator.await_count == 1
    assert adjudicator.await_args is not None
    assert adjudicator.await_args.args[1]['name'] == 'Mik'
    assert adjudicator.await_args.args[2] == 'python 3.15 accepts this syntax (PEP 758)'
    assert adjudicator.await_args.args[3]['name'] == 'Mik'
    # The closure of the merged finding reached the implementor as a closed finding, not an
    # actionable one.
    assert 'closed by the review harness' in repair_requests[1]
    closed = (repair_requests[1].split('[tool:closed-findings]')[1]
              .split('[/tool:closed-findings]')[0])
    assert 'exception syntax' in closed
    ordinary = (repair_requests[1].split('[tool:ci-review-findings]')[1]
                .split('[/tool:ci-review-findings]')[0])
    assert 'exception syntax' not in ordinary


def test_review_loop_carried_rejected_thread_reaches_adjudicator() -> None:
    # Run-69 c3-c9: the panel stops raising the rejected thread but the meta-reviewer keeps
    # it open, and the implementor re-rejects it on carry-forward. The adjudication loop scans
    # only this cycle's panel, so the carried thread must be escalated from the carried set;
    # a CLOSE verdict removes it, the closure reaches the reviewers' history, and the run can
    # finish clean. The untrimmed history is asserted along the way: the last gate sees all
    # three past cycles, not a two-cycle window.
    from marsha.diff_validation import ValidationCheck, ValidationMetaResult

    def sage(label: str) -> Finding:
        return {'name': 'Sage', 'label': label, 'severity': 'MAJOR',
                'location': 'marsha/backends/rust.py:438',
                'desc': 'invalid exception syntax prevents importing the backend module',
                'support': ''}

    def cleo(label: str) -> Finding:
        return {'name': 'Cleo', 'label': label, 'severity': 'MAJOR',
                'location': 'tests/test_rust_backend.py:797',
                'desc': 'the rust backend test suite skips the http error contract',
                'support': ''}

    panel = AsyncMock(side_effect=[
        [sage('A1'), cleo('A1')],
        [cleo('A1')],
        [cleo('C1')],
        []])
    meta = AsyncMock(side_effect=[
        # c2: the panel is silent on Sage, the meta-reviewer carries the rejected thread open.
        ValidationMetaResult([sage('A1')], [], 'kept open'),
        # c3/c4: nothing carried.
        ValidationMetaResult([], [], 'resolved'),
        ValidationMetaResult([], [], 'resolved')])
    adjudicator = AsyncMock(
        return_value=('close', 'the syntax is valid under PEP 758'))
    repair_requests: list[str] = []

    async def implementor_pass(ctx: tools.ToolContext, request: str, *a: Any,
                               **k: Any) -> str:
        repair_requests.append(request)
        for item in ctx.todo_items:
            if (item.source == 'review' and not item.completed
                    and 'exception syntax' in item.text):
                tools.reject_todo_item(
                    ctx, item.id, 'python 3.15 accepts this syntax (PEP 758)')
                continue
        _complete_test_todos(ctx)
        return 'implemented'

    ctx = tools.ToolContext(phase='implement')
    _complete_test_todos(ctx)
    checks = [ValidationCheck('pytest -q', 'passed', 'ok')]

    async def validated(*args: Any, **kwargs: Any) -> list[ValidationCheck]:
        return checks

    with patch.object(diff, '_review_gate', new=panel), \
         patch.object(diff, 'run_validation_meta_review', new=meta), \
         patch.object(diff, '_run_implementor',
                      new=AsyncMock(side_effect=implementor_pass)), \
         patch.object(diff, '_run_validation_cycle', new=validated), \
         patch.object(diff, 'adjudicate_rejected_finding', new=adjudicator):
        clean, remaining, final_checks = asyncio.run(diff._run_review_loop(
            ctx, '.', 'main', 'main', 'spec',
            'test-model', 5, False, False, 'pytest -q', True, 'constraints', 4))

    assert clean and remaining == [] and final_checks == checks
    assert panel.await_count == 4
    # Escalated once, from the CARRIED set (the panel never re-raised it), with the original
    # rejection reason and the carried finding as the re-raise.
    assert adjudicator.await_count == 1
    assert adjudicator.await_args is not None
    assert adjudicator.await_args.args[1]['name'] == 'Sage'
    assert adjudicator.await_args.args[2] == 'python 3.15 accepts this syntax (PEP 758)'
    assert adjudicator.await_args.args[3]['name'] == 'Sage'
    # The c2 closure reached the implementor as a closed finding (not an actionable one), and
    # the reviewers' next history records it with the carry-forward reason.
    assert 'closed by the review harness' in repair_requests[1]
    closed = (repair_requests[1].split('[tool:closed-findings]')[1]
              .split('[/tool:closed-findings]')[0])
    assert 'exception syntax' in closed
    history = panel.await_args_list[2].kwargs['review_history']
    cycle2_findings, cycle2_rejections = history[1]
    assert any(f.get('name') == 'Sage' for f in cycle2_findings)
    assert cycle2_rejections['Sage-A1'].startswith('Closed by the review harness:')
    assert 'carry-forward' in cycle2_rejections['Sage-A1']
    # The history is kept in full: the c4 gate sees all three past cycles, not a window.
    assert len(panel.await_args_list[3].kwargs['review_history']) == 3


def test_reviewer_history_block_shows_critic_refutation() -> None:
    # A finding the critic refuted (and the implementor did not reject) shows the
    # refutation to the raising reviewer, so it does not silently re-raise a thread the
    # critic already refuted.
    f: Finding = {'name': 'Sage', 'label': 'A1', 'severity': 'MAJOR',
                  'location': 'src/core.py:10',
                  'desc': 'the aliased Result bypasses error handling',
                  'refutation': 'the alias is a plain type alias at src/core.py:4'}
    block = diff._reviewer_history_block([([f], {})])
    assert 'addressed by the implementor' in block
    assert 'the critic refuted this finding' in block
    assert 'the alias is a plain type alias at src/core.py:4' in block
    # A rejected finding keeps its rejection disposition; the refutation is not shown.
    block2 = diff._reviewer_history_block([([f], {'Sage-A1': 'out of scope'})])
    assert 'rejected by the implementor' in block2
    assert 'the critic refuted this finding' not in block2


def test_impl_consolidate_prompt_merges_root_causes_and_preserves_labels() -> None:
    from marsha.llm import _IMPL_CONSOLIDATE_PROMPT
    prompt = _IMPL_CONSOLIDATE_PROMPT
    assert 'SAME root cause' in prompt
    assert 'regardless of severity' in prompt
    assert "preserve each kept finding's [Name-Label]" in prompt


def test_consolidate_panel_findings_is_best_effort() -> None:
    # A failed or non-shrinking consolidation pass returns the input unchanged; a
    # shrinking pass returns the merged list; a single finding skips the LLM call.
    from marsha.llm import _IMPL_CONSOLIDATE_PROMPT
    a: Finding = {'name': 'Sage', 'label': 'A1', 'severity': 'MAJOR',
                  'location': 'a.py:1', 'desc': 'x one'}
    b: Finding = {'name': 'Rosa', 'label': 'A1', 'severity': 'MAJOR',
                  'location': 'a.py:2', 'desc': 'x two'}
    with patch.object(diff, 'consolidate_findings',
                      new=AsyncMock(side_effect=Exception('down'))):
        assert asyncio.run(diff._consolidate_panel_findings([a, b], 'test-model')) \
            == [a, b]
    with patch.object(diff, 'consolidate_findings',
                      new=AsyncMock(return_value=[a, b])) as cf:
        assert asyncio.run(diff._consolidate_panel_findings([a, b], 'test-model')) \
            == [a, b]
        assert cf.await_args is not None
        assert cf.await_args.kwargs['prompt'] is _IMPL_CONSOLIDATE_PROMPT
    merged: Finding = {'name': 'Sage', 'label': 'A1', 'severity': 'MAJOR',
                       'location': 'a.py:1', 'desc': 'x merged'}
    with patch.object(diff, 'consolidate_findings',
                      new=AsyncMock(return_value=[merged])):
        assert asyncio.run(diff._consolidate_panel_findings([a, b], 'test-model')) \
            == [merged]
    assert asyncio.run(diff._consolidate_panel_findings([a], 'test-model')) == [a]


def test_implementor_reasoning_defaults_to_model_max_and_accepts_override() -> None:
    ctx = tools.ToolContext(phase='implement')
    with patch.object(diff, 'get_mapper') as gm, \
         patch.object(tools, 'run_with_tools', new=AsyncMock(return_value='done')):
        assert asyncio.run(diff._run_implementor(
            ctx, 'do it', 'test-model', 5, False)) == 'done'
        assert gm.call_args.kwargs['model'] == 'test-model'
        assert gm.call_args.kwargs['reasoning_effort'] == 'xhigh'
        asyncio.run(diff._run_implementor(
            ctx, 'do it', 'test-model', 5, False, reasoning_effort='low'))
        assert gm.call_args.kwargs['reasoning_effort'] == 'low'


def test_review_loop_threads_per_role_models_and_reasoning() -> None:
    # The repair implementor runs on the impl model with the impl reasoning; the review
    # gate and the meta-reviewer run on the review model with the review reasoning.
    from marsha.diff_validation import ValidationCheck, ValidationMetaResult

    finding: Finding = {'name': 'Sage', 'label': 'A1', 'severity': 'MAJOR',
                        'location': 'a.py:1', 'desc': 'fix this', 'support': ''}
    panel = AsyncMock(side_effect=[[finding], []])
    meta = AsyncMock(return_value=ValidationMetaResult([], [], 'resolved'))
    impl_calls: list[tuple[str, str | None]] = []

    async def implementor_pass(ctx: tools.ToolContext, request: str, model: str,
                               max_failures: int, debug: bool, **kwargs: Any) -> str:
        impl_calls.append((model, kwargs.get('reasoning_effort')))
        _complete_test_todos(ctx)
        return 'implemented'

    ctx = tools.ToolContext(phase='implement')
    _complete_test_todos(ctx)
    checks = [ValidationCheck('pytest -q', 'passed', 'ok')]

    async def validated(*args: Any, **kwargs: Any) -> list[ValidationCheck]:
        return checks

    with patch.object(diff, '_review_gate', new=panel), \
         patch.object(diff, 'run_validation_meta_review', new=meta), \
         patch.object(diff, '_run_implementor',
                      new=AsyncMock(side_effect=implementor_pass)), \
         patch.object(diff, '_run_validation_cycle', new=validated):
        clean, remaining, _ = asyncio.run(diff._run_review_loop(
            ctx, '.', 'main', 'main', 'spec',
            'review-model', 5, False, False, 'pytest -q', True, 'constraints', 2,
            impl_model='impl-model', impl_reasoning='low',
            review_reasoning='xhigh'))

    assert clean and remaining == []
    assert impl_calls == [('impl-model', 'low')]
    assert panel.await_args is not None and meta.await_args is not None
    assert panel.await_args.args[4] == 'review-model'
    assert panel.await_args.kwargs['reasoning_effort'] == 'xhigh'
    assert meta.await_args.args[3] == 'review-model'


def test_review_loop_per_role_defaults_follow_role_defaults() -> None:
    # Without per-role values the implementor inherits the loop's model and the
    # implementor's default (model maximum) reasoning; the review gate uses the
    # review default.
    from marsha.diff_validation import ValidationCheck, ValidationMetaResult

    finding: Finding = {'name': 'Sage', 'label': 'A1', 'severity': 'MAJOR',
                        'location': 'a.py:1', 'desc': 'fix this', 'support': ''}
    panel = AsyncMock(side_effect=[[finding], []])
    meta = AsyncMock(return_value=ValidationMetaResult([], [], 'resolved'))
    impl_calls: list[tuple[str, str | None]] = []

    async def implementor_pass(ctx: tools.ToolContext, request: str, model: str,
                               max_failures: int, debug: bool, **kwargs: Any) -> str:
        impl_calls.append((model, kwargs.get('reasoning_effort')))
        _complete_test_todos(ctx)
        return 'implemented'

    ctx = tools.ToolContext(phase='implement')
    _complete_test_todos(ctx)

    async def validated(*args: Any, **kwargs: Any) -> list[ValidationCheck]:
        return [ValidationCheck('pytest -q', 'passed', 'ok')]

    with patch.object(diff, '_review_gate', new=panel), \
         patch.object(diff, 'run_validation_meta_review', new=meta), \
         patch.object(diff, '_run_implementor',
                      new=AsyncMock(side_effect=implementor_pass)), \
         patch.object(diff, '_run_validation_cycle', new=validated):
        clean, remaining, _ = asyncio.run(diff._run_review_loop(
            ctx, '.', 'main', 'main', 'spec',
            'test-model', 5, False, False, 'pytest -q', True, 'constraints', 2))

    from marsha.review import REVIEW_REASONING_EFFORT
    assert clean and remaining == []
    assert impl_calls == [('test-model', 'xhigh')]
    assert panel.await_args is not None
    assert panel.await_args.kwargs['reasoning_effort'] == REVIEW_REASONING_EFFORT


def test_review_loop_rejections_survive_finished_clear_into_history_and_adjudication() -> None:
    # The implementor rejects a panel finding, then a successful `$ finished` clears the
    # completed todo rows (a rejection counts as complete). The rejection must still reach
    # the reviewers' history for the next gate as a "rejected" disposition, and the harness
    # must see it: when the panel re-raises the rejected thread, it is escalated to the
    # spec adjudicator with the rejection reason. (Run-59 lost the items to the clear, so
    # every history entry read "addressed" and the adjudicator never fired.)
    from marsha.diff_validation import ValidationCheck, ValidationMetaResult

    finding: Finding = {'name': 'Sage', 'label': 'A1', 'severity': 'MAJOR',
                        'location': 'a.py:1', 'desc': 'fix the retry install', 'support': ''}
    # The panel re-raises the same thread under a fresh label (the label churn seen in
    # real runs); thread identity, not the label, must match it to the rejection.
    re_raised: Finding = {'name': 'Sage', 'label': 'A2', 'severity': 'MAJOR',
                          'location': 'a.py:1', 'desc': 'fix the retry install',
                          'support': ''}
    reason = 'the locked spec requires the install on every retry'
    panel = AsyncMock(side_effect=[[finding], [re_raised]])
    meta = AsyncMock(return_value=ValidationMetaResult([], [], 'resolved'))
    adjudicate = AsyncMock(return_value=('close', 'the spec supports the rejection'))

    async def implementor_pass(ctx: tools.ToolContext, request: str, model: str,
                               max_failures: int, debug: bool, **kwargs: Any) -> str:
        item = next(entry for entry in ctx.todo_items if entry.key == 'Sage-A1')
        tools.reject_todo_item(ctx, item.id, reason)
        # Simulate the successful `$ finished` inside the repair: every row is complete
        # (the rejection counts as complete), so the checkpoint clear wipes the list.
        assert tools.clear_completed_todo_checkpoint(ctx)
        return 'implemented'

    ctx = tools.ToolContext(phase='implement')
    _complete_test_todos(ctx)
    checks = [ValidationCheck('pytest -q', 'passed', 'ok')]

    async def validated(*args: Any, **kwargs: Any) -> list[ValidationCheck]:
        return checks

    with patch.object(diff, '_review_gate', new=panel), \
         patch.object(diff, 'run_validation_meta_review', new=meta), \
         patch.object(diff, '_run_implementor',
                      new=AsyncMock(side_effect=implementor_pass)), \
         patch.object(diff, '_run_validation_cycle', new=validated), \
         patch.object(diff, 'adjudicate_rejected_finding', new=adjudicate):
        clean, remaining, _ = asyncio.run(diff._run_review_loop(
            ctx, '.', 'main', 'main', 'spec',
            'test-model', 5, False, False, 'pytest -q', True, 'constraints', 2))

    # The close verdict settles the re-raised thread, so the run ends clean.
    assert clean and remaining == []
    # The clear really did wipe the items: the durable log is the only surviving record.
    assert ctx.todo_items == [] and ctx.todo_checkpoint_complete
    assert ctx.rejection_log == {'Sage-A1': reason}
    # The cycle-1 history entry (received by the second gate) carries the rejection,
    # not "addressed".
    gate2_history = panel.await_args_list[1].kwargs['review_history']
    assert gate2_history == [([finding], {'Sage-A1': reason})]
    # And the re-raised thread was escalated to the spec adjudicator with the reason.
    assert adjudicate.await_args is not None
    assert adjudicate.await_args.args[1] == finding
    assert adjudicate.await_args.args[2] == reason
    assert adjudicate.await_args.args[3] == re_raised


# --- branch name selection (local + remote) --------------------------------


def test_unique_branch_avoids_divergent_remote_branch(tmp_path: Any) -> None:
    # A remote branch whose tip is unknown to this clone (a divergent lineage,
    # e.g. a stale branch from an earlier run) takes a suffixed name up front.
    p = str(tmp_path)
    _git_repo(p, {'spec.mrsh': _mrsh_spec()})
    real_git = review._git

    async def fake_git(*args: str, **kwargs: Any) -> Any:
        if args and args[0] == 'ls-remote':
            assert args[1:3] == ('--heads', 'origin')
            if args[3] == 'marsha/spec':
                return (0, 'e45a350f1f7966daeb0deb5cb7a3f11fd529083c\t'
                           'refs/heads/marsha/spec\n', '')
            return (0, '', '')
        if args and args[0] == 'cat-file':
            return (128, '', 'fatal: bad object')  # tip unknown to this clone
        return await real_git(*args, **kwargs)

    with patch.object(diff, '_git', new=fake_git):
        name = asyncio.run(diff._unique_branch('marsha/spec', 'HEAD', p))

    assert name == 'marsha/spec-2'


def test_unique_branch_reuses_merged_remote_branch(tmp_path: Any) -> None:
    # A remote branch whose tip is an ancestor of the base (an already-merged
    # branch) fast-forwards cleanly and keeps its name.
    p = str(tmp_path)
    _git_repo(p, {'spec.mrsh': _mrsh_spec()})
    head = _git_out(p, 'rev-parse', 'HEAD')
    real_git = review._git

    async def fake_git(*args: str, **kwargs: Any) -> Any:
        if args and args[0] == 'ls-remote':
            return (0, f'{head}\trefs/heads/marsha/spec\n', '')
        return await real_git(*args, **kwargs)

    with patch.object(diff, '_git', new=fake_git):
        name = asyncio.run(diff._unique_branch('marsha/spec', 'HEAD', p))

    assert name == 'marsha/spec'


def test_unique_branch_still_avoids_local_branches(tmp_path: Any) -> None:
    # A locally taken name takes a suffixed variant even with no remote branch.
    p = str(tmp_path)
    _git_repo(p, {'spec.mrsh': _mrsh_spec()})
    _git_out(p, 'branch', 'marsha/spec')
    real_git = review._git

    async def fake_git(*args: str, **kwargs: Any) -> Any:
        if args and args[0] == 'ls-remote':
            return (0, '', '')
        return await real_git(*args, **kwargs)

    with patch.object(diff, '_git', new=fake_git):
        name = asyncio.run(diff._unique_branch('marsha/spec', 'HEAD', p))

    assert name == 'marsha/spec-2'


# --- automatic PR + CI feedback loop (default mode) ------------------------


def _no_prompt() -> str:
    raise AssertionError('automatic PR mode must not prompt interactively')


def _ci_spawn(real_spawn: Any, gh_result: Any = None,
              gh_error: Exception | None = None) -> Any:
    # An asyncio.create_subprocess_exec stand-in: `gh` gets a scripted process
    # (or raises), everything else (git) runs for real.
    async def spawn(*args: Any, **kwargs: Any) -> Any:
        if args and args[0] == 'gh':
            if gh_error is not None:
                raise gh_error
            return gh_result
        return await real_spawn(*args, **kwargs)
    return spawn


def _ci_push_git(push_calls: list[tuple[str, ...]]) -> Any:
    # The real git helper with only the push/remote calls intercepted (they
    # would fail in a throwaway repo with no origin).
    async def fake_git(*args: str, **kwargs: Any) -> Any:
        if args and args[0] == 'push':
            push_calls.append(args)
            return (0, '', '')
        if args and args[0] == 'remote':
            return (0, 'origin', '')
        return await review._git(*args, **kwargs)
    return fake_git


def _fast_ci(real_ci: Any, sleeps: list[float]) -> Any:
    # The CI loop with an injected no-op clock/sleep so no test waits a minute.
    async def fast_ci(*args: Any, **kwargs: Any) -> Any:
        async def fast_sleep(seconds: float) -> None:
            sleeps.append(seconds)
        kwargs['sleep_fn'] = fast_sleep
        kwargs['now_fn'] = lambda: 0.0
        return await real_ci(*args, **kwargs)
    return fast_ci


def test_run_diff_auto_pr_happy_path(tmp_path: Any, capsys: Any) -> None:
    # Default (no --no-pr): the branch is pushed, the PR is created, CI is
    # polled, and a green result exits 0 pointing at the PR, without any
    # interactive prompt.
    p = str(tmp_path)
    _git_repo(p, {'spec.mrsh': _mrsh_spec()})
    url = 'https://github.com/example/repo/pull/42'
    push_calls: list[tuple[str, ...]] = []
    run_list_calls = {'n': 0}
    prompts = {'n': 0}

    async def fake_gh(*args: Any, **kwargs: Any) -> Any:
        assert args[:2] == ('run', 'list')
        # The field list must stay valid for `gh run list` (a real field-name
        # slip made every poll error in the field; `displayName` is a
        # `gh run view` field only).
        assert args[args.index('--json') + 1] == \
            'databaseId,displayTitle,headSha,status,conclusion'
        run_list_calls['n'] += 1
        head = _git_out(p, 'rev-parse', 'HEAD')
        if run_list_calls['n'] == 1:
            runs = [{'databaseId': 1, 'displayTitle': 'Lint', 'headSha': head,
                     'status': 'in_progress', 'conclusion': None}]
        else:
            runs = [{'databaseId': 2, 'displayTitle': 'Lint', 'headSha': head,
                     'status': 'completed', 'conclusion': 'success'}]
        return (0, json.dumps(runs), '')

    def prompt_counter() -> str:
        prompts['n'] += 1
        return _no_prompt()

    sleeps: list[float] = []
    real_spawn = asyncio.create_subprocess_exec
    real_ci = diff._create_pr_and_wait_ci

    with patch.object(diff, 'analyze_spec', new=_locked_analyze), \
         patch.object(diff, '_run_implementor', new=_impl_creates_file), \
         patch.object(diff, '_review_gate', new=_clean_review), \
         patch.object(diff, '_git', new=_ci_push_git(push_calls)), \
         patch.object(diff, '_gh', new=fake_gh), \
         patch.object(asyncio, 'create_subprocess_exec',
                      new=_ci_spawn(real_spawn, types.SimpleNamespace(returncode=0))), \
         patch.object(diff, 'run_subprocess',
                      new=AsyncMock(return_value=(url + '\n', ''))), \
         patch.object(diff, '_create_pr_and_wait_ci', new=_fast_ci(real_ci, sleeps)):
        with _chdir(p):
            rc = asyncio.run(
                diff.run_diff(_args(source=_spec_path(p), review_cycles=1),
                              read_line=prompt_counter))

    assert rc == 0
    out = capsys.readouterr().out
    assert f'PR: {url}' in out  # the final summary points at the PR
    assert 'Created pull request: ' + url in out
    assert 'Proposed PR title' not in out  # not the interactive proposal
    assert prompts['n'] == 0  # no interactive read_line prompt occurred
    assert push_calls == [('push', '-u', 'origin', 'marsha/spec')]
    assert sleeps == [diff.CI_POLL_SECONDS]  # one interval between the two polls


def test_run_diff_push_rejected_retries_with_suffixed_branch(
        tmp_path: Any, capsys: Any) -> None:
    # A non-fast-forward push (a same-named remote branch on a divergent
    # lineage, e.g. a stale branch from an earlier run) is retried once under a
    # suffixed branch name: the local branch is renamed, the PR is opened
    # against the new name, and the run exits 0.
    p = str(tmp_path)
    _git_repo(p, {'spec.mrsh': _mrsh_spec()})
    url = 'https://github.com/example/repo/pull/44'
    push_calls: list[tuple[str, ...]] = []
    nff = ('To github.com:example/repo\n'
           ' ! [rejected]        marsha/spec -> marsha/spec (non-fast-forward)\n'
           "error: failed to push some refs to 'github.com:example/repo'\n")

    async def fake_git(*args: str, **kwargs: Any) -> Any:
        if args and args[0] == 'push':
            push_calls.append(args)
            if len(push_calls) == 1:
                return (1, '', nff)
            return (0, '', '')
        if args and args[0] == 'remote':
            return (0, 'origin', '')
        return await review._git(*args, **kwargs)

    async def fake_gh(*args: Any, **kwargs: Any) -> Any:
        assert args[:2] == ('run', 'list')
        head = _git_out(p, 'rev-parse', 'HEAD')
        runs = [{'databaseId': 1, 'displayTitle': 'Lint', 'headSha': head,
                 'status': 'completed', 'conclusion': 'success'}]
        return (0, json.dumps(runs), '')

    sleeps: list[float] = []
    real_spawn = asyncio.create_subprocess_exec
    real_ci = diff._create_pr_and_wait_ci

    with patch.object(diff, 'analyze_spec', new=_locked_analyze), \
         patch.object(diff, '_run_implementor', new=_impl_creates_file), \
         patch.object(diff, '_review_gate', new=_clean_review), \
         patch.object(diff, '_git', new=fake_git), \
         patch.object(diff, '_gh', new=fake_gh), \
         patch.object(asyncio, 'create_subprocess_exec',
                      new=_ci_spawn(real_spawn, types.SimpleNamespace(returncode=0))), \
         patch.object(diff, 'run_subprocess',
                      new=AsyncMock(return_value=(url + '\n', ''))), \
         patch.object(diff, '_create_pr_and_wait_ci', new=_fast_ci(real_ci, sleeps)):
        with _chdir(p):
            rc = asyncio.run(
                diff.run_diff(_args(source=_spec_path(p), review_cycles=1),
                              read_line=_no_prompt))

    assert rc == 0
    out = capsys.readouterr().out
    assert push_calls == [('push', '-u', 'origin', 'marsha/spec'),
                          ('push', '-u', 'origin', 'marsha/spec-2')]
    assert 'divergent lineage' in out
    assert f'PR: {url}' in out  # the retry succeeded; the summary points at the PR
    # The local branch was renamed; the commit is intact.
    branches = _git_out(p, 'branch', '--format=%(refname:short)').splitlines()
    assert 'marsha/spec-2' in branches
    assert 'marsha/spec' not in branches


def test_run_diff_ci_failure_triggers_fix_round(tmp_path: Any, capsys: Any) -> None:
    # A failed CI run for the latest commit is fed back to the implementor as
    # a fix round (the request carries the ci-failure log block), the fix is
    # committed with a ci-fix title and pushed, and the next green poll exits
    # 0.
    p = str(tmp_path)
    _git_repo(p, {'spec.mrsh': _mrsh_spec()})
    url = 'https://github.com/example/repo/pull/43'
    push_calls: list[tuple[str, ...]] = []
    requests: list[str] = []
    log_view_calls: list[Any] = []
    run_list_calls = {'n': 0}

    async def fake_gh(*args: Any, **kwargs: Any) -> Any:
        if args[:2] == ('run', 'list'):
            run_list_calls['n'] += 1
            head = _git_out(p, 'rev-parse', 'HEAD')
            if run_list_calls['n'] == 1:
                runs = [
                    {'databaseId': 11, 'displayTitle': 'Lint', 'headSha': head,
                     'status': 'completed', 'conclusion': 'failure'},
                    {'databaseId': 12, 'displayTitle': 'Unit', 'headSha': head,
                     'status': 'completed', 'conclusion': 'success'},
                ]
            else:
                runs = [
                    {'databaseId': 21, 'displayTitle': 'Lint', 'headSha': head,
                     'status': 'completed', 'conclusion': 'success'},
                    {'databaseId': 22, 'displayTitle': 'Unit', 'headSha': head,
                     'status': 'completed', 'conclusion': 'skipped'},
                ]
            return (0, json.dumps(runs), '')
        if args[:2] == ('run', 'view'):
            log_view_calls.append(args)
            return (0, 'FAIL tests/test_x.py::test_y\nAssertionError: boom\n', '')
        raise AssertionError(f'unexpected gh call: {args}')

    async def implementor(ctx: tools.ToolContext, request: str, *a: Any,
                          **k: Any) -> str:
        requests.append(request)
        with open(os.path.join(p, 'impl.txt'), 'a') as f:
            f.write('x\n')
        _complete_test_todos(ctx)
        return 'done'

    sleeps: list[float] = []
    real_spawn = asyncio.create_subprocess_exec
    real_ci = diff._create_pr_and_wait_ci

    with patch.object(diff, 'analyze_spec', new=_locked_analyze), \
         patch.object(diff, '_run_implementor', new=implementor), \
         patch.object(diff, '_review_gate', new=_clean_review), \
         patch.object(diff, '_git', new=_ci_push_git(push_calls)), \
         patch.object(diff, '_gh', new=fake_gh), \
         patch.object(asyncio, 'create_subprocess_exec',
                      new=_ci_spawn(real_spawn, types.SimpleNamespace(returncode=0))), \
         patch.object(diff, 'run_subprocess',
                      new=AsyncMock(return_value=(url + '\n', ''))), \
         patch.object(diff, '_create_pr_and_wait_ci', new=_fast_ci(real_ci, sleeps)):
        with _chdir(p):
            rc = asyncio.run(
                diff.run_diff(_args(source=_spec_path(p), review_cycles=1),
                              read_line=_no_prompt))

    assert rc == 0
    # The failing run's log was fetched and fed back to the implementor.
    assert log_view_calls == [('run', 'view', '11', '--log-failed')]
    assert len(requests) == 2  # the initial implementation + the one fix round
    fix_request = requests[1]
    assert 'CI on the pushed branch' in fix_request
    assert 'marsha/spec' in fix_request
    assert '[tool:ci-failure]' in fix_request  # the untrusted log block
    assert 'AssertionError: boom' in fix_request  # the log tail is in the request
    assert 'Lint' in fix_request  # the failing job is named
    # The fix was committed under a ci-fix title and pushed (a second push).
    assert _git_out(p, 'log', '-1', '--pretty=%s').startswith('ci-fix: Lint')
    assert push_calls == [('push', '-u', 'origin', 'marsha/spec'), ('push',)]
    assert f'PR: {url}' in capsys.readouterr().out


def test_run_diff_ci_fix_rounds_capped(tmp_path: Any, capsys: Any) -> None:
    # CI keeps failing: exactly CI_FIX_MAX_ROUNDS fix rounds run, then the run
    # exits 1 with the PR URL printed.
    p = str(tmp_path)
    _git_repo(p, {'spec.mrsh': _mrsh_spec()})
    url = 'https://github.com/example/repo/pull/44'
    push_calls: list[tuple[str, ...]] = []
    requests: list[str] = []

    async def fake_gh(*args: Any, **kwargs: Any) -> Any:
        if args[:2] == ('run', 'list'):
            head = _git_out(p, 'rev-parse', 'HEAD')
            runs = [{'databaseId': 31, 'displayTitle': 'Lint', 'headSha': head,
                     'status': 'completed', 'conclusion': 'failure'}]
            return (0, json.dumps(runs), '')
        if args[:2] == ('run', 'view'):
            return (0, 'AssertionError: still broken\n', '')
        raise AssertionError(f'unexpected gh call: {args}')

    async def implementor(ctx: tools.ToolContext, request: str, *a: Any,
                          **k: Any) -> str:
        requests.append(request)
        with open(os.path.join(p, 'impl.txt'), 'a') as f:
            f.write('x\n')
        _complete_test_todos(ctx)
        return 'done'

    sleeps: list[float] = []
    real_spawn = asyncio.create_subprocess_exec
    real_ci = diff._create_pr_and_wait_ci

    with patch.object(diff, 'analyze_spec', new=_locked_analyze), \
         patch.object(diff, '_run_implementor', new=implementor), \
         patch.object(diff, '_review_gate', new=_clean_review), \
         patch.object(diff, '_git', new=_ci_push_git(push_calls)), \
         patch.object(diff, '_gh', new=fake_gh), \
         patch.object(asyncio, 'create_subprocess_exec',
                      new=_ci_spawn(real_spawn, types.SimpleNamespace(returncode=0))), \
         patch.object(diff, 'run_subprocess',
                      new=AsyncMock(return_value=(url + '\n', ''))), \
         patch.object(diff, '_create_pr_and_wait_ci', new=_fast_ci(real_ci, sleeps)):
        with _chdir(p):
            rc = asyncio.run(
                diff.run_diff(_args(source=_spec_path(p), review_cycles=1),
                              read_line=_no_prompt))

    assert rc == 1
    fix_requests = [r for r in requests if '[tool:ci-failure]' in r]
    assert len(fix_requests) == diff.CI_FIX_MAX_ROUNDS
    assert url in capsys.readouterr().out  # the failing jobs + PR URL were printed
    # 1 initial + 1 implementation + one commit per fix round.
    assert len(_git_out(p, 'log', '--oneline').splitlines()) == \
        2 + diff.CI_FIX_MAX_ROUNDS
    assert len(push_calls) == 1 + diff.CI_FIX_MAX_ROUNDS


def test_run_diff_ci_fix_dirty_review_gate_blocks_commit(
        tmp_path: Any, capsys: Any) -> None:
    # A CI fix the review gate does not clear — not even after one bounded
    # repair — is neither committed nor pushed (the contract commits only on a
    # clean review pass), and the run exits 1 with the PR URL.
    p = str(tmp_path)
    _git_repo(p, {'spec.mrsh': _mrsh_spec()})
    url = 'https://github.com/example/repo/pull/47'
    push_calls: list[tuple[str, ...]] = []
    requests: list[str] = []

    async def fake_gh(*args: Any, **kwargs: Any) -> Any:
        if args[:2] == ('run', 'list'):
            head = _git_out(p, 'rev-parse', 'HEAD')
            runs = [{'databaseId': 51, 'displayTitle': 'Lint', 'headSha': head,
                     'status': 'completed', 'conclusion': 'failure'}]
            return (0, json.dumps(runs), '')
        if args[:2] == ('run', 'view'):
            return (0, 'FAIL lint\n', '')
        raise AssertionError(f'unexpected gh call: {args}')

    gate_calls = {'n': 0}

    async def dirty_gate(*a: Any, **k: Any) -> list[Any]:
        # The initial review pass is clean; every gate on the CI fix (the first
        # and the post-repair one) finds the defect.
        gate_calls['n'] += 1
        if gate_calls['n'] == 1:
            return []
        return [{'name': 'r', 'label': 'L', 'severity': 'MAJOR',
                 'location': 'impl.txt:1', 'desc': 'the fix is wrong',
                 'support': 'grounded'}]

    async def implementor(ctx: tools.ToolContext, request: str, *a: Any,
                          **k: Any) -> str:
        requests.append(request)
        with open(os.path.join(p, 'impl.txt'), 'a') as f:
            f.write('x\n')
        _complete_test_todos(ctx)
        return 'done'

    sleeps: list[float] = []
    real_spawn = asyncio.create_subprocess_exec
    real_ci = diff._create_pr_and_wait_ci

    with patch.object(diff, 'analyze_spec', new=_locked_analyze), \
         patch.object(diff, '_run_implementor', new=implementor), \
         patch.object(diff, '_review_gate', new=dirty_gate), \
         patch.object(diff, '_git', new=_ci_push_git(push_calls)), \
         patch.object(diff, '_gh', new=fake_gh), \
         patch.object(asyncio, 'create_subprocess_exec',
                      new=_ci_spawn(real_spawn, types.SimpleNamespace(returncode=0))), \
         patch.object(diff, 'run_subprocess',
                      new=AsyncMock(return_value=(url + '\n', ''))), \
         patch.object(diff, '_create_pr_and_wait_ci', new=_fast_ci(real_ci, sleeps)):
        with _chdir(p):
            rc = asyncio.run(
                diff.run_diff(_args(source=_spec_path(p), review_cycles=1),
                              read_line=_no_prompt))

    assert rc == 1
    # One CI fix round ran, the gate found the defect, one repair ran with the
    # finding in the request, and the post-repair gate was still dirty.
    gate_calls_n = gate_calls['n']
    assert gate_calls_n == 3  # initial pass + fix gate + post-repair gate
    assert len([r for r in requests if '[tool:ci-failure]' in r]) == 1
    assert any('the fix is wrong' in r for r in requests)  # the repair request
    # No fix commit (spec + implementation only) and no second push.
    assert len(_git_out(p, 'log', '--oneline').splitlines()) == 2
    assert push_calls == [('push', '-u', 'origin', 'marsha/spec')]
    captured = capsys.readouterr()
    assert 'did not pass the review gate after repair' in captured.err
    assert f'CI not green: {url}' in captured.out  # the summary points at the PR


def test_run_diff_ci_fix_review_gate_repair_then_commit(
        tmp_path: Any, capsys: Any) -> None:
    # A CI fix the review gate initially does not clear gets one bounded
    # repair; when the post-repair gate is clean the fix is committed and
    # pushed like any other fix round, and the next green poll exits 0.
    p = str(tmp_path)
    _git_repo(p, {'spec.mrsh': _mrsh_spec()})
    url = 'https://github.com/example/repo/pull/48'
    push_calls: list[tuple[str, ...]] = []
    requests: list[str] = []
    run_list_calls = {'n': 0}

    async def fake_gh(*args: Any, **kwargs: Any) -> Any:
        if args[:2] == ('run', 'list'):
            run_list_calls['n'] += 1
            head = _git_out(p, 'rev-parse', 'HEAD')
            if run_list_calls['n'] == 1:
                runs = [{'databaseId': 61, 'displayTitle': 'Lint', 'headSha': head,
                         'status': 'completed', 'conclusion': 'failure'}]
            else:
                runs = [{'databaseId': 71, 'displayTitle': 'Lint', 'headSha': head,
                         'status': 'completed', 'conclusion': 'success'}]
            return (0, json.dumps(runs), '')
        if args[:2] == ('run', 'view'):
            return (0, 'FAIL lint\n', '')
        raise AssertionError(f'unexpected gh call: {args}')

    gate_calls = {'n': 0}
    fix_finding = {'name': 'r', 'label': 'L', 'severity': 'MAJOR',
                   'location': 'impl.txt:1', 'desc': 'the fix is wrong',
                   'support': 'grounded'}

    async def repair_gate(*a: Any, **k: Any) -> list[Any]:
        # Initial review pass clean; the fix gate finds the defect; the
        # post-repair gate is clean.
        gate_calls['n'] += 1
        return [fix_finding] if gate_calls['n'] == 2 else []

    async def implementor(ctx: tools.ToolContext, request: str, *a: Any,
                          **k: Any) -> str:
        requests.append(request)
        with open(os.path.join(p, 'impl.txt'), 'a') as f:
            f.write('x\n')
        _complete_test_todos(ctx)
        return 'done'

    sleeps: list[float] = []
    real_spawn = asyncio.create_subprocess_exec
    real_ci = diff._create_pr_and_wait_ci

    with patch.object(diff, 'analyze_spec', new=_locked_analyze), \
         patch.object(diff, '_run_implementor', new=implementor), \
         patch.object(diff, '_review_gate', new=repair_gate), \
         patch.object(diff, '_git', new=_ci_push_git(push_calls)), \
         patch.object(diff, '_gh', new=fake_gh), \
         patch.object(asyncio, 'create_subprocess_exec',
                      new=_ci_spawn(real_spawn, types.SimpleNamespace(returncode=0))), \
         patch.object(diff, 'run_subprocess',
                      new=AsyncMock(return_value=(url + '\n', ''))), \
         patch.object(diff, '_create_pr_and_wait_ci', new=_fast_ci(real_ci, sleeps)):
        with _chdir(p):
            rc = asyncio.run(
                diff.run_diff(_args(source=_spec_path(p), review_cycles=1),
                              read_line=_no_prompt))

    assert rc == 0
    assert gate_calls['n'] == 3  # initial pass + fix gate + post-repair gate
    # The repair ran with the finding, and the fix was committed + pushed.
    assert any('the fix is wrong' in r for r in requests)
    assert _git_out(p, 'log', '-1', '--pretty=%s').startswith('ci-fix: Lint')
    assert push_calls == [('push', '-u', 'origin', 'marsha/spec'), ('push',)]
    assert f'PR: {url}' in capsys.readouterr().out


def test_run_diff_auto_pr_degrades_when_gh_missing(tmp_path: Any, capsys: Any) -> None:
    # gh is missing: the run degrades gracefully — the full proposal and the
    # manual commands are printed, and the run exits 0 with the work committed
    # locally (the push itself already succeeded).
    p = str(tmp_path)
    _git_repo(p, {'spec.mrsh': _mrsh_spec()})
    push_calls: list[tuple[str, ...]] = []

    async def fake_gh(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError('no CI polling after a graceful degrade')

    real_spawn = asyncio.create_subprocess_exec

    with patch.object(diff, 'analyze_spec', new=_locked_analyze), \
         patch.object(diff, '_run_implementor', new=_impl_creates_file), \
         patch.object(diff, '_review_gate', new=_clean_review), \
         patch.object(diff, '_git', new=_ci_push_git(push_calls)), \
         patch.object(diff, '_gh', new=fake_gh), \
         patch.object(asyncio, 'create_subprocess_exec',
                      new=_ci_spawn(real_spawn, gh_error=FileNotFoundError('gh'))):
        with _chdir(p):
            rc = asyncio.run(
                diff.run_diff(_args(source=_spec_path(p), review_cycles=1),
                              read_line=_no_prompt))

    assert rc == 0
    out = capsys.readouterr().out
    assert 'no pull request was created' in out
    assert 'PR title:' in out
    assert '## Validation' in out  # the full proposal body was printed
    assert 'git push -u origin marsha/spec' in out  # the manual instructions
    assert 'gh pr create --base main --head marsha/spec' in out
    assert 'PR: not created (' in out  # the degrade is surfaced in the summary
    assert 'PR: https' not in out  # ...but no PR URL was created
    assert push_calls == [('push', '-u', 'origin', 'marsha/spec')]
    # The work is committed locally.
    assert len(_git_out(p, 'log', '--oneline').splitlines()) == 2


def test_ci_polling_no_runs_stalls_to_success(tmp_path: Any, capsys: Any) -> None:
    # No CI runs ever appear for the branch: after CI_NO_RUNS_STALL_SECONDS the
    # polling stops (nothing to wait for) and the result is green with the PR
    # URL. Driven directly with an injectable clock and a no-op sleep.
    p = str(tmp_path)
    _git_repo(p, {'spec.mrsh': _mrsh_spec()})
    url = 'https://github.com/example/repo/pull/45'
    clock = {'n': 0}

    def now() -> float:
        # The first two reads (pushed_at, first stall check) are at t=0; the
        # second stall check has advanced past the stall window.
        clock['n'] += 1
        return 0.0 if clock['n'] <= 2 else 700.0

    async def fake_gh(*args: Any, **kwargs: Any) -> Any:
        assert args[:2] == ('run', 'list')
        return (0, '[]', '')

    sleeps: list[float] = []
    real_spawn = asyncio.create_subprocess_exec

    async def fast_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    with patch.object(diff, '_git', new=_ci_push_git([])), \
         patch.object(diff, '_gh', new=fake_gh), \
         patch.object(asyncio, 'create_subprocess_exec',
                      new=_ci_spawn(real_spawn, types.SimpleNamespace(returncode=0))), \
         patch.object(diff, 'run_subprocess',
                      new=AsyncMock(return_value=(url + '\n', ''))):
        code, pr_url, note = asyncio.run(
            diff._create_pr_and_wait_ci(
                p, 'marsha/spec', 'main', 'HEAD', 'Implement X', 'body text',
                tools.ToolContext(phase='implement'), 'test-model', 'pytest -q',
                'spec', 'clean', 10, False, [],
                sleep_fn=fast_sleep, now_fn=now))

    assert code == 0
    assert pr_url == url
    assert note == ''  # no degrade: the PR was created
    out = capsys.readouterr().out
    assert 'no CI runs detected on this branch' in out
    assert sleeps == [diff.CI_POLL_SECONDS]  # one wait before the stall gave up


def test_ci_polling_query_failure_reports_unverified(
        tmp_path: Any, capsys: Any) -> None:
    # Every `gh run list` poll errors (as a rejected JSON field does with a
    # real gh): the stall must not claim "nothing to wait for". It reports
    # that the CI status could not be verified, and the run FAILS (non-zero
    # exit): the CI polling gate did not complete, so the run cannot claim
    # success even though the branch was pushed and the PR was created.
    p = str(tmp_path)
    _git_repo(p, {'spec.mrsh': _mrsh_spec()})
    url = 'https://github.com/example/repo/pull/46'
    clock = {'n': 0}

    def now() -> float:
        # The first two reads (pushed_at, first stall check) are at t=0; the
        # second stall check has advanced past the stall window.
        clock['n'] += 1
        return 0.0 if clock['n'] <= 2 else 700.0

    async def fake_gh(*args: Any, **kwargs: Any) -> Any:
        assert args[:2] == ('run', 'list')
        return (1, '', 'Unknown JSON field: "displayName"\n')

    sleeps: list[float] = []

    async def fast_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    real_spawn = asyncio.create_subprocess_exec

    with patch.object(diff, '_git', new=_ci_push_git([])), \
         patch.object(diff, '_gh', new=fake_gh), \
         patch.object(asyncio, 'create_subprocess_exec',
                      new=_ci_spawn(real_spawn, types.SimpleNamespace(returncode=0))), \
         patch.object(diff, 'run_subprocess',
                      new=AsyncMock(return_value=(url + '\n', ''))):
        code, pr_url, note = asyncio.run(
            diff._create_pr_and_wait_ci(
                p, 'marsha/spec', 'main', 'HEAD', 'Implement X', 'body text',
                tools.ToolContext(phase='implement'), 'test-model', 'pytest -q',
                'spec', 'clean', 10, False, [],
                sleep_fn=fast_sleep, now_fn=now))

    assert code == 1  # the CI gate could not be verified: the run fails
    assert pr_url == url
    assert note == ''  # no degrade: the PR was created
    out = capsys.readouterr().out
    assert 'could not verify the CI status' in out
    assert 'gh run list failed on every one of the 2 poll(s)' in out
    assert 'Unknown JSON field' in out  # the underlying gh error is surfaced
    assert f'Check the pull request: {url}' in out
    assert 'nothing to wait for' not in out
    assert sleeps == [diff.CI_POLL_SECONDS]  # one wait before the stall gave up


def test_ci_polling_fix_commit_waits_for_its_own_ci(
        tmp_path: Any, capsys: Any) -> None:
    # The no-runs stall clock is per-HEAD: a fix round that outlasts the stall
    # window (a slow fix) must not make the fix commit's first empty poll read
    # as "no CI configured" and end the run before the fix commit's CI ran.
    from marsha.diff_validation import ValidationCheck

    p = str(tmp_path)
    _git_repo(p, {'spec.mrsh': _mrsh_spec()})
    url = 'https://github.com/example/repo/pull/49'
    push_calls: list[tuple[str, ...]] = []
    run_list_calls = {'n': 0}
    clock = {'n': 0}

    def now() -> float:
        # Call 1 stamps the initial push at t=0; call 2 is the fix-push reset
        # and every later read is at t=700 (the fix round outlasted the 600s
        # window, so only a reset clock keeps the wait from stalling).
        clock['n'] += 1
        return 0.0 if clock['n'] == 1 else 700.0

    async def fake_gh(*args: Any, **kwargs: Any) -> Any:
        if args[:2] == ('run', 'list'):
            run_list_calls['n'] += 1
            head = _git_out(p, 'rev-parse', 'HEAD')
            if run_list_calls['n'] == 1:
                runs = [{'databaseId': 81, 'displayTitle': 'Lint',
                         'headSha': head, 'status': 'completed',
                         'conclusion': 'failure'}]
            elif run_list_calls['n'] == 2:
                runs = []  # the fix commit has no runs yet
            else:
                runs = [{'databaseId': 82, 'displayTitle': 'Lint',
                         'headSha': head, 'status': 'completed',
                         'conclusion': 'success'}]
            return (0, json.dumps(runs), '')
        if args[:2] == ('run', 'view'):
            return (0, 'FAIL lint\n', '')
        raise AssertionError(f'unexpected gh call: {args}')

    async def implementor(ctx: tools.ToolContext, request: str, *a: Any,
                          **k: Any) -> str:
        with open(os.path.join(p, 'impl.txt'), 'w') as f:
            f.write('x\n')
        return 'done'

    baseline = [ValidationCheck('pre-existing', 'failed',
                                'already failing on the clean base')]
    validation = AsyncMock(return_value=[
        ValidationCheck('pytest -q', 'passed', 'ok')])
    sleeps: list[float] = []
    real_spawn = asyncio.create_subprocess_exec

    async def fast_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    with patch.object(diff, '_git', new=_ci_push_git(push_calls)), \
         patch.object(diff, '_gh', new=fake_gh), \
         patch.object(diff, '_run_implementor', new=implementor), \
         patch.object(diff, '_run_validation_cycle', new=validation), \
         patch.object(diff, '_review_gate', new=_clean_review), \
         patch.object(asyncio, 'create_subprocess_exec',
                      new=_ci_spawn(real_spawn, types.SimpleNamespace(returncode=0))), \
         patch.object(diff, 'run_subprocess',
                      new=AsyncMock(return_value=(url + '\n', ''))):
        code, pr_url, note = asyncio.run(
            diff._create_pr_and_wait_ci(
                p, 'marsha/spec', 'main', 'HEAD', 'Implement X', 'body text',
                tools.ToolContext(phase='implement'), 'test-model', 'pytest -q',
                'spec', 'clean', 10, False, [],
                baseline_checks=baseline,
                sleep_fn=fast_sleep, now_fn=now))

    assert code == 0 and pr_url == url and note == ''
    # The fix commit's CI was waited for: poll 1 (initial failure), poll 2
    # (fix HEAD, no runs yet — the reset clock keeps this a wait, not a
    # "no CI configured" stall), poll 3 (fix HEAD green).
    assert run_list_calls['n'] == 3
    assert sleeps == [diff.CI_POLL_SECONDS]
    assert _git_out(p, 'log', '-1', '--pretty=%s').startswith('ci-fix: Lint')
    # The fix validation keeps the review loop's clean-base exemptions.
    assert validation.await_args_list[0].kwargs['baseline_checks'] is baseline


def test_ci_fix_review_gate_failure_fails_round_reported(
        tmp_path: Any, capsys: Any) -> None:
    # A CI-fix review pass that cannot complete (ReviewGateFailed) fails the
    # round through the normal error report — no uncaught traceback, no fix
    # commit, no second push.
    from marsha.diff_validation import ValidationCheck

    p = str(tmp_path)
    _git_repo(p, {'spec.mrsh': _mrsh_spec()})
    url = 'https://github.com/example/repo/pull/50'
    push_calls: list[tuple[str, ...]] = []
    gate_calls = {'n': 0}

    async def failing_gate(*a: Any, **k: Any) -> list[Any]:
        gate_calls['n'] += 1
        raise diff.ReviewGateFailed('the reviewer pass could not complete')

    async def fake_gh(*args: Any, **kwargs: Any) -> Any:
        if args[:2] == ('run', 'list'):
            head = _git_out(p, 'rev-parse', 'HEAD')
            runs = [{'databaseId': 91, 'displayTitle': 'Lint', 'headSha': head,
                     'status': 'completed', 'conclusion': 'failure'}]
            return (0, json.dumps(runs), '')
        if args[:2] == ('run', 'view'):
            return (0, 'FAIL lint\n', '')
        raise AssertionError(f'unexpected gh call: {args}')

    async def implementor(ctx: tools.ToolContext, request: str, *a: Any,
                          **k: Any) -> str:
        with open(os.path.join(p, 'impl.txt'), 'w') as f:
            f.write('x\n')
        return 'done'

    sleeps: list[float] = []
    real_spawn = asyncio.create_subprocess_exec

    async def fast_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    with patch.object(diff, '_git', new=_ci_push_git(push_calls)), \
         patch.object(diff, '_gh', new=fake_gh), \
         patch.object(diff, '_run_implementor', new=implementor), \
         patch.object(diff, '_run_validation_cycle',
                      new=AsyncMock(return_value=[
                          ValidationCheck('pytest -q', 'passed', 'ok')])), \
         patch.object(diff, '_review_gate', new=failing_gate), \
         patch.object(asyncio, 'create_subprocess_exec',
                      new=_ci_spawn(real_spawn, types.SimpleNamespace(returncode=0))), \
         patch.object(diff, 'run_subprocess',
                      new=AsyncMock(return_value=(url + '\n', ''))):
        code, pr_url, note = asyncio.run(
            diff._create_pr_and_wait_ci(
                p, 'marsha/spec', 'main', 'HEAD', 'Implement X', 'body text',
                tools.ToolContext(phase='implement'), 'test-model', 'pytest -q',
                'spec', 'clean', 10, False, [],
                sleep_fn=fast_sleep, now_fn=lambda: 0.0))

    assert code == 1
    assert pr_url == url
    assert gate_calls['n'] == 1  # the fix gate raised; nothing after it ran
    # No fix commit (the initial commit only) and no second push.
    assert len(_git_out(p, 'log', '--oneline').splitlines()) == 1
    assert push_calls == [('push', '-u', 'origin', 'marsha/spec')]
    err = capsys.readouterr().err
    assert 'the CI fix review gate could not complete' in err
    assert 'the reviewer pass could not complete' in err


def test_run_diff_no_pr_makes_no_push_or_gh_calls(tmp_path: Any, capsys: Any) -> None:
    # --no-pr keeps the interactive proposal: no push, no gh, no PR, no CI
    # polling.
    p = str(tmp_path)
    _git_repo(p, {'spec.mrsh': _mrsh_spec()})

    real_git = review._git

    async def fake_git(*args: str, **kwargs: Any) -> Any:
        if args and args[0] in ('push', 'remote'):
            raise AssertionError(f'git {args[0]} in --no-pr mode')
        return await real_git(*args, **kwargs)

    async def fake_gh(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError(f'gh {args} in --no-pr mode')

    real_spawn = asyncio.create_subprocess_exec

    async def spawn(*args: Any, **kwargs: Any) -> Any:
        if args and args[0] == 'gh':
            raise AssertionError('gh spawned in --no-pr mode')
        return await real_spawn(*args, **kwargs)

    answers = iter(['y'])

    with patch.object(diff, 'analyze_spec', new=_locked_analyze), \
         patch.object(diff, '_run_implementor', new=_impl_creates_file), \
         patch.object(diff, '_review_gate', new=_clean_review), \
         patch.object(diff, '_git', new=fake_git), \
         patch.object(diff, '_gh', new=fake_gh), \
         patch.object(asyncio, 'create_subprocess_exec', new=spawn):
        with _chdir(p):
            rc = asyncio.run(
                diff.run_diff(
                    _args(source=_spec_path(p), review_cycles=1, no_pr=True),
                    read_line=lambda: next(answers)))

    assert rc == 0
    out = capsys.readouterr().out
    assert 'Proposed PR title' in out and 'Accepted' in out
    assert 'PR: ' not in out
