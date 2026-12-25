"""Tests for issue #232: resume existing work and address PR review comments."""
from __future__ import annotations

import asyncio
import json
import os
import subprocess
import types
from typing import Any, Iterator
from unittest.mock import AsyncMock, patch

import pytest

from marsha import base, diff, diff_resume, review, tools
from marsha.diff_validation import ValidationCheck


def _args(**kw: Any) -> Any:
    base_args = dict(source=None, issue=None, linear=None, review_cycles=1,
                     max_tool_failure=3, safe=False, no_pr=False, target='python',
                     target_version=None, debug=False, trace=False, trace_full=False,
                     model=None, provider=None, api_base=None, resume=None)
    base_args.update(kw)
    return types.SimpleNamespace(**base_args)


def _spec() -> str:
    return ('# func add(a: int, b: int): int\n'
            'Adds two integers together and returns the sum.\n\n'
            '* add(1, 2) -> 3\n* add(-1, 1) -> 0')


def _git_repo(path: str) -> None:
    subprocess.run(['git', 'init', '-q', '-b', 'main'], cwd=path, check=True)
    subprocess.run(['git', 'config', 'user.email', 't@t'],
                   cwd=path, check=True)
    subprocess.run(['git', 'config', 'user.name', 't'], cwd=path, check=True)
    with open(os.path.join(path, 'spec.mrsh'), 'w') as file:
        file.write(_spec())
    subprocess.run(['git', 'add', '-A'], cwd=path, check=True)
    subprocess.run(['git', 'commit', '-qm', 'init'], cwd=path, check=True)
    subprocess.run(['git', 'switch', '-qc', 'marsha/work'],
                   cwd=path, check=True)


def _git_out(path: str, *args: str) -> str:
    return subprocess.run(['git', *args], cwd=path, capture_output=True,
                          text=True, check=True).stdout.strip()


def _chdir(path: str) -> Iterator[None]:
    old = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(old)


class _Chdir:
    def __init__(self, path: str) -> None:
        self.path = path
        self.old = ''

    def __enter__(self) -> None:
        self.old = os.getcwd()
        os.chdir(self.path)

    def __exit__(self, *_args: Any) -> None:
        os.chdir(self.old)


def _clean_checks() -> list[ValidationCheck]:
    return [ValidationCheck('pytest -q', 'passed', 'ok')]


def test_resume_cli_forms() -> None:
    assert base.parser.parse_args(['diff', '--resume']).resume is True
    assert base.parser.parse_args(['diff', '--resume', '123']).resume == '123'
    assert base.parser.parse_args(
        ['diff', 'spec.mrsh', '--resume']).resume is True


def test_pr_body_round_trips_full_resume_payload() -> None:
    spec = _spec() + '\n\n' + ('Detailed implementation guidance. ' * 40)
    decisions = ['Use the existing member-link convention.',
                 'Keep unresolved IDs as text.']
    _title, body = diff._pr_title_and_body(
        'Title', spec, 'pytest -q', 'clean', spec_decisions=decisions)
    metadata = {
        'number': 42, 'title': 'Title', 'url': 'https://example.test/pull/42',
        'body': body, 'state': 'OPEN', 'headRefName': 'marsha/work',
        'baseRefName': 'main', 'isCrossRepository': False,
    }
    with patch.object(diff_resume, '_gh', new=AsyncMock(return_value=(0, json.dumps(metadata), ''))):
        ctx = asyncio.run(diff_resume.resume_context(42, '.'))

    assert ctx.spec_text == spec
    assert ctx.spec_decisions == decisions
    assert ctx.original_fields is None


def test_legacy_pr_without_full_source_fails_before_editing() -> None:
    metadata = {
        'number': 42, 'title': 'Title', 'url': 'https://example.test/pull/42',
        'body': '## Summary\n\nA truncated summary.', 'state': 'OPEN',
        'headRefName': 'marsha/work', 'baseRefName': 'main', 'isCrossRepository': False,
    }
    with patch.object(diff_resume, '_gh', new=AsyncMock(return_value=(0, json.dumps(metadata), ''))):
        with pytest.raises(Exception, match='predates the lossless resume payload'):
            asyncio.run(diff_resume.resume_context(42, '.'))


def test_pr_comments_skip_handled_minimized_replies_and_marsha() -> None:
    raw_review = [
        {'id': 1, 'body': 'old concern', 'user': {'login': 'human'},
         'html_url': 'https://example.test/c1', 'path': 'a.py'},
        {'id': 2, 'body': '<!-- marsha:addressed 1 -->',
         'user': {'login': 'marsha-bot'}, 'html_url': 'https://example.test/c2',
         'in_reply_to_id': 1, 'path': 'a.py'},
        {'id': 3, 'body': 'minimized', 'user': {
            'login': 'human'}, 'minimized': True},
        {'id': 4, 'body': 'new concern', 'user': {'login': 'human'},
         'html_url': 'https://example.test/c4', 'path': 'b.py'},
    ]

    async def gh(*args: str, **_kwargs: Any) -> tuple[int, str, str]:
        if args[:2] == ('repo', 'view'):
            return 0, json.dumps({'nameWithOwner': 'acme/widget'}), ''
        if args[:2] == ('api', 'user'):
            return 0, 'marsha-bot\n', ''
        if 'pulls/42/comments' in args[1]:
            return 0, json.dumps(raw_review), ''
        if 'issues/42/comments' in args[1]:
            return 0, '[]', ''
        raise AssertionError(args)

    with patch.object(diff_resume, '_gh', new=gh):
        comments, handled = asyncio.run(diff_resume.pr_comments(
            'https://example.test/pull/42', '.'))

    assert handled == {1}
    assert [comment.id for comment in comments] == [4]
    assert comments[0].review


def test_reply_to_review_comment_is_threaded_and_marked() -> None:
    comment = diff_resume.PRComment(
        7, 'concern', 'https://example.test/c7', 'a.py', True)
    captured: dict[str, Any] = {}

    async def gh(*args: str, **kwargs: Any) -> tuple[int, str, str]:
        captured['args'] = args
        captured['input'] = kwargs['input']
        return 0, '', ''

    with patch.object(diff_resume, '_gh', new=gh):
        asyncio.run(diff_resume.reply_to_comment(
            'acme/widget', 42, comment, 'Implemented in abc123.', '.'))

    assert captured['args'][1] == 'repos/acme/widget/pulls/42/comments'
    payload = json.loads(captured['input'])
    assert payload['in_reply_to'] == 7
    assert '<!-- marsha:addressed 7 -->' in payload['body']


def test_mixed_comment_batch_commits_once_and_routes_replies(tmp_path: Any) -> None:
    _git_repo(str(tmp_path))
    accepted = diff_resume.PRComment(
        1, 'Fix the bug', 'https://example.test/c1', '', True)
    rejected = diff_resume.PRComment(2, 'Add an out-of-scope feature',
                                     'https://example.test/c2', '', True)
    comments = [accepted, rejected]
    replies: list[tuple[int, str]] = []
    ctx = tools.ToolContext(
        phase='implement', workdir=str(tmp_path), base_ref='main')

    async def implementor(ctx_arg: tools.ToolContext, request: str, *args: Any,
                          **kwargs: Any) -> str:
        assert 'pr-review-comments' in request
        (tmp_path / 'fix.txt').write_text('fixed')
        for item in ctx_arg.todo_items:
            item.completed = True
        tools.reject_todo_item(ctx_arg, 2, 'outside the locked specification')
        return 'done'

    async def git(*args: str, **kwargs: Any) -> Any:
        if args and args[0] == 'push':
            return 0, '', ''
        return await review._git(*args, **kwargs)

    async def reply(_repo: str, _number: int, comment: diff_resume.PRComment,
                    body: str, _cwd: str) -> None:
        replies.append((comment.id, body))

    with _Chdir(str(tmp_path)), \
            patch.object(diff_resume, 'pr_comments', new=AsyncMock(return_value=(comments, set()))), \
            patch.object(diff, '_run_implementor', new=implementor), \
            patch.object(diff, '_run_validation_cycle', new=AsyncMock(return_value=_clean_checks())), \
            patch.object(diff, '_review_gate', new=AsyncMock(return_value=[])), \
            patch.object(diff, '_git', new=git), \
            patch.object(diff, '_repo_name', return_value='acme/widget'), \
            patch.object(diff_resume, 'reply_to_comment', new=reply):
        committed = asyncio.run(diff._address_pr_comments(
            str(tmp_path), 'https://example.test/pull/42', ctx, 'model', 'pytest -q',
            'locked spec', 3, False, [], None, False, '', None, None, None))

    assert committed
    assert (tmp_path / 'fix.txt').exists()
    assert len(replies) == 2
    assert 'Addressed in' in replies[0][1]
    assert 'outside the locked specification' in replies[1][1]
    assert _git_out(str(tmp_path), 'log', '-1',
                    '--pretty=%s') == 'address PR review comments'


def test_rejection_only_batch_has_no_empty_commit_and_survives_todo_clear(tmp_path: Any) -> None:
    _git_repo(str(tmp_path))
    comment = diff_resume.PRComment(1, 'Add an out-of-scope feature',
                                    'https://example.test/c1', '', True)
    replies: list[tuple[int, str]] = []
    before = _git_out(str(tmp_path), 'rev-list', '--count', 'HEAD')
    ctx = tools.ToolContext(
        phase='implement', workdir=str(tmp_path), base_ref='main')

    async def implementor(ctx_arg: tools.ToolContext, *_args: Any, **_kwargs: Any) -> str:
        tools.reject_todo_item(ctx_arg, 1, 'outside the locked specification')
        # A successful checkpoint can clear all todos; the public reply must still find the reason.
        tools.clear_completed_todo_checkpoint(ctx_arg)
        return 'done'

    async def reply(_repo: str, _number: int, comment: diff_resume.PRComment,
                    body: str, _cwd: str) -> None:
        replies.append((comment.id, body))

    with _Chdir(str(tmp_path)), \
            patch.object(diff_resume, 'pr_comments', new=AsyncMock(return_value=([comment], set()))), \
            patch.object(diff, '_run_implementor', new=implementor), \
            patch.object(diff, '_repo_name', return_value='acme/widget'), \
            patch.object(diff_resume, 'reply_to_comment', new=reply):
        committed = asyncio.run(diff._address_pr_comments(
            str(tmp_path), 'https://example.test/pull/42', ctx, 'model', 'pytest -q',
            'locked spec', 3, False, [], None, False, '', None, None, None))

    assert not committed
    assert _git_out(str(tmp_path), 'rev-list', '--count', 'HEAD') == before
    assert replies == [(1, replies[0][1])]
    assert 'Not applying this suggestion' in replies[0][1]
    assert 'outside the locked specification' in replies[0][1]


def test_local_resume_preserves_dirty_tree_and_current_branch(tmp_path: Any) -> None:
    _git_repo(str(tmp_path))
    (tmp_path / 'wip.txt').write_text('thirteen hours of work')
    implementor = AsyncMock(return_value='resumed')
    create_ci = AsyncMock(return_value=(0, 'https://example.test/pull/99', ''))
    analyze = AsyncMock()

    with _Chdir(str(tmp_path)), \
            patch.object(diff, '_run_implementor', new=implementor), \
            patch.object(diff, '_run_review_loop', new=AsyncMock(return_value=(True, [], _clean_checks()))), \
            patch.object(diff, '_run_repo_context', new=AsyncMock(return_value=('map', 'rules'))), \
            patch.object(diff, '_validation_baseline', new=AsyncMock(return_value=None)), \
            patch.object(diff, '_create_pr_and_wait_ci', new=create_ci), \
            patch.object(diff, 'analyze_spec', new=analyze):
        rc = asyncio.run(diff.run_diff(_args(source='spec.mrsh', resume=True)))

    assert rc == 0
    assert _git_out(str(tmp_path), 'branch', '--show-current') == 'marsha/work'
    assert _git_out(str(tmp_path), 'show',
                    'HEAD:wip.txt') == 'thirteen hours of work'
    assert implementor.await_count == 1
    implementor_call = implementor.await_args
    ci_call = create_ci.await_args
    assert implementor_call is not None
    assert ci_call is not None
    assert 'An earlier implementation run was interrupted' in implementor_call.args[1]
    assert ci_call.kwargs['existing_pr_url'] is None
    analyze.assert_not_awaited()


def test_clean_local_resume_skips_implementation_and_empty_commit(tmp_path: Any) -> None:
    _git_repo(str(tmp_path))
    (tmp_path / 'committed.txt').write_text('already committed')
    subprocess.run(['git', 'add', 'committed.txt'], cwd=tmp_path, check=True)
    subprocess.run(['git', 'commit', '-qm', 'wip'], cwd=tmp_path, check=True)
    before = _git_out(str(tmp_path), 'rev-list', '--count', 'HEAD')
    implementor = AsyncMock(return_value='not needed')
    create_ci = AsyncMock(return_value=(0, 'https://example.test/pull/99', ''))

    with _Chdir(str(tmp_path)), \
            patch.object(diff, '_run_implementor', new=implementor), \
            patch.object(diff, '_run_repo_context', new=AsyncMock(return_value=('map', 'rules'))), \
            patch.object(diff, '_validation_baseline', new=AsyncMock(return_value=None)), \
            patch.object(diff, '_create_pr_and_wait_ci', new=create_ci):
        rc = asyncio.run(diff.run_diff(_args(source='spec.mrsh', resume=True)))

    assert rc == 0
    assert _git_out(str(tmp_path), 'rev-list', '--count', 'HEAD') == before
    implementor.assert_not_awaited()


def test_pr_resume_reuses_existing_pr_and_recovered_decisions(tmp_path: Any) -> None:
    _git_repo(str(tmp_path))
    (tmp_path / 'committed.txt').write_text('committed PR work')
    subprocess.run(['git', 'add', 'committed.txt'], cwd=tmp_path, check=True)
    subprocess.run(['git', 'commit', '-qm', 'wip'], cwd=tmp_path, check=True)
    ctx = diff_resume.ResumeContext(
        number=42, url='https://example.test/pull/42', branch='marsha/work',
        base_name='main', title='Locked title', body='pr body',
        spec_text=_spec(), original_fields=None,
        spec_decisions=['Use the existing convention.'])
    implementor = AsyncMock(return_value='not needed')
    create_ci = AsyncMock(return_value=(0, ctx.url, ''))
    checkout = AsyncMock()

    with _Chdir(str(tmp_path)), \
            patch.object(diff_resume, 'resume_context', new=AsyncMock(return_value=ctx)), \
            patch.object(diff_resume, 'checkout_resume_branch', new=checkout), \
            patch.object(diff, '_run_implementor', new=implementor), \
            patch.object(diff, '_run_repo_context', new=AsyncMock(return_value=('map', 'rules'))), \
            patch.object(diff, '_validation_baseline', new=AsyncMock(return_value=None)), \
            patch.object(diff, '_create_pr_and_wait_ci', new=create_ci):
        rc = asyncio.run(diff.run_diff(_args(resume='42')))

    assert rc == 0
    checkout.assert_awaited_once_with(ctx, str(tmp_path))
    implementor.assert_not_awaited()
    ci_call = create_ci.await_args
    assert ci_call is not None
    assert ci_call.kwargs['existing_pr_url'] == ctx.url
    assert ci_call.args[6].spec_decisions == ['Use the existing convention.']


def test_existing_pr_resume_pushes_before_polling(tmp_path: Any) -> None:
    url = 'https://example.test/pull/42'
    pushes: list[tuple[str, ...]] = []

    async def git(*args: str, **_kwargs: Any) -> tuple[int, str, str]:
        if args and args[0] == 'push':
            pushes.append(args)
            return 0, '', ''
        if args[:2] == ('rev-parse', 'HEAD'):
            return 0, 'abc123', ''
        return 0, '', ''

    runs = [{'databaseId': 1, 'displayTitle': 'tests', 'headSha': 'abc123',
             'status': 'completed', 'conclusion': 'success'}]

    with patch.object(diff, '_git', new=git), \
            patch.object(diff, '_gh', new=AsyncMock(return_value=(0, json.dumps(runs), ''))), \
            patch.object(diff_resume, 'pr_comments', new=AsyncMock(return_value=([], set()))):
        code, pr_url, note = asyncio.run(diff._create_pr_and_wait_ci(
            str(tmp_path), 'marsha/work', 'main', 'main', 'Title', 'Body',
            tools.ToolContext(phase='implement', base_ref='main'), 'model', 'pytest -q',
            'spec', 'clean', 3, False, [], existing_pr_url=url))

    assert (code, pr_url, note) == (0, url, '')
    assert pushes == [('push', '-u', 'origin', 'marsha/work')]


def test_clean_resume_without_any_changes_is_a_no_op(tmp_path: Any) -> None:
    _git_repo(str(tmp_path))
    create_ci = AsyncMock()
    with _Chdir(str(tmp_path)), \
            patch.object(diff, '_run_repo_context', new=AsyncMock(return_value=('map', 'rules'))), \
            patch.object(diff, '_validation_baseline', new=AsyncMock(return_value=None)), \
            patch.object(diff, '_create_pr_and_wait_ci', new=create_ci):
        rc = asyncio.run(diff.run_diff(_args(source='spec.mrsh', resume=True)))

    assert rc == 1
    create_ci.assert_not_awaited()
