"""Resume support and PR comment I/O for ``marsha diff`` (issue #232).

The orchestration stays in diff.py; this module contains the small, deterministic boundaries for
reconstructing PR context, checking out safely, and tracking which external review comments have
already been addressed.
"""
from __future__ import annotations

import dataclasses
import json
import re
from typing import Any

from marsha import tools
from marsha.refine import SpecSource, load_spec_with_fields
from marsha.review import _gh, _git, working_tree_clean


@dataclasses.dataclass
class ResumeContext:
    number: int
    url: str
    branch: str
    base_name: str
    title: str
    body: str
    spec_text: str
    original_fields: tuple[str, str] | None
    spec_decisions: list[str]


def _section(body: str, heading: str) -> str:
    match = re.search(
        rf'^## {re.escape(heading)}\s*$([\s\S]*?)(?=^## |\Z)', body, re.M)
    return match.group(1).strip() if match else ''


def _decisions(body: str) -> list[str]:
    section = _section(body, 'Interpretation decisions')
    if not section:
        return []
    return [part.strip() for part in re.split(r'^\d+\.\s+', section, flags=re.M)[1:]
            if part.strip()]


def _linked_source(body: str) -> SpecSource | None:
    linear = re.search(r'\b(?:Closes\s+)?([A-Z][A-Z0-9]+-\d+)\b', body)
    if linear:
        return SpecSource(kind='linear', name=linear.group(1))
    issue = re.search(r'(?:Closes\s+#|/issues/)(\d+)\b', body)
    if issue:
        return SpecSource(kind='issue', num=int(issue.group(1)))
    return None


async def resume_context(number: int, cwd: str) -> ResumeContext:
    rc, out, err = await _gh(
        'pr', 'view', str(number), '--json',
        'number,title,url,body,state,headRefName,baseRefName,isCrossRepository', cwd=cwd)
    if rc != 0:
        raise Exception(f'could not load PR #{number}: {err or out}')
    data = json.loads(out)
    if data.get('state') != 'OPEN':
        raise Exception(
            f'PR #{number} is not open; resume requires an open pull request')
    if data.get('isCrossRepository'):
        raise Exception(
            f'PR #{number} comes from another repository; resume is not supported')
    body = data.get('body') or ''
    spec_text = ''
    original_fields: tuple[str, str] | None = None
    payload = re.search(r'<!--\s*marsha:resume\s+(\{.*?\})\s*-->', body, re.S)
    if payload:
        try:
            managed = json.loads(payload.group(1))
        except ValueError as error:
            raise Exception(
                f'PR #{number} has a malformed Marsha resume payload') from error
        if managed.get('version') != 1 or not isinstance(managed.get('spec'), str):
            raise Exception(
                f'PR #{number} has an unsupported Marsha resume payload')
        spec_text = managed['spec']
    linked = _linked_source(body)
    if linked is not None:
        # A real linked issue is authoritative for legacy PRs (whose summary is only 400 chars)
        # and for source edits made after the PR was created.
        rendered, fields = await load_spec_with_fields(linked, cwd)
        if fields is not None:
            original_fields = fields
            spec_text = fields[0] + '\n' + fields[1]
        elif not spec_text:
            spec_text = rendered
    if not spec_text:
        raise Exception(
            f'PR #{number} predates the lossless resume payload and has no linked issue. '
            'Pass the full spec explicitly with --resume <pr> --linear <ticket>, '
            '--issue <issue>, or a .mrsh path; do not rely on its truncated summary.')
    return ResumeContext(
        number=int(data.get('number', number)), url=data['url'],
        branch=data['headRefName'], base_name=data['baseRefName'],
        title=data.get('title') or '', body=body, spec_text=spec_text,
        original_fields=original_fields, spec_decisions=_decisions(body))


async def resume_context_for_branch(branch: str, cwd: str) -> ResumeContext | None:
    rc, out, err = await _gh(
        'pr', 'list', '--head', branch, '--json', 'number', '--limit', '1', cwd=cwd)
    if rc != 0:
        raise Exception(
            f'could not find an open PR for `{branch}`: {err or out}')
    data = json.loads(out)
    if not isinstance(data, list) or not data:
        return None
    return await resume_context(int(data[0]['number']), cwd)


async def checkout_resume_branch(ctx: ResumeContext, cwd: str) -> None:
    current_branch = (await _git_branch(cwd)).strip()
    if current_branch == ctx.branch:
        return  # preserve uncommitted work on the PR branch
    if not await working_tree_clean(cwd):
        raise Exception(
            f'PR #{ctx.number} uses `{ctx.branch}`, but the current branch is '
            f'`{current_branch}` and the working tree has changes. Commit, stash, or resume '
            'from that PR branch instead.')
    rc, out, err = await _gh('pr', 'checkout', str(ctx.number), cwd=cwd)
    if rc != 0:
        raise Exception(f'could not check out PR #{ctx.number}: {err or out}')


async def _git_branch(cwd: str) -> str:
    rc, out, err = await _git('branch', '--show-current', cwd=cwd)
    if rc != 0:
        raise Exception(f'could not determine the current branch: {err}')
    return out


def _pr_number(url: str) -> int:
    match = re.search(r'/pull/(\d+)(?:[/?#]|$)', url)
    if not match:
        raise ValueError(f'not a pull-request URL: {url}')
    return int(match.group(1))


@dataclasses.dataclass(frozen=True)
class PRComment:
    id: int
    body: str
    url: str
    path: str
    review: bool


def _finding(comment: PRComment) -> dict[str, Any]:
    return {
        'name': 'PRCommentReview' if comment.review else 'PRCommentIssue',
        'label': str(comment.id), 'severity': 'MAJOR',
        'location': comment.path, 'desc': comment.body, 'support': comment.url,
    }


async def _comment_page(repo: str, number: int, review: bool, cwd: str) -> list[dict[str, Any]]:
    kind = 'pulls' if review else 'issues'
    comments: list[dict[str, Any]] = []
    for page in range(1, 101):
        rc, out, err = await _gh(
            'api', f'repos/{repo}/{kind}/{number}/comments?per_page=100&page={page}',
            cwd=cwd)
        if rc != 0:
            raise Exception(f'could not read PR comments: {err or out}')
        data = json.loads(out)
        if not isinstance(data, list):
            raise Exception(
                'could not read PR comments: unexpected response shape')
        comments.extend(data)
        if len(data) < 100:
            break
    return comments


async def pr_comments(url: str, cwd: str) -> tuple[list[PRComment], set[int]]:
    """Return unaddressed top-level comments and the durable IDs already replied to.

    Replies carry an HTML marker with the root comment ID. That makes fresh resumes idempotent:
    a comment answered by Marsha in a previous process is not implemented or replied to again.
    """
    rc, repo_json, err = await _gh('repo', 'view', '--json', 'nameWithOwner', cwd=cwd)
    if rc != 0:
        raise Exception(
            f'could not resolve the repository owner/name: {err or repo_json}')
    repo = json.loads(repo_json).get('nameWithOwner', '')
    if not repo:
        raise Exception('could not resolve the repository owner/name')
    number = _pr_number(url)
    rc, login, err = await _gh('api', 'user', '--jq', '.login', cwd=cwd)
    if rc != 0:
        raise Exception(f'could not identify the gh user: {login or err}')
    raw = await _comment_page(repo, number, True, cwd) + await _comment_page(
        repo, number, False, cwd)
    handled: set[int] = set()
    for comment in raw:
        for match in re.finditer(r'<!--\s*marsha:addressed\s+(\d+)\s*-->', comment.get('body') or ''):
            handled.add(int(match.group(1)))
    comments: list[PRComment] = []
    for comment in raw:
        cid = comment.get('id')
        body = comment.get('body') or ''
        if not isinstance(cid, int) or cid in handled:
            continue
        user = comment.get('user') or {}
        if user.get('login') == login.strip():
            continue  # Marsha's own replies and state markers
        if comment.get('minimized'):
            continue
        if comment.get('in_reply_to_id') is not None:
            continue  # only root review threads; issue comments do not carry this field
        comments.append(PRComment(
            cid, body, comment.get('html_url') or '',
            comment.get('path') or '', 'path' in comment))
    return comments, handled


async def reply_to_comment(repo: str, number: int, comment: PRComment, body: str,
                           cwd: str) -> None:
    marked = body + f'\n\n<!-- marsha:addressed {comment.id} -->'
    if comment.review:
        payload = json.dumps({'body': marked, 'in_reply_to': comment.id})
        endpoint = f'repos/{repo}/pulls/{number}/comments'
    else:
        payload = json.dumps({'body': marked})
        endpoint = f'repos/{repo}/issues/{number}/comments'
    rc, out, err = await _gh(
        'api', endpoint, '--method', 'POST', '--input', '-', cwd=cwd,
        input=payload.encode('utf-8'))
    if rc != 0:
        raise Exception(
            f'could not reply to PR comment {comment.id}: {err or out}')


def comment_finding(comment: PRComment) -> dict[str, Any]:
    return _finding(comment)


def rejection_for(ctx: tools.ToolContext, comment: PRComment) -> str | None:
    name = 'PRCommentReview' if comment.review else 'PRCommentIssue'
    return ctx.rejection_log.get(f'{name}-{comment.id}')


def addressed_body(comment: PRComment, sha: str) -> str:
    return (f'Addressed in `{sha}` after validation and the review gate.\n\n'
            f'Original comment: {comment.url}')


def rejected_body(comment: PRComment, reason: str) -> str:
    return ('Not applying this suggestion because it conflicts with the locked specification '
            f'(or is outside its scope): {reason}\n\nOriginal comment: {comment.url}')


def no_change_body(comment: PRComment) -> str:
    return ('Verified against the locked specification and current code; no change was needed '
            f'beyond the existing implementation.\n\nOriginal comment: {comment.url}')


__all__ = [
    'PRComment', 'ResumeContext', 'addressed_body', 'checkout_resume_branch',
    'comment_finding', 'no_change_body', 'pr_comments', 'rejected_body',
    'rejection_for', 'reply_to_comment', 'resume_context', 'resume_context_for_branch',
]
