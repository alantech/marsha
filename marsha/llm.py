from __future__ import annotations

import asyncio
import dataclasses
import json
import os
import re
import time
import traceback
import sys
from typing import Any, Callable, cast

from marsha import backends, tools
from marsha.config import resolve_model, resolve_strong_model
from marsha.context import budget_tokens, estimate_tokens, fits, resolve_context_window
from marsha.findings import Finding
from marsha.meta import MarshaMeta, void_note
from marsha.log import log
from marsha.parse import write_files_from_markdown, format_marsha_for_llm, split_preamble
from marsha.personas import (
    build_registry, resolve_loop_reviewers, load_editor, run_personas,
    actionable_findings, format_findings, prior_round_block, parse_severities,
    parse_compacted_findings,
)
from marsha.stats import stats
from marsha.term import print_diagnostic
from marsha.utils import read_file, write_file, prettify_time_delta
from marsha.llm_client import get_client
from marsha.mappers import get_mapper
from marsha.spec_check import analyze_spec

# The strong model (default gpt-5.6-terra) runs the impl/correction review loops and the
# test-fixing calls at extra-high reasoning: those are the highest-stakes edits (they may rewrite
# code or the oracle), so they get the most reasoning budget the model offers.
STRONG_REASONING_EFFORT = 'xhigh'


def parse_diagnosis(text: str) -> dict[str, str]:
    """Parse the structured failure diagnosis; raise on anything malformed"""
    t = text.strip()
    if t.startswith('```'):
        t = t.split('\n', 1)[1] if '\n' in t else ''
        if t.rstrip().endswith('```'):
            t = t.rstrip()[:-3]
    try:
        obj = json.loads(t)
    except json.JSONDecodeError:
        start, end = t.find('{'), t.rfind('}')
        if start == -1 or end <= start:
            raise Exception(
                f'No JSON object in diagnosis response: {text[:200]}')
        obj = json.loads(t[start:end + 1])
    if not isinstance(obj, dict):
        raise Exception(f'Invalid diagnosis response: {text[:200]}')
    fault = obj.get('fault')
    if fault not in ('implementation', 'test'):
        raise Exception(f'Invalid diagnosis response: {text[:200]}')
    reason = obj.get('reason', '')
    if not isinstance(reason, str):
        raise Exception(f'Invalid diagnosis response: {text[:200]}')
    return {'fault': fault, 'reason': reason}


async def gpt_test_suite(meta: MarshaMeta, tool_use: bool = True,
                         retries: int = 3, debug: bool = False) -> str:
    # Generate the oracle (the test suite) first, anchored to the spec. This is the
    # authoritative artifact the implementation will be judged against.
    b = backends.current()
    system = b.oracle_prompt(meta)
    # The run was invoked in a repository: give the context its workdir so the sandboxed read
    # tools this phase advertises (list-tree, summarize, find-in-file) can
    # actually read files.
    ctx = tools.ToolContext(
        backend=b, phase='gen', workdir=os.getcwd(), completion_mode='submit')
    if tool_use:
        system += tools.tool_instructions(ctx)
    gpt_gen_test = get_mapper(system, n_results=1,
                              stats_stage='first_stage', label='oracle-gen')
    marsha_for_test_llm = format_marsha_for_llm(meta)
    if debug:
        print(f'''marsha_for_llm =
    ---- start ----
{marsha_for_test_llm}
    ---- end ----''')
    try:
        if tool_use:
            doc: str = await tools.run_with_tools(
                gpt_gen_test, marsha_for_test_llm, ctx, debug=debug)
        else:
            doc = await gpt_gen_test.run(marsha_for_test_llm)
        if not b.validate_markdown(doc, 'oracle', meta.filename):
            if debug:
                print(f'''[Oracle] Invalid doc:
{doc}''')
            raise Exception('Invalid output format')
        return doc
    except Exception:
        if debug:
            print(
                f'Failed to generate test suite. Retries left = {retries}. Retrying...')
        if retries > 0:
            return await gpt_test_suite(meta, tool_use, retries - 1, debug)
        else:
            raise Exception('Failed to generate test suite', meta.filename)


async def _run_editor(loop: str, meta: MarshaMeta, user_message: str, model: str | None, stats_stage: str | None,
                      debug: bool = False, retries: int = 2, tool_ctx: tools.ToolContext | None = None) -> tuple[str | None, str]:
    # One implementor (editor) iteration: load the loop's editor prompt, run it, and split its
    # response into (preamble, artifact). Returns (artifact, preamble), or (None, '') on failure.
    # `tool_ctx`, when set, enables the fake terminal for the editor (see marsha.tools).
    b = backends.current()
    _, system = load_editor(loop)
    system = system.format(filename=meta.filename, void_note=void_note(meta),
                           target_version=b.target_version)
    if tool_ctx is not None:
        tool_ctx = dataclasses.replace(tool_ctx, completion_mode='submit')
        system += tools.tool_instructions(tool_ctx)
    if loop == 'impl':
        first_header = b.source_name(meta.filename)

        def validate(artifact: str) -> bool:
            return b.validate_markdown(artifact, 'impl', meta.filename)
    else:
        first_header = b.test_name(meta.filename)

        def validate(artifact: str) -> bool:
            return b.validate_markdown(artifact, 'oracle', meta.filename)
    for attempt in range(retries):
        try:
            mapper = get_mapper(system, n_results=1,
                                stats_stage=stats_stage, model=model, label=f'{loop}-editor')
            if tool_ctx is not None:
                doc = await tools.run_with_tools(mapper, user_message, tool_ctx, debug=debug)
            else:
                doc = await mapper.run(user_message)
            preamble, artifact = split_preamble(doc, first_header)
            if not validate(artifact):
                if debug:
                    print(f'[Editor {loop}] Invalid artifact:\n{doc}')
                raise Exception('Invalid output format')
            return artifact, preamble
        except Exception:
            if debug:
                print(f'[Editor {loop}] attempt {attempt + 1} failed')
            if attempt == retries - 1:
                return None, ''
    return None, ''


_COMPACT_PROMPT = '''You are consolidating a list of code-review findings before they are posted to a pull request.
You are given findings, one per line, each referenced by a [Name-Label]. Different reviewers (the names) may have raised the same point, and some findings may already be resolved or no longer needed.
Reduce the list by doing ALL of the following:
1. Drop any finding that is NOT a real, actionable defect. A real defect is a concrete, verified problem in the current code: a correctness or safety bug, a spec/oracle violation, or a change that measurably degrades quality, reliability, or performance. The SEVERITY label is only a reviewer's opinion, not a verdict, so judge the ACTUAL impact. Drop findings whose impact is nil or merely theoretical, including: a stylistic or readability preference; a robustness/scale concern with no realistic trigger (e.g. "only matters if there are more than N items", "could hide a transient error that callers already handle"); a micro-optimization with no evidence of real cost; or anything the surrounding code already handles.
2. Drop any finding that is already resolved, superseded, or no longer needs to be acted on.
3. When two or more findings make the same point, keep ONLY the single most detailed one and drop the rest. Preserve the exact [Name-Label] of the most detailed one.
4. When two findings make contradictory claims about the same code, keep only the one grounded in the actual code and drop the other.
Keep ONLY findings a developer would actually act on. When in doubt whether a finding changes anything real, drop it.
You MUST preserve each kept finding's [Name-Label] exactly as it was given: do not rename, renumber, or invent labels. The reduced list may therefore skip some letter/number combinations.
Respond with ONLY the reduced list, one finding per line, in exactly the format you were given:
- [Name-Label] SEVERITY <location> - <description>
Output no prose, no numbering, no code fences, and no finding that was not in the input. If no findings should be kept, respond with exactly: NO FINDINGS
 '''

_DIFF_COMPACT_PROMPT = '''You are consolidating a list of code-review findings before the implementor addresses them.
You are given findings, one per line, each referenced by a [Name-Label]. Different reviewers (the names) may have raised the same point.
This is an internal implementation review: the implementor will act on every finding that survives. Be conservative — only drop findings that are clearly redundant.
Reduce the list by doing ONLY the following:
1. When two or more NIT findings make the same point (same file, same pattern, same suggestion), keep ONLY the single most detailed one and drop the rest. The kept one should be clear enough that the implementor can recognize the pattern applies to other instances as well.
2. When two findings make contradictory claims about the same code, keep only the one grounded in the actual code and drop the other.
Do NOT drop MAJOR or MINOR findings regardless of how theoretical or stylistic they appear. Do NOT drop a NIT that makes a unique point not made by any other finding. When in doubt, keep it.
You MUST preserve each kept finding's [Name-Label] exactly as it was given: do not rename, renumber, or invent labels. The reduced list may therefore skip some letter/number combinations.
Respond with ONLY the reduced list, one finding per line, in exactly the format you were given:
- [Name-Label] SEVERITY <location> - <description>
Output no prose, no numbering, no code fences, and no finding that was not in the input. If no findings should be kept, respond with exactly: NO FINDINGS
 '''


# The implementor-side consolidation for `marsha diff`: unlike the internal (_DIFF_COMPACT) and
# posted (_COMPACT) variants, this may merge findings of ANY severity when they share a root
# cause (that is the point — a panel of reviewers restates one issue many times). It keeps the
# highest severity and the most detailed description of each group and preserves one [Name-Label]
# per group so the implementor's todo/history keys and provenance survive.
_IMPL_CONSOLIDATE_PROMPT = '''You are consolidating a list of code-review findings before the implementor addresses them.
You are given findings, one per line, each referenced by a [Name-Label]. Several independent reviewers may raise the SAME root cause (the same underlying problem) with different wording, at nearby lines, or from different angles.
Reduce the list by doing ONLY the following:
1. When two or more findings describe the SAME root cause — the same underlying problem in the same area of the code — keep ONLY the single most detailed one, at the highest severity of the group, and drop the rest. Merge these regardless of severity; a MAJOR restated by three reviewers is still one root cause.
2. When two findings make contradictory claims about the same code, keep only the one grounded in the actual code and drop the other.
Do NOT merge findings that are genuinely DIFFERENT problems (different behavior, different requirement, different file or component). When in doubt whether two findings share a root cause, keep them separate.
You MUST preserve each kept finding's [Name-Label] exactly as it was given: do not rename, renumber, or invent labels. The reduced list may therefore skip some letter/number combinations.
Respond with ONLY the reduced list, one finding per line, in exactly the format you were given:
- [Name-Label] SEVERITY <location> - <description>
Output no prose, no numbering, no code fences, and no finding that was not in the input. If no findings should be kept, respond with exactly: NO FINDINGS
  '''


def _trim_findings_to_budget(findings: list[Finding], fits_check: Callable[[
                             list[Finding]], bool]) -> list[Finding]:
    # Deterministic last-resort reduction: drop findings from lowest to highest severity until
    # fits_check passes (or nothing is left). Guarantees the editor never receives an over-budget
    # prompt unless even the highest-severity findings alone exceed it.
    order = {'NIT': 0, 'MINOR': 1, 'MAJOR': 2}
    current = list(findings)
    while not fits_check(current) and current:
        worst = min(current, key=lambda f: order.get(f['severity'], 1))
        current.remove(worst)
    return current


async def consolidate_findings(context_block: str, findings: list[Finding],
                               model: str | None, debug: bool = False,
                               retries: int = 3, allow_empty: bool = False,
                               reasoning_effort: str | None = None,
                               seed: int | None = None,
                               internal: bool = False,
                               prompt: str | None = None) -> list[Finding]:
    # An LLM pass that shrinks a findings list before it is posted or acted upon. For
    # external reviews (`internal=False`), it aggressively drops non-defects (style,
    # theoretical concerns, micro-opts). For internal implementation reviews
    # (`internal=True`), it only merges repetitive NITs — all MAJOR and MINOR findings
    # survive so the implementor can address them. Tries up to `retries` times, keeping
    # the smallest well-formed result strictly smaller than the input; otherwise it
    # returns the input unchanged. `context_block` is the surrounding context.
    prompt = prompt or (_DIFF_COMPACT_PROMPT if internal else _COMPACT_PROMPT)
    gpt = get_mapper(prompt, n_results=1,
                     stats_stage='third_stage', model=model, label='compact',
                     reasoning_effort=reasoning_effort, seed=seed)
    user = f'''{context_block}
# Review findings to reduce

{format_findings(findings)}'''
    best = findings
    floor = 0 if allow_empty else 1
    shrinks: list[list[Finding]] = []
    for attempt in range(retries):
        try:
            text = await gpt.run(user)
            compacted = parse_compacted_findings(text)
            # A valid shrink is within the floor and strictly smaller than the ORIGINAL input;
            # tracking against the input (not the current best) lets a later non-empty shrink be
            # recorded even after an earlier attempt already collapsed best to
            # empty.
            if floor <= len(compacted) < len(findings):
                if len(compacted) < len(best):
                    best = compacted
                shrinks.append(compacted)
        except Exception as e:
            if debug:
                print(f'[Compact] attempt {attempt + 1} failed: {e!r}')
    # A review (allow_empty) must not be zeroed by a single flaky empty response: if the smallest
    # result is empty but some attempt shrank to a non-empty list, keep that one - surfacing a
    # finding beats dropping it on a malformed or uncertain response. A genuine, consistent
    # "no findings" (empty on every attempt) still returns empty.
    if floor == 0 and not best:
        non_empty = [c for c in shrinks if c]
        if non_empty:
            best = min(non_empty, key=len)
    return best


async def compact_findings(meta: MarshaMeta, findings: list[Finding], model: str | None,
                           debug: bool = False, retries: int = 2, prior_context: str = '') -> list[Finding]:
    # Shrink the findings list to fit the editor's context budget (see
    # consolidate_findings).
    return await consolidate_findings(
        f'{format_marsha_for_llm(meta)}\n{prior_context}', findings, model, debug, retries)


async def _budgeted_findings(meta: MarshaMeta, findings: list[Finding], build: Callable[[
                             list[Finding]], str], model: str | None, args: Any, debug: bool = False) -> list[Finding]:
    # Ensure the editor prompt build(findings) fits the context budget. If not, compact the
    # findings (LLM), then deterministically trim by severity, so the editor never receives an
    # over-budget prompt. If the budget cannot be determined (e.g. no client in a test harness),
    # skip budgeting and send the findings as-is. Returns the (possibly
    # reduced) findings.
    override = getattr(args, 'context_window', None)
    cap = getattr(args, 'context_cap', 0.5)
    try:
        ctx = await resolve_context_window(
            model=model, client=get_client(), override=override)
    except Exception:
        return findings

    def fits_check(current: list[Finding]) -> bool:
        return fits(build(current), ctx, cap)
    if fits_check(findings):
        log(f'editor prompt ~{estimate_tokens(build(findings))} tokens, within budget '
            f'{budget_tokens(ctx, cap)}; no compaction needed')
        return findings
    log(f'editor prompt ~{estimate_tokens(build(findings))} tokens exceeds budget '
        f'{budget_tokens(ctx, cap)}; compacting {len(findings)} findings')
    reduced = await compact_findings(meta, findings, model, debug=debug)
    if fits_check(reduced):
        return reduced
    log('compaction insufficient; trimming lowest-severity findings to fit')
    return _trim_findings_to_budget(reduced, fits_check)


def _oracle_review_message(meta: MarshaMeta, oracle_md: str) -> str:
    return f'''{format_marsha_for_llm(meta)}
{void_note(meta)}

# The current test suite (oracle)

{oracle_md}'''


def _oracle_editor_message(
        meta: MarshaMeta, oracle_md: str, findings: list[Finding]) -> str:
    return f'''{format_marsha_for_llm(meta)}

# The current test suite (oracle)

{oracle_md}

# Review findings to address

{format_findings(findings)}'''


async def optimize_test_suite(
        meta: MarshaMeta, oracle_md: str, args: Any, debug: bool = False) -> str:
    # Per-phase inner loop for the oracle: run the reviewer personas, hand their findings to the
    # editor (Wren), and iterate until there are no actionable findings or the
    # suite stabilizes.
    level = args.optimize
    if level <= 0:
        return oracle_md
    tool_ctx = None if args.no_tools else tools.ToolContext(
        backend=backends.current(), phase='oracle-opt', workdir=os.getcwd(),
        completion_mode='submit')
    registry = build_registry()
    reviewers = resolve_loop_reviewers('oracle', args.test_personas, registry)
    model = resolve_model()
    severities = parse_severities(args.optimize_severity)
    prior_findings: list[Finding] = []
    prior_preamble: str = ''
    for i in range(level):
        log(f'oracle loop iteration {i + 1}/{level}: running reviewers')
        if tool_ctx is not None:
            # The editor applies the prior iteration's findings and changes the files, so a
            # summarize/find-in-file cached before the edit would describe the
            # old content.
            tool_ctx.read_cache = {}
        user_message = _oracle_review_message(meta, oracle_md)
        if i > 0:
            user_message += prior_round_block(prior_findings, prior_preamble)
        findings = await run_personas(reviewers, user_message, model, 'first_stage', debug,
                                      loop='oracle', guidance=backends.current().persona_guidance(),
                                      tool_ctx=tool_ctx)
        actionable = actionable_findings(findings, severities)
        if not actionable:
            if debug:
                print(
                    f'[Optimize oracle] iteration {i + 1}: no actionable findings, converged')
            break
        actionable = await _budgeted_findings(
            meta, actionable,
            lambda fs: _oracle_editor_message(meta, oracle_md, fs),
            model, args, debug)
        artifact, preamble = await _run_editor(
            'oracle', meta, _oracle_editor_message(
                meta, oracle_md, actionable),
            model, 'first_stage', debug, tool_ctx=tool_ctx)
        if artifact is None:
            if debug:
                print(
                    f'[Optimize oracle] iteration {i + 1}: editor failed, stopping')
            break
        if artifact.strip() == oracle_md.strip():
            if debug:
                print(
                    f'[Optimize oracle] iteration {i + 1}: suite unchanged, converged')
            break
        if debug:
            print(f'[Optimize oracle] iteration {i + 1}: suite updated')
        oracle_md = artifact
        prior_findings, prior_preamble = actionable, preamble
    return oracle_md


async def gpt_implementation(meta: MarshaMeta, oracle_md: str, n_results: int,
                             tool_use: bool = True, retries: int = 3, debug: bool = False) -> list[str]:
    # Generate implementations against the (already generated) oracle. The implementation
    # must satisfy the spec AND pass the provided test suite; on any conflict
    # the spec wins.
    b = backends.current()
    system = b.impl_prompt(meta)
    ctx = tools.ToolContext(
        backend=b, phase='gen', workdir=os.getcwd(), completion_mode='submit')
    if tool_use:
        system += tools.tool_instructions(ctx)
    marsha_for_code_llm = format_marsha_for_llm(meta)
    user_request = f'''{marsha_for_code_llm}

## The unit test suite your implementation must pass

{oracle_md}'''
    if debug:
        print(f'''marsha_for_llm =
    ---- start ----
{marsha_for_code_llm}
    ---- end ----''')
    if tool_use:
        # One tool-aware conversation per candidate, all in parallel: each candidate
        # may independently look up the information it needs.
        async def one_candidate() -> str:
            mapper = get_mapper(system, n_results=1,
                                stats_stage='first_stage', label='impl-gen')
            return cast(str, await tools.run_with_tools(mapper, user_request, ctx, debug=debug))
        tasks = [asyncio.create_task(one_candidate())
                 for _ in range(n_results)]
        try:
            reses = list(await asyncio.gather(*tasks))
        except Exception:
            for task in tasks:
                task.cancel()
            raise
    else:
        gpt_gen_code = get_mapper(system, n_results=n_results,
                                  stats_stage='first_stage', label='impl-gen')
        reses = await gpt_gen_code.run(user_request)
        if isinstance(reses, str):
            # run() returns a bare string for a single result; normalize to a
            # list so -n 1 works.
            reses = [reses]
    # The output should be a valid list of implementation Markdown documents (code + optional
    # manifest). Parse each one and keep the valid docs; if none are valid,
    # retry.
    try:
        mds: list[str] = []
        for doc in reses:
            if b.validate_markdown(doc, 'impl', meta.filename):
                mds.append(doc)
            else:
                if debug:
                    print(f'''[Implementation] Invalid doc:
{doc}''')
        if len(mds) == 0:
            raise Exception('Invalid output format')
        return mds
    except Exception:
        if debug:
            print(
                f'Failed to generate implementation. Retries left = {retries}. Retrying...')
        if retries > 0:
            return await gpt_implementation(
                meta, oracle_md, n_results, tool_use, retries - 1, debug)
        else:
            raise Exception('Failed to generate code', meta.filename)


def _impl_review_message(meta: MarshaMeta, oracle: str, code: str) -> str:
    b = backends.current()
    return f'''{format_marsha_for_llm(meta)}

# The unit test suite (oracle) the implementation must keep passing

{oracle}

# The current implementation

{b.code_block(code)}'''


def _impl_editor_message(meta: MarshaMeta, oracle: str,
                         code: str, findings: list[Finding]) -> str:
    b = backends.current()
    return f'''{format_marsha_for_llm(meta)}

# The unit test suite (oracle) the implementation must keep passing

{oracle}

# The current implementation

{b.code_block(code)}

# Review findings to address

{format_findings(findings)}'''


def _artifact_root(code_file: str, source_name: str) -> str:
    """Return the project root from a source artifact's relative backend path."""
    absolute = os.path.abspath(code_file)
    suffix = os.path.normpath(source_name)
    marker = os.sep + suffix
    if absolute.endswith(marker):
        return absolute[:-len(marker)] or os.path.abspath(os.curdir)
    return os.path.dirname(absolute)


async def optimize_implementation(
        args: Any, meta: MarshaMeta, files: list[str], debug: bool = False) -> None:
    # Per-phase inner loop for the implementation, run after the candidate already passes the
    # oracle. Reviewer personas propose findings; the editor (Cody) applies them; the guardrail
    # re-runs the oracle and reverts any change that regresses, so the loop
    # can never ship broken.
    level = args.optimize
    if level <= 0:
        return
    b = backends.current()
    code_file = next(file for file in files if file.endswith(
        b.source_name(meta.filename)))
    test_file = code_file if b.inline_oracle else next(
        file for file in files if file.endswith(b.test_name(meta.filename)))
    req_files = [file for file in files if file.endswith(b.manifest_name())]
    req_file = req_files[0] if req_files else None
    subdir = _artifact_root(code_file, b.source_name(meta.filename))
    source = cast(str, read_file(code_file))
    oracle = (b.oracle_from_source(source) if b.inline_oracle
              else cast(str, read_file(test_file)))
    # The candidate already passed the oracle, so its declared dependencies are installed in a
    # candidate venv: the installed-env tools can introspect it. Absent a venv, build_commands
    # drops those tools and the phase degrades to the base set.
    tool_ctx = None if args.no_tools else tools.ToolContext(
        backend=b, phase='impl-opt', workdir=subdir,
        completion_mode='submit')
    registry = build_registry()
    reviewers = resolve_loop_reviewers('impl', args.impl_personas, registry)
    model = resolve_strong_model()
    severities = parse_severities(args.optimize_severity)
    prior_findings: list[Finding] = []
    prior_preamble: str = ''
    for i in range(level):
        log(f'impl loop iteration {i + 1}/{level}: running reviewers')
        if tool_ctx is not None:
            # The editor applies the prior iteration's findings and changes the files, so a
            # summarize/find-in-file cached before the edit would describe the
            # old content.
            tool_ctx.read_cache = {}
        current_source = cast(str, read_file(code_file))
        current_code = (b.implementation_from_source(current_source)
                        if b.inline_oracle else current_source)
        user_message = _impl_review_message(meta, oracle, current_code)
        if i > 0:
            user_message += prior_round_block(prior_findings, prior_preamble)
        findings = await run_personas(reviewers, user_message, model, 'third_stage', debug,
                                      loop='impl', guidance=b.persona_guidance(), tool_ctx=tool_ctx,
                                      reasoning_effort=STRONG_REASONING_EFFORT)
        actionable = actionable_findings(findings, severities)
        if not actionable:
            if debug:
                print(
                    f'[Optimize impl] iteration {i + 1}: no actionable findings, converged')
            break
        actionable = await _budgeted_findings(
            meta, actionable,
            lambda fs: _impl_editor_message(meta, oracle, current_code, fs),
            model, args, debug)
        artifact, preamble = await _run_editor(
            'impl', meta, _impl_editor_message(
                meta, oracle, current_code, actionable),
            model, 'third_stage', debug, tool_ctx=tool_ctx)
        if artifact is None:
            if debug:
                print(
                    f'[Optimize impl] iteration {i + 1}: editor failed, stopping')
            break
        backup_code = current_source
        backup_files = {
            path: cast(str, read_file(path))
            for path in files
            if b.inline_oracle and os.path.isfile(path)
        }
        backup_req = cast(str, read_file(req_file)) if (
            req_file and os.path.exists(req_file)) else None
        if b.inline_oracle:
            for name, content in b.compose(artifact, oracle).items():
                path = os.path.join(subdir, name)
                os.makedirs(os.path.dirname(path), exist_ok=True)
                write_file(path, content)
        else:
            write_files_from_markdown(artifact, subdir=subdir)
        if read_file(code_file) == backup_code:
            if debug:
                print(
                    f'[Optimize impl] iteration {i + 1}: unchanged, converged')
            break
        passed, _ = await b.run_tests(code_file, test_file, req_file, debug)
        if passed:
            if debug:
                print(f'[Optimize impl] iteration {i + 1}: improvement kept')
            prior_findings, prior_preamble = actionable, preamble
        else:
            if b.inline_oracle:
                for path, content in backup_files.items():
                    write_file(path, content)
            else:
                write_file(code_file, backup_code)
            if backup_req is not None and req_file is not None:
                write_file(req_file, backup_req)
            if debug:
                print(
                    f'[Optimize impl] iteration {i + 1}: regressed, reverted')
    return


async def fix_file(marsha_filename: str, filename: str,
                   lint_text: str, retries: int = 3, debug: bool = False) -> None:
    b = backends.current()
    code = cast(str, read_file(filename))
    gpt_fix = get_mapper(b.lint_fix_prompt(filename),
                         stats_stage='second_stage', label='lint-fix')
    fixed_code = await gpt_fix.run(f'''# {filename}

{b.code_block(code)}

# lint results

```
{lint_text}
```''')
    # The output should be a valid Markdown document. Parse it and return the parsed doc, on failure
    # try again (or fully error out, for now)
    try:
        if not b.validate_markdown(fixed_code, 'unit', filename):
            if debug:
                print(f'''[Second stage] Invalid doc:
{fixed_code}''')
            raise Exception('Invalid output format')
        write_files_from_markdown(fixed_code)
    except Exception:
        if retries > 0:
            return await fix_file(marsha_filename, filename, lint_text, retries - 1, debug)
        else:
            raise Exception('Failed to generate code', lint_text)


async def lint_and_fix_files(
        marsha_filename: str, files: list[str], max_depth: int = 4, debug: bool = False) -> None:
    if max_depth == 0:
        raise Exception('Failed to fix code', files)
    # The backend lints (style + semantics) with the target toolchain; we lint to catch coarse
    # errors like undefined names, not every style nit — the output goes through the backend
    # formatter anyway.
    lints_by_file = backends.current().lint_files(files)

    if all(len(v) == 0 for v in lints_by_file.values()):
        return

    jobs = []
    for file in files:
        file_lints = lints_by_file.get(file, [])
        if len(file_lints) > 0:
            lint_text = '\n'.join(file_lints)
            jobs.append(fix_file(marsha_filename, file,
                        lint_text, debug=debug))
    await asyncio.gather(*jobs)

    await lint_and_fix_files(marsha_filename, files, max_depth - 1, debug)


async def diagnose_failure(meta: MarshaMeta, code: str, tests: str,
                           results: str, retries: int = 2) -> dict[str, str]:
    # Read-only: decide whether the implementation or a test is at fault. Uses the standard
    # (cheap) model, since the safety property is enforced structurally, not by this call.
    b = backends.current()
    gpt_diag = get_mapper(b.diagnose_prompt(), n_results=1,
                          stats_stage='third_stage', label='diagnose')
    user_request = f'''{format_marsha_for_llm(meta)}

# {b.source_name(meta.filename)}

{b.code_block(code)}

# {b.test_name(meta.filename)}

{b.code_block(tests)}

# Test Results

{results}'''
    try:
        return parse_diagnosis(await gpt_diag.run(user_request))
    except Exception:
        if retries > 0:
            return await diagnose_failure(meta, code, tests, results, retries - 1)
        # If diagnosis keeps failing, fall back to the common case (fix the
        # implementation)
        return {'fault': 'implementation',
                'reason': 'diagnosis unavailable; defaulting to fixing the implementation'}


async def fix_implementation(meta: MarshaMeta, code: str, tests: str,
                             results: str, reason: str, retries: int = 3, debug: bool = False) -> str:
    # Edit ONLY the implementation. The oracle is provided as fixed context and is never
    # part of the editable output, so this path structurally cannot touch the
    # test suite.
    b = backends.current()
    gpt_fix = get_mapper(b.fix_impl_prompt(meta), model=resolve_strong_model(),
                         reasoning_effort=STRONG_REASONING_EFFORT,
                         stats_stage='third_stage', label='impl-fix')
    user_request = f'''{format_marsha_for_llm(meta)}

# {b.source_name(meta.filename)}

{b.code_block(code)}

# {b.test_name(meta.filename)}

{b.code_block(tests)}

# Test Results

{results}

# Diagnosis

The implementation is at fault: {reason}'''
    fixed_code: str = await gpt_fix.run(user_request)
    try:
        if not b.validate_markdown(fixed_code, 'impl', meta.filename):
            if debug:
                print(f'''[Fix implementation] Invalid doc:
{fixed_code}''')
            raise Exception('Invalid output format')
        return fixed_code
    except Exception:
        if retries > 0:
            return await fix_implementation(meta, code, tests, results, reason, retries - 1, debug)
        else:
            raise Exception('Failed to fix implementation', meta.filename)


async def correct_test(meta: MarshaMeta, code: str, tests: str, results: str,
                       reason: str, retries: int = 3, debug: bool = False) -> str:
    # The "punt back": the only path that may edit the oracle, and only spec-anchored. It must
    # justify every change by the assignment and must never weaken a test that is actually
    # correct (so a misrouted diagnosis degrades to a no-op rather than a bent
    # test).
    b = backends.current()
    gpt_fix = get_mapper(b.correct_test_prompt(meta), model=resolve_strong_model(),
                         reasoning_effort=STRONG_REASONING_EFFORT,
                         stats_stage='third_stage', label='test-correct')
    user_request = f'''{format_marsha_for_llm(meta)}

# {b.source_name(meta.filename)}

{b.code_block(code)}

# {b.test_name(meta.filename)}

{b.code_block(tests)}

# Test Results

{results}

# Diagnosis

A test is at fault: {reason}'''
    fixed_test: str = await gpt_fix.run(user_request)
    try:
        if not b.validate_markdown(fixed_test, 'oracle', meta.filename):
            if debug:
                print(f'''[Correct test] Invalid doc:
{fixed_test}''')
            raise Exception('Invalid output format')
        return fixed_test
    except Exception:
        if retries > 0:
            return await correct_test(meta, code, tests, results, reason, retries - 1, debug)
        else:
            raise Exception('Failed to correct test', meta.filename)


def _code_from_test_md(md: str) -> str:
    # Extract the python code from a single-file test markdown document
    m = re.search(r'```[^\n]*\n(.*?)\n```', md, re.DOTALL)
    return m.group(1) if m else md


def _correction_review_message(
        meta: MarshaMeta, code: str, orig_test: str, corrected_code: str, reason: str) -> str:
    b = backends.current()
    return f'''{format_marsha_for_llm(meta)}

# {b.source_name(meta.filename)}

{b.code_block(code)}

# Original test suite

{b.code_block(orig_test)}

# Corrected test suite

{b.code_block(corrected_code)}

# Diagnosis

A test is at fault: {reason}'''


def _correction_editor_message(meta: MarshaMeta, code: str, orig_test: str,
                               corrected_code: str, reason: str, findings: list[Finding]) -> str:
    return _correction_review_message(
        meta, code, orig_test, corrected_code, reason) + f'''

# Review findings to address

{format_findings(findings)}'''


async def validate_test_correction(meta: MarshaMeta, code: str, orig_test: str, corrected_md: str,
                                   reason: str, args: Any, debug: bool = False, subdir: str | None = None) -> str:
    # Third per-phase loop: reviewer personas check the test correction's reasoning and
    # spec-alignment before it is written, so the only path that can bend the oracle is itself
    # spec-anchored and double-checked. The editor (Rex) applies the findings.
    level = args.optimize
    if level <= 0:
        return corrected_md
    tool_ctx: tools.ToolContext | None = None
    if not args.no_tools and subdir is not None:
        b = backends.current()
        tool_ctx = tools.ToolContext(
            backend=b, phase='correction', workdir=subdir,
            completion_mode='submit')
    registry = build_registry()
    reviewers = resolve_loop_reviewers(
        'correction', args.fix_personas, registry)
    model = resolve_strong_model()
    severities = parse_severities(args.optimize_severity)
    prior_findings: list[Finding] = []
    prior_preamble: str = ''
    for i in range(level):
        log(f'correction loop iteration {i + 1}/{level}: running reviewers')
        if tool_ctx is not None:
            # The editor applies the prior iteration's findings and changes the files, so a
            # summarize/find-in-file cached before the edit would describe the
            # old content.
            tool_ctx.read_cache = {}
        corrected_code = _code_from_test_md(corrected_md)
        user_message = _correction_review_message(
            meta, code, orig_test, corrected_code, reason)
        if i > 0:
            user_message += prior_round_block(prior_findings, prior_preamble)
        findings = await run_personas(reviewers, user_message, model, 'third_stage', debug,
                                      loop='correction', guidance=backends.current().persona_guidance(),
                                      tool_ctx=tool_ctx, reasoning_effort=STRONG_REASONING_EFFORT)
        actionable = actionable_findings(findings, severities)
        if not actionable:
            if debug:
                print(
                    f'[Validate correction] iteration {i + 1}: no actionable findings, validated')
            break
        actionable = await _budgeted_findings(
            meta, actionable,
            lambda fs: _correction_editor_message(
                meta, code, orig_test, corrected_code, reason, fs),
            model, args, debug)
        artifact, preamble = await _run_editor(
            'correction', meta,
            _correction_editor_message(
                meta, code, orig_test, corrected_code, reason, actionable),
            model, 'third_stage', debug, tool_ctx=tool_ctx)
        if artifact is None:
            if debug:
                print(
                    f'[Validate correction] iteration {i + 1}: editor failed, keeping current correction')
            break
        if artifact.strip() == corrected_md.strip():
            if debug:
                print(
                    f'[Validate correction] iteration {i + 1}: correction validated, unchanged')
            break
        if debug:
            print(
                f'[Validate correction] iteration {i + 1}: correction revised')
        corrected_md = artifact
        prior_findings, prior_preamble = actionable, preamble
    return corrected_md


async def test_and_fix_files(
        meta: MarshaMeta, files: list[str], retries: int = 4, debug: bool = False, args: Any = None) -> None:
    if retries == 0:
        raise Exception('Failed to fix code', meta.filename)
    b = backends.current()
    code_file = next(file for file in files if file.endswith(
        b.source_name(meta.filename)))
    test_file = code_file if b.inline_oracle else next(
        file for file in files if file.endswith(b.test_name(meta.filename)))
    req_files = [file for file in files if file.endswith(b.manifest_name())]
    req_file = req_files[0] if req_files else None
    passed, test_results = await b.run_tests(code_file, test_file, req_file, debug)
    if passed is None:
        log('test suite failed to run; retrying')
        return await test_and_fix_files(meta, files, retries - 1, debug, args)
    log(f'test suite: {"passed" if passed else "FAILED"} (retries left={retries})')
    if not passed:
        if debug:
            print('Test failed, diagnosing the root cause')
            print(test_results)
        source = cast(str, read_file(code_file))
        test = (b.oracle_from_source(source) if b.inline_oracle
                else cast(str, read_file(test_file)))
        code = b.implementation_from_source(source)
        verdict = await diagnose_failure(meta, code, test, test_results)
        log(f'diagnosis: fault={verdict["fault"]} - {verdict["reason"]}')
        subdir = _artifact_root(code_file, b.source_name(meta.filename))
        if verdict['fault'] == 'test':
            if debug:
                print(f'Punting back to the test layer: {verdict["reason"]}')
            fixed = await correct_test(
                meta, code, test, test_results, verdict['reason'], debug=debug)
            if args is not None and args.optimize > 0:
                fixed = await validate_test_correction(
                    meta, code, test, fixed, verdict['reason'], args,
                    debug=debug, subdir=subdir)
            if b.inline_oracle:
                b.replace_inline_oracle(code_file, fixed)
            else:
                write_files_from_markdown(fixed, subdir=subdir)
        else:
            if debug:
                print(f'Fixing the implementation: {verdict["reason"]}')
            fixed = await fix_implementation(
                meta, code, test, test_results, verdict['reason'], debug=debug)
            if b.inline_oracle:
                for name, content in b.compose(fixed, test).items():
                    path = os.path.join(subdir, name)
                    os.makedirs(os.path.dirname(path), exist_ok=True)
                    write_file(path, content)
            else:
                write_files_from_markdown(fixed, subdir=subdir)
        # Re-run the tests recursively; the recursion ejects when they pass. The file paths are
        # stable across passes (same directory), so pass the original file list
        # down unchanged.
        return await test_and_fix_files(meta, files, retries - 1, debug, args)


async def generate_code(args: Any, meta: MarshaMeta,
                        n_results: int, debug: bool) -> list[tuple[str, str]]:
    t1 = time.time()
    b = backends.current()
    print(f'Generating {b.id} code...')
    log(f'first stage: {meta.filename} (n={n_results})')
    cands = None
    try:
        if not args.exclude_sanity_check:
            log('spec sanity check')
            check = await analyze_spec(
                format_marsha_for_llm(meta), debug=debug, stats_stage='first_stage')
            if not args.no_warn:
                for ambiguity in check['ambiguities']:
                    print_diagnostic('warning', ambiguity)
            for error in check['errors']:
                print_diagnostic('error', error)
            if not check['compilable']:
                sys.exit(1)
        # Oracle-first: generate the spec-anchored test suite, then generate implementations
        # against it. Each candidate is (impl, oracle); the oracle is the single canonical string
        # every impl is written against, and the backend composes them into the on-disk layout
        # at write time, so the impl path can never touch the oracle. With tool use on, both
        # stages may look external APIs up through the fake terminal instead of
        # guessing.
        tool_use = not args.no_tools
        oracle = await gpt_test_suite(meta, tool_use, debug=debug)
        log(f'oracle test suite generated ({len(oracle)} chars)')
        if args.optimize > 0 and not args.quick_and_dirty:
            print('Verifying test suite coverage and fidelity...')
            log(f'oracle optimize loop: {args.optimize} iteration(s)')
            oracle = await optimize_test_suite(meta, oracle, args, debug)
        log(f'generating {n_results} implementation(s)')
        impls = await gpt_implementation(meta, oracle, n_results, tool_use, debug=debug)
        cands = [(impl, oracle) for impl in impls]
        if len(cands) == 0:
            raise Exception('No valid implementation candidates')
    except Exception as e:
        print('First stage failure')
        print(e)
        if debug:
            traceback.print_tb(e.__traceback__)
        print('Retrying...')
        raise e
    finally:
        t2 = time.time()
        stats.first_stage.total_time = prettify_time_delta(
            t2 - t1)
    return cands


async def review_and_fix(args: Any, meta: MarshaMeta,
                         files: list[str], debug: bool = False) -> None:
    t_ssi = time.time()
    print('Parsing generated code...')
    log(f'second stage: {meta.filename} (lint & fix)')
    try:
        await lint_and_fix_files(meta.filename, files, debug=debug)
    except Exception as e:
        print('Second stage failure')
        print(e)
        raise e
    finally:
        t_ssii = time.time()
        stats.second_stage.total_time = prettify_time_delta(
            t_ssii - t_ssi)
    if debug:
        for file in files:
            print(f'# {file}\n{cast(str, read_file(file))}\n')
    t_tsi = time.time()
    print('Verifying and correcting generated code...')
    log('third stage: verify & correct')
    try:
        await test_and_fix_files(meta, files, debug=debug, args=args)
    except Exception as e:
        print('Third stage failure')
        print(e)
        raise e
    finally:
        t_tsii = time.time()
        stats.third_stage.total_time = prettify_time_delta(
            t_tsii - t_tsi)
    if args.optimize > 0:
        print('Optimizing implementation...')
        log(f'impl optimize loop: {args.optimize} iteration(s)')
        await optimize_implementation(args, meta, files, debug)
    if debug:
        for file in files:
            print(f'# {file}\n{cast(str, read_file(file))}\n')
    print('Formatting code...')
    log('formatting')
    backends.current().format_files(files)
    if debug:
        for file in files:
            print(f'# {file}\n{cast(str, read_file(file))}\n')
