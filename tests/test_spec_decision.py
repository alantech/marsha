"""Deterministic tests for the principal-engineer spec decision (marsha.spec_decision).

`parse_spec_decision_payload` and `format_spec_decisions` are pure; `run_spec_decision` is
exercised with a mocked mapper / tool loop so no LLM or network is needed. The decision
session is a read-only review of the working tree that ends with a `$ submit` payload.
"""
import asyncio
import os
from typing import Any

from unittest.mock import patch

from marsha import spec_decision
from marsha import tools
from marsha.personas import load_persona, personas_dir

VALID = ('DECISION: keep the queue in-process\n'
         'RATIONALE: least machinery, easiest to grow\n'
         'CONSTRAINTS: none')


def test_principal_persona_file_loads() -> None:
    # Margaret is a named persona file kept out of the reviewer registry; the runner
    # appends its own stage contract, so the file itself stays identity-and-judgment only.
    name, body = load_persona(os.path.join(personas_dir(), '_spec-principal.md'))
    assert name == 'Margaret'
    assert 'principal software engineer' in body
    assert 'less complicated' in body
    assert 'more easily extensible' in body
    assert 'long-term maintainability' in body
    # Between comparable options, Margaret favors the type system over convention:
    # a standardized interface that composes over one-off patches that drift.
    assert 'type system' in body
    assert 'by convention' in body
    # For a corner case rare in the real world she favors simplicity and defers the
    # heavier handling to a future issue, rather than building it speculatively.
    assert 'rare in the real world' in body
    assert 'deferred to a future issue' in body


def test_stage_contract_names_payload_labels_and_terminal() -> None:
    # The submission protocol is the runner's: the stage contract names the labeled payload
    # lines and the terminal command that ends the session. The optional SCOPE line is the
    # decision's verification bar: when the decision settles an open review finding, it must
    # state the closed set of required behaviors and what is deliberately out of scope, so the
    # panel that follows holds the code to that bar and the critic can refute demands beyond it.
    assert 'DECISION:' in spec_decision._STAGE_CONTRACT
    assert 'RATIONALE:' in spec_decision._STAGE_CONTRACT
    assert 'CONSTRAINTS:' in spec_decision._STAGE_CONTRACT
    assert 'SCOPE:' in spec_decision._STAGE_CONTRACT
    assert 'CONTRADICTION:' in spec_decision._STAGE_CONTRACT
    assert '$ submit' in spec_decision._STAGE_CONTRACT


def test_run_spec_decision_rounds_are_a_tripwire() -> None:
    # The round budget is a runaway tripwire, not a quality budget: a well-behaved session
    # finishes in a small fraction of it.
    assert spec_decision.SPEC_DECISION_MAX_ROUNDS >= 1000


# --- parse_spec_decision_payload (strict, retry-friendly) ---------------------


def test_parse_spec_decision_payload_valid() -> None:
    assert spec_decision.parse_spec_decision_payload(VALID) == VALID


def test_parse_spec_decision_payload_strips_whitespace_padding() -> None:
    padded = '  \n' + VALID + '\n  '
    assert spec_decision.parse_spec_decision_payload(padded) == VALID


def test_parse_spec_decision_payload_accepts_contradiction_callout() -> None:
    text = ('CONTRADICTION: section 2 vs section 7\n'
            'DECISION: prefer section 7\nRATIONALE: r\nCONSTRAINTS: none')
    assert spec_decision.parse_spec_decision_payload(text) == text


def test_parse_spec_decision_payload_accepts_scope_bar() -> None:
    # A decision that settles an open review finding carries the optional SCOPE line (the
    # verification bar for the panel and the critic); the whole record, bar included, is the
    # normalized contract.
    text = ('DECISION: keep project checks black-box\nRATIONALE: r\n'
            'CONSTRAINTS: none\n'
            'SCOPE: verify the CLI and HTTP contracts; no fixture-based coverage this iteration')
    assert spec_decision.parse_spec_decision_payload(text) == text


def test_parse_spec_decision_payload_requires_a_label() -> None:
    assert spec_decision.parse_spec_decision_payload(
        'I would choose option A because it is simpler') is None


def test_parse_spec_decision_payload_rejects_empty_input() -> None:
    assert spec_decision.parse_spec_decision_payload('') is None
    assert spec_decision.parse_spec_decision_payload(None) is None


def test_parse_spec_decision_payload_rejects_empty_decision_value() -> None:
    # A bare DECISION: line whose value sits on the next line is an empty decision, not a
    # decided open point: it must be malformed so the corrective bounce runs.
    assert spec_decision.parse_spec_decision_payload('DECISION:\nRATIONALE: x') is None


def test_parse_spec_decision_payload_requires_rationale_and_constraints() -> None:
    # The stage contract requires all three labeled lines: a bare DECISION (or a
    # DECISION with only its RATIONALE) is under-specified, not a binding
    # interpretation, so the corrective bounce runs instead of the record.
    assert spec_decision.parse_spec_decision_payload(
        'DECISION: use option A') is None
    assert spec_decision.parse_spec_decision_payload(
        'DECISION: use option A\nRATIONALE: simplest path') is None


def test_parse_spec_decision_payload_rejects_empty_rationale_or_constraints() -> None:
    assert spec_decision.parse_spec_decision_payload(
        'DECISION: x\nRATIONALE:\nCONSTRAINTS: none') is None
    assert spec_decision.parse_spec_decision_payload(
        'DECISION: x\nRATIONALE: r\nCONSTRAINTS:') is None


def test_parse_spec_decision_payload_contradiction_alone_is_not_a_decision() -> None:
    # A CONTRADICTION callout without the decision lines is not a decision the run
    # can hold to; it bounces like any other malformed submission.
    assert spec_decision.parse_spec_decision_payload(
        'CONTRADICTION: section 2 vs section 7') is None


# --- format_spec_decisions ------------------------------------------------------


def test_format_spec_decisions_numbered_and_separated() -> None:
    assert spec_decision.format_spec_decisions(['a', 'b']) == '1. a\n\n2. b'


def test_format_spec_decisions_empty_renders_empty() -> None:
    assert spec_decision.format_spec_decisions([]) == ''


# --- run_spec_decision (mocked mapper / tool loop) ------------------------------


def _run_decision(payloads: list[str], tmp_path: Any) -> tuple[bool, str, dict[str, Any]]:
    """Drive run_spec_decision with a scripted tool loop; capture mapper/loop args."""
    captured: dict[str, Any] = {'calls': []}
    i = {'n': 0}

    class _M:
        async def run(self, messages: Any) -> str:
            raise AssertionError('the loop drives the mapper, not the test')

    def get_mapper(system: str, **kw: Any) -> Any:
        captured['system'] = system
        captured['mapper_kwargs'] = kw
        return _M()

    async def fake_rwt(mapper: Any, request: str, ctx: Any, debug: bool = False,
                       max_rounds: int = 99, max_consecutive_failures: int | None = None,
                       history: list[dict[str, str]] | None = None) -> str:
        captured['calls'].append({'request': request, 'ctx': ctx, 'max_rounds': max_rounds,
                                  'max_consecutive_failures': max_consecutive_failures,
                                  'history': history})
        n = i['n']
        i['n'] += 1
        return payloads[n] if n < len(payloads) else payloads[-1]

    with patch.object(spec_decision, 'get_mapper', new=get_mapper), \
         patch.object(tools, 'run_with_tools', new=fake_rwt), \
         patch.object(spec_decision, '_load_principal',
                      new=lambda: ('Margaret', 'PRINCIPAL PERSONA BODY')):
        ok, text = asyncio.run(spec_decision.run_spec_decision(
            question='in-process queue or external broker?', spec_text='THE SPEC',
            todo_list='1. done', workdir=str(tmp_path), base_ref='main', model='m'))
    captured['ok'] = ok
    captured['text'] = text
    return ok, text, captured


def test_run_spec_decision_happy_path(tmp_path: Any) -> None:
    ok, text, cap = _run_decision([VALID], tmp_path)
    assert ok is True
    assert text == VALID
    # The principal engineer gets the strong mapper over the working tree, single result.
    assert cap['mapper_kwargs']['label'] == 'diff:spec-principal'
    assert cap['mapper_kwargs']['n_results'] == 1
    assert 'PRINCIPAL PERSONA BODY' in cap['system']
    assert 'DECISION:' in cap['system']
    # The request wraps the locked spec and the question as untrusted data.
    request = cap['calls'][0]['request']
    assert '[tool:spec]' in request
    assert '[tool:question]' in request
    assert 'in-process queue or external broker?' in request
    # The round budget is the runaway tripwire.
    assert cap['calls'][0]['max_rounds'] == spec_decision.SPEC_DECISION_MAX_ROUNDS


def test_run_spec_decision_bounces_malformed_to_the_same_session(tmp_path: Any) -> None:
    ok, text, cap = _run_decision(['garbage without labels', VALID], tmp_path)
    assert ok is True
    assert text == VALID
    assert len(cap['calls']) == 2
    # The bounce retains the session: the SAME history list object is passed both times, so
    # everything the session already retrieved carries into the corrective pass.
    assert cap['calls'][1]['history'] is cap['calls'][0]['history']
    assert 'Resubmit' in cap['calls'][1]['request']


def test_run_spec_decision_fails_open_after_exhausting_retries(tmp_path: Any) -> None:
    ok, text, cap = _run_decision(['still malformed'], tmp_path)
    assert ok is False
    assert 'malformed' in text
    # One initial submission plus SPEC_DECISION_RETRIES corrective attempts, no more.
    assert len(cap['calls']) == spec_decision.SPEC_DECISION_RETRIES + 1


def test_run_spec_decision_tool_failure_stops_the_session(tmp_path: Any) -> None:
    captured: dict[str, Any] = {}

    def get_mapper(system: str, **kw: Any) -> Any:
        captured['system'] = system
        return None

    async def failing_rwt(*a: Any, **k: Any) -> str:
        raise tools.ToolFailureLimitExceeded('looped')

    with patch.object(spec_decision, 'get_mapper', new=get_mapper), \
         patch.object(tools, 'run_with_tools', new=failing_rwt), \
         patch.object(spec_decision, '_load_principal',
                      new=lambda: ('Margaret', 'BODY')):
        ok, text = asyncio.run(spec_decision.run_spec_decision(
            question='q', spec_text='S', todo_list='', workdir='/nonexistent-dir',
            base_ref='main', model='m'))
    assert ok is False
    assert 'stopped' in text
