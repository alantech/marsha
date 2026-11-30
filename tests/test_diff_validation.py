"""Tests for validation evidence and the per-cycle meta-review."""
from __future__ import annotations

import asyncio
import json
from collections.abc import Mapping
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest

from marsha import diff_validation
from marsha.diff_validation import (
    ValidationCheck,
    ValidationMetaFailure,
    run_validation_meta_review,
)
from marsha.findings import Finding


def _finding(name: str, label: str, desc: str) -> Finding:
    return {
        'name': name,
        'label': label,
        'severity': 'MAJOR',
        'location': 'src/module.py:12',
        'desc': desc,
        'support': 'The current code path does not perform the required check.',
    }


def _mapper(response: Mapping[str, Any]) -> SimpleNamespace:
    return SimpleNamespace(run=AsyncMock(return_value=json.dumps(response)))


def test_meta_review_gets_findings_and_validation_and_tracks_statuses() -> None:
    prior = [_finding('Sage', 'A1', 'old issue')]
    current = [_finding('Eli', 'B2', 'new issue')]
    response = {
        'assessments': [
            {'id': 'Sage-A1', 'status': 'resolved', 'reason': 'The check is now present.'},
            {'id': 'Eli-B2', 'status': 'open', 'reason': 'The new issue remains.'},
        ],
        'coverage_gaps': [],
        'summary': 'One prior item is fixed; current findings remain open.',
    }
    mapper = _mapper(response)
    with patch.object(diff_validation, 'get_mapper', return_value=mapper):
        result = asyncio.run(run_validation_meta_review(
            prior, current, [ValidationCheck('pytest -q', 'passed', '1 passed')],
            'test-model'))

    assert result.open_prior == []
    assert result.coverage_gaps == []
    assert mapper.run.await_args is not None
    prompt = mapper.run.await_args.args[0]
    assert 'Sage-A1' in prompt and 'Eli-B2' in prompt
    assert 'pytest -q — PASSED' in prompt
    assert 'Available commands:' not in prompt


def test_meta_review_ignores_coverage_gaps_from_ledger_model() -> None:
    response = {
        'assessments': [],
        'coverage_gaps': [{
            'requirement': 'An unreviewed requirement.',
            'description': 'This should be handled by the code review panel.',
            'location': 'src/service.py:10',
        }],
        'summary': 'No ledger findings.',
    }
    mapper = _mapper(response)
    with patch.object(diff_validation, 'get_mapper', return_value=mapper):
        result = asyncio.run(run_validation_meta_review(
            [], [], [ValidationCheck('pytest -q', 'passed')], 'test-model'))
    assert result.coverage_gaps == []


def test_meta_review_cannot_close_current_cycle_findings() -> None:
    current = [_finding('Eli', 'A1', 'current issue')]
    response = {
        'assessments': [
            {'id': 'Eli-A1', 'status': 'resolved', 'reason': 'The test passed.'},
        ],
        'coverage_gaps': [],
        'summary': 'Done.',
    }
    with patch.object(diff_validation, 'get_mapper', return_value=_mapper(response)):
        result = asyncio.run(run_validation_meta_review(
            [], current, [ValidationCheck('pytest -q', 'passed')], 'test-model'))
    assert result.open_prior == []  # current findings are retained by the outer ledger


def test_meta_review_missing_assessment_fails_closed() -> None:
    prior = [_finding('Sage', 'A1', 'prior issue')]
    response = {'assessments': [], 'coverage_gaps': [], 'summary': 'No issues.'}
    with patch.object(diff_validation, 'get_mapper', return_value=_mapper(response)):
        with pytest.raises(ValidationMetaFailure, match='assessment IDs mismatch'):
            asyncio.run(run_validation_meta_review(
                prior, [], [ValidationCheck('pytest -q', 'passed')], 'test-model'))


def test_meta_review_ignores_unknown_assessment_ids() -> None:
    prior = [_finding('Cleo', 'D12', 'the generation prompt omits a contract')]
    response = {
        'assessments': [
            {'id': 'Cleo-D12', 'status': 'open', 'reason': 'Still present.'},
            {'id': 'C-D12', 'status': 'open', 'reason': 'Unknown extra ID.'},
        ],
        'coverage_gaps': [],
        'summary': 'The prior finding remains open.',
    }
    with patch.object(diff_validation, 'get_mapper', return_value=_mapper(response)):
        result = asyncio.run(run_validation_meta_review(
            prior, [], [ValidationCheck('pytest -q', 'passed')], 'test-model'))
    assert result.open_prior == prior


def test_meta_review_preserves_prior_finding_order() -> None:
    prior = [_finding('Sage', 'B1', 'second'), _finding('Sage', 'A1', 'first')]
    response = {
        'assessments': [
            {'id': 'Sage-B1', 'status': 'open', 'reason': 'Still present.'},
            {'id': 'Sage-A1', 'status': 'open', 'reason': 'Still present.'},
        ],
        'coverage_gaps': [],
        'summary': 'Both findings remain open.',
    }
    with patch.object(diff_validation, 'get_mapper', return_value=_mapper(response)):
        result = asyncio.run(run_validation_meta_review(
            prior, [], [ValidationCheck('pytest -q', 'passed')], 'test-model'))
    assert [finding['label'] for finding in result.open_prior] == ['B1', 'A1']


# --- spec-authority adjudicator -------------------------------------------------


def _adjudication_mapper(text: str) -> SimpleNamespace:
    return SimpleNamespace(run=AsyncMock(return_value=text))


def test_adjudicate_rejected_finding_mandate() -> None:
    rejected = _finding('Sage', 'A1', 'the response body is unbounded')
    re_raised = _finding('Sage', 'C3', 'the response body is unbounded again')
    with patch.object(
            diff_validation, 'get_mapper',
            return_value=_adjudication_mapper(
                'MANDATE - the spec requires a bounded body in section 3.')) as gm:
        verdict, reason = asyncio.run(diff_validation.adjudicate_rejected_finding(
            'the locked spec text', rejected, 'the spec does not require a bound',
            re_raised, 'test-model'))
    assert verdict == 'mandate'
    assert reason == 'the spec requires a bounded body in section 3.'
    assert gm.call_args.kwargs['model'] == 'test-model'
    assert gm.call_args.kwargs['reasoning_effort'] == 'high'


def test_adjudicate_rejected_finding_close() -> None:
    rejected = _finding('Sage', 'A1', 'the response body is unbounded')
    re_raised = _finding('Sage', 'C3', 'the response body is unbounded again')
    with patch.object(
            diff_validation, 'get_mapper',
            return_value=_adjudication_mapper(
                'close - the spec streams bodies and forbids any size bound.')):
        verdict, reason = asyncio.run(diff_validation.adjudicate_rejected_finding(
            'the locked spec text', rejected, 'the spec does not require a bound',
            re_raised, 'test-model'))
    assert verdict == 'close'
    assert reason == 'the spec streams bodies and forbids any size bound.'


def test_adjudicate_rejected_finding_skips_prose_before_the_verdict() -> None:
    rejected = _finding('Sage', 'A1', 'the response body is unbounded')
    re_raised = _finding('Sage', 'C3', 'the response body is unbounded again')
    with patch.object(
            diff_validation, 'get_mapper',
            return_value=_adjudication_mapper(
                'Analyzing the two positions...\n'
                'CLOSE - the spec explicitly excludes size bounds.')):
        verdict, reason = asyncio.run(diff_validation.adjudicate_rejected_finding(
            'the locked spec text', rejected, 'r', re_raised, 'test-model'))
    assert verdict == 'close'
    assert reason == 'the spec explicitly excludes size bounds.'


def test_adjudication_prompt_covers_spec_rejection_and_re_raise() -> None:
    rejected = _finding('Sage', 'A1', 'the response body is unbounded')
    re_raised = _finding('Sage', 'C3', 'the response body is unbounded again')
    with patch.object(
            diff_validation, 'get_mapper',
            return_value=_adjudication_mapper('MANDATE - x')) as gm:
        asyncio.run(diff_validation.adjudicate_rejected_finding(
            'the locked spec text', rejected, 'the spec does not require a bound',
            re_raised, 'test-model'))
    prompt = gm.return_value.run.await_args.args[0]
    assert 'the locked spec text' in prompt
    assert 'the spec does not require a bound' in prompt
    assert 'Sage-A1' in prompt and 'Sage-C3' in prompt


def test_adjudicate_rejected_finding_unavailable_fails_toward_mandate() -> None:
    rejected = _finding('Sage', 'A1', 'the response body is unbounded')
    re_raised = _finding('Sage', 'C3', 'the response body is unbounded again')
    with patch.object(diff_validation, 'get_mapper',
                      side_effect=Exception('backend down')):
        verdict, reason = asyncio.run(diff_validation.adjudicate_rejected_finding(
            'the locked spec text', rejected, 'r', re_raised, 'test-model'))
    assert verdict == 'mandate'
    assert 'could not run' in reason


def test_adjudicate_rejected_finding_unparseable_fails_toward_mandate() -> None:
    rejected = _finding('Sage', 'A1', 'the response body is unbounded')
    re_raised = _finding('Sage', 'C3', 'the response body is unbounded again')
    with patch.object(
            diff_validation, 'get_mapper',
            return_value=_adjudication_mapper(
                'The implementor seems right; no action is needed.')):
        verdict, reason = asyncio.run(diff_validation.adjudicate_rejected_finding(
            'the locked spec text', rejected, 'r', re_raised, 'test-model'))
    assert verdict == 'mandate'
    assert 'no recognized verdict' in reason


def test_render_adjudication_includes_recorded_decisions() -> None:
    rejected = _finding('Sage', 'A1', 'the response body is unbounded')
    re_raised = _finding('Sage', 'C3', 'the response body is unbounded again')
    decisions = ['DECISION: a\nRATIONALE: r\nCONSTRAINTS: none']
    rendered = diff_validation._render_adjudication(
        'the locked spec text', rejected, 'the spec does not require a bound',
        re_raised, spec_decisions=decisions)
    assert '## Recorded interpretation decisions' in rendered
    assert 'DECISION: a' in rendered
    plain = diff_validation._render_adjudication(
        'the locked spec text', rejected, 'the spec does not require a bound', re_raised)
    assert '## Recorded interpretation decisions' not in plain


def test_adjudicate_threads_spec_decisions() -> None:
    rejected = _finding('Sage', 'A1', 'the response body is unbounded')
    re_raised = _finding('Sage', 'C3', 'the response body is unbounded again')
    with patch.object(
            diff_validation, 'get_mapper',
            return_value=_adjudication_mapper(
                'CLOSE - the contract allows this.')) as gm:
        verdict, reason = asyncio.run(diff_validation.adjudicate_rejected_finding(
            'the locked spec text', rejected, 'the spec does not require a bound',
            re_raised, 'test-model',
            spec_decisions=['DECISION: a\nRATIONALE: r\nCONSTRAINTS: none']))
    assert verdict == 'close'
    assert reason == 'the contract allows this.'
    # The decisions reach the adjudicator inside its case rendering, not just the prompt.
    request = gm.return_value.run.await_args.args[0]
    assert '## Recorded interpretation decisions' in request
    assert 'DECISION: a' in request
