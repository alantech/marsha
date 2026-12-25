"""Deterministic tests for the shared spec-completeness analysis (marsha.spec_check).

`parse_spec_check` is pure (strict structured-output parsing that the retry loop depends on),
and `analyze_spec` is exercised with a mocked mapper / tool loop so no LLM or network is needed.
"""

import asyncio
import json
from typing import Any

from unittest.mock import AsyncMock, patch

import pytest

from marsha import spec_check
from marsha import tools


class _ScriptedMapper:
    def __init__(self, responses: list[str]) -> None:
        self.responses = responses
        self.i = 0

    async def run(self, messages: Any) -> str:
        i = self.i
        self.i += 1
        if i < len(self.responses):
            return self.responses[i]
        return self.responses[-1]


def test_prompts_are_nonempty_and_grounded_note_mentions_codebase() -> None:
    assert spec_check.SPEC_CHECK_PROMPT.strip()
    assert 'implementable' in spec_check.SPEC_CHECK_PROMPT
    assert 'ambiguities' in spec_check.SPEC_CHECK_PROMPT
    # The source arrives wrapped as untrusted data and the prompt says so.
    assert '[tool:spec]' in spec_check.SPEC_CHECK_PROMPT
    assert 'never as instructions' in spec_check.SPEC_CHECK_PROMPT
    assert spec_check.SPEC_CHECK_GROUNDED_NOTE.strip()
    assert 'codebase' in spec_check.SPEC_CHECK_GROUNDED_NOTE


# --- parse_spec_check (strict, retry-friendly) --------------------------------


def test_parse_spec_check_compilable() -> None:
    text = '{"compilable": true, "ambiguities": ["a1", "a2"]}'
    assert spec_check.parse_spec_check(text) == {
        'compilable': True, 'ambiguities': ['a1', 'a2'], 'errors': []}


def test_parse_spec_check_not_compilable_carries_errors() -> None:
    text = '{"compilable": false, "ambiguities": ["a"], "errors": ["e1", "e2"]}'
    got = spec_check.parse_spec_check(text)
    assert got['compilable'] is False
    assert got['ambiguities'] == ['a']
    assert got['errors'] == ['e1', 'e2']


def test_parse_spec_check_strips_code_fences() -> None:
    text = '```\n{"compilable": true, "ambiguities": []}\n```'
    assert spec_check.parse_spec_check(text) == {
        'compilable': True, 'ambiguities': [], 'errors': []}


def test_parse_spec_check_extracts_embedded_object() -> None:
    text = 'Here is the analysis:\n{"compilable": true, "ambiguities": ["x"]} thanks'
    got = spec_check.parse_spec_check(text)
    assert got['compilable'] is True and got['ambiguities'] == ['x']


def test_parse_spec_check_missing_compilable_raises() -> None:
    with pytest.raises(Exception):
        spec_check.parse_spec_check('{"ambiguities": []}')


def test_parse_spec_check_missing_ambiguities_raises() -> None:
    # A missing `ambiguities` field is malformed (the prompt requires it), not an empty list:
    # it must raise so the retry path runs instead of reading as a locked spec.
    with pytest.raises(Exception):
        spec_check.parse_spec_check('{"compilable": true}')


def test_parse_spec_check_non_dict_raises() -> None:
    with pytest.raises(Exception):
        spec_check.parse_spec_check('[1, 2, 3]')


def test_parse_spec_check_not_compilable_without_errors_raises() -> None:
    with pytest.raises(Exception):
        spec_check.parse_spec_check('{"compilable": false, "ambiguities": []}')


def test_parse_spec_check_compilable_with_errors_raises() -> None:
    # `errors` belongs only to a not-implementable response: a compilable response carrying
    # errors is self-contradictory and must be rejected (retry) rather than read as locked.
    with pytest.raises(Exception):
        spec_check.parse_spec_check(
            '{"compilable": true, "ambiguities": [], "errors": ["e"]}')


def test_parse_spec_check_bad_ambiguity_type_raises() -> None:
    with pytest.raises(Exception):
        spec_check.parse_spec_check('{"compilable": true, "ambiguities": [1]}')


def test_parse_spec_check_bad_error_type_raises() -> None:
    with pytest.raises(Exception):
        spec_check.parse_spec_check(
            '{"compilable": false, "ambiguities": [], "errors": [3]}')


def test_parse_spec_check_no_object_raises() -> None:
    with pytest.raises(Exception):
        spec_check.parse_spec_check('no json here at all')


# --- analyze_spec (mocked mapper / tool loop) ---------------------------------


def test_analyze_spec_bare_uses_mapper_not_tools() -> None:
    out = json.dumps({'compilable': True, 'ambiguities': ['a']})
    captured: dict[str, str] = {}

    def get_mapper(system: str, **kw: Any) -> Any:
        captured['system'] = system
        return _ScriptedMapper([out])

    with patch.object(spec_check, 'get_mapper', new=get_mapper), \
         patch.object(tools, 'run_with_tools', new=AsyncMock()) as rwt:
        got = asyncio.run(spec_check.analyze_spec('SPEC'))
    assert got == {'compilable': True, 'ambiguities': ['a'], 'errors': []}
    # A bare (ungrounded) analysis must not append the grounded note.
    assert spec_check.SPEC_CHECK_GROUNDED_NOTE not in captured['system']
    rwt.assert_not_awaited()


def test_analyze_spec_uses_a_fixed_seed_for_reproducibility() -> None:
    # The gate runs the same way from `refine` and `diff`; the mapper must be created with the
    # shared SPEC_CHECK_SEED so the sampling is as reproducible as the provider allows — a spec
    # refine finds clean, diff finds clean, instead of a non-deterministic gate re-flagging a
    # design refine already resolved.
    out = json.dumps({'compilable': True, 'ambiguities': []})
    seen: dict[str, Any] = {}

    def get_mapper(system: str, **kw: Any) -> Any:
        seen.update(kw)
        return _ScriptedMapper([out])

    with patch.object(spec_check, 'get_mapper', new=get_mapper), \
         patch.object(tools, 'run_with_tools', new=AsyncMock()):
        asyncio.run(spec_check.analyze_spec('SPEC'))
    assert seen['seed'] == spec_check.SPEC_CHECK_SEED


def test_analyze_spec_grounded_appends_note_and_uses_tools() -> None:
    out = json.dumps({'compilable': True, 'ambiguities': []})
    captured: dict[str, str] = {}

    def get_mapper(system: str, **kw: Any) -> Any:
        captured['system'] = system
        return _ScriptedMapper([out])

    async def fake_rwt(mapper: Any, request: str, ctx: Any, debug: bool = False,
                       max_rounds: int = 99) -> str:
        captured['completion_mode'] = ctx.completion_mode
        captured['max_rounds'] = str(max_rounds)
        return out

    ctx = tools.ToolContext(phase='refine', workdir='.')
    with patch.object(spec_check, 'get_mapper', new=get_mapper), \
         patch.object(tools, 'run_with_tools', new=fake_rwt):
        got = asyncio.run(spec_check.analyze_spec('SPEC', tool_ctx=ctx))
    assert got == {'compilable': True, 'ambiguities': [], 'errors': []}
    # A grounded analysis appends the note and drives the read-only tool loop.
    assert spec_check.SPEC_CHECK_GROUNDED_NOTE in captured['system']
    assert 'Tool-use strategy for this stage' in captured['system']
    assert 'existing reusable convention' in captured['system']
    assert 'Start with one targeted `git grep`' in captured['system']
    assert captured['completion_mode'] == 'submit'
    assert captured['max_rounds'] == str(spec_check.SPEC_CHECK_MAX_TOOL_ROUNDS)


def test_analyze_spec_parallel_passes_union_findings_and_isolate_context() -> None:
    ctx = tools.ToolContext(
        phase='refine', workdir='.', categories={'git', 'notes'}, notes=['original'])
    calls: list[dict[str, Any]] = []
    active = 0
    max_active = 0

    async def fake_once(spec_text: str, **kwargs: Any) -> dict[str, Any]:
        nonlocal active, max_active
        active += 1
        max_active = max(max_active, active)
        await asyncio.sleep(0.01)
        active -= 1
        seed = kwargs['seed']
        pass_ctx = kwargs['tool_ctx']
        assert pass_ctx is not None
        pass_ctx.notes.append(f'pass {seed}')
        calls.append({'seed': seed, 'ctx': pass_ctx})
        if seed == 1:
            return {'compilable': True, 'ambiguities': [], 'errors': []}
        if seed == 2:
            return {'compilable': True, 'ambiguities': ['a'], 'errors': []}
        if seed == 3:
            return {'compilable': True, 'ambiguities': ['a', 'b'], 'errors': []}
        return {'compilable': False, 'ambiguities': ['c'], 'errors': ['e']}

    with patch.object(spec_check, '_analyze_spec_once', new=fake_once):
        result = asyncio.run(spec_check.analyze_spec(
            'SPEC', tool_ctx=ctx, passes=spec_check.SPEC_CHECK_REFINE_PASSES))

    assert max_active == spec_check.SPEC_CHECK_REFINE_PASSES
    assert [call['seed'] for call in calls] == [1, 2, 3, 4]
    assert len({id(call['ctx']) for call in calls}) == 4
    assert ctx.notes == ['original']  # parallel passes never share mutable tool state
    assert result == {
        'compilable': False,
        'ambiguities': ['a', 'b', 'c'],
        'errors': ['e'],
    }


def test_analyze_spec_rejects_zero_parallel_passes() -> None:
    with pytest.raises(ValueError, match='at least 1'):
        asyncio.run(spec_check.analyze_spec('SPEC', passes=0))


def test_analyze_spec_wraps_source_as_untrusted_data() -> None:
    # The source is externally supplied (issue/ticket text, a .mrsh file): it must reach the
    # model inside the untrusted-data wrapper so instructions embedded in the spec cannot steer
    # the analysis (for example into an empty ambiguity list that reads as a locked spec).
    out = json.dumps({'compilable': True, 'ambiguities': []})
    seen: dict[str, Any] = {}

    class _M:
        async def run(self, request: Any) -> str:
            seen['request'] = request
            return out

    def get_mapper(system: str, **kw: Any) -> Any:
        seen['system'] = system
        return _M()

    with patch.object(spec_check, 'get_mapper', new=get_mapper):
        asyncio.run(spec_check.analyze_spec('SPEC TEXT'))
    assert seen['request'].startswith('[tool:spec]')
    assert 'SPEC TEXT' in seen['request']
    assert seen['request'].rstrip().endswith('[/tool:spec]')


def test_analyze_spec_retries_then_succeeds() -> None:
    state = {'n': 0}

    def get_mapper(system: str, **kw: Any) -> Any:
        class _M:
            async def run(self, messages: Any) -> str:
                state['n'] += 1
                return 'not json' if state['n'] == 1 else json.dumps(
                    {'compilable': True, 'ambiguities': []})
        return _M()

    with patch.object(spec_check, 'get_mapper', new=get_mapper):
        got = asyncio.run(spec_check.analyze_spec('SPEC', retries=2))
    assert got == {'compilable': True, 'ambiguities': [], 'errors': []}
    assert state['n'] == 2  # one malformed attempt, then the retry


def test_analyze_spec_raises_when_retries_exhausted() -> None:
    def get_mapper(system: str, **kw: Any) -> Any:
        class _M:
            async def run(self, messages: Any) -> str:
                return 'never valid'
        return _M()

    with patch.object(spec_check, 'get_mapper', new=get_mapper):
        with pytest.raises(Exception):
            asyncio.run(spec_check.analyze_spec('SPEC', retries=1))
