"""Tests for per-invocation token-cost accounting and spend limits."""
from __future__ import annotations

import pytest
from collections.abc import Generator
from types import SimpleNamespace
from unittest.mock import patch

from marsha import stats


@pytest.fixture(autouse=True)
def reset_usage() -> Generator[None, None, None]:
    stats.begin_invocation(None)
    yield
    stats.begin_invocation(None)


def test_recorded_usage_trips_cap_at_request_boundary() -> None:
    stats.begin_invocation(0.00005)
    stats.record_usage('gpt-6-luna', 1024, 0)

    assert stats.global_cost() == pytest.approx(0.00009765625)
    with pytest.raises(stats.PriceLimitExceeded, match='reached or exceeded'):
        stats.check_price_limit()


def test_cap_prevents_followup_request_after_threshold() -> None:
    stats.begin_invocation(0.00005)
    stats.record_usage('gpt-6-luna', 1024, 0)

    with pytest.raises(stats.PriceLimitExceeded, match='before another model request'):
        stats.ensure_price_limit('gpt-6-luna')


def test_cap_fails_closed_for_models_without_pricing() -> None:
    stats.begin_invocation(1.0)

    with pytest.raises(stats.PriceLimitExceeded, match='no token pricing'):
        stats.ensure_price_limit('custom-unknown-model')


def test_no_cap_keeps_unknown_models_usable() -> None:
    stats.begin_invocation(None)

    stats.ensure_price_limit('custom-unknown-model')
    stats.ensure_usage_available()


def test_cap_fails_closed_when_provider_omits_usage() -> None:
    stats.begin_invocation(1.0)

    with pytest.raises(stats.PriceLimitExceeded, match='returned no token usage'):
        stats.ensure_usage_available()


def test_invocation_reset_clears_usage_and_cap() -> None:
    stats.begin_invocation(1.0)
    stats.record_usage('gpt-6-luna', 1024, 2, cached_tokens=100,
                       cache_write_tokens=50)

    stats.begin_invocation(None)

    assert stats.global_cost() == 0
    assert stats.global_tokens() == (0, 0)
    assert stats.global_cache_tokens() == (0, 0)
    stats.ensure_price_limit('custom-unknown-model')


def test_openai_cached_input_bills_at_the_discount() -> None:
    # gpt-6-luna: input 0.00009765625 per 1024 tokens. prompt_tokens (1024) includes the
    # cached half; 512 bill full, 512 bill at 50%.
    with patch.object(stats, 'resolve_provider', return_value='openai'):
        stats.record_usage('gpt-6-luna', 1024, 0, cached_tokens=512)

    assert stats.global_cost() == pytest.approx(768 * 0.00009765625 / 1024)
    assert stats.global_cache_tokens() == (512, 0)


def test_anthropic_cache_slices_bill_at_their_multipliers() -> None:
    # claude-sonnet-5: input 0.0029296875 per 1024 tokens. True input total 1000 = 300 base
    # (1x) + 400 cache reads (0.1x) + 300 cache writes (1.25x) = 715 full-price equivalents.
    with patch.object(stats, 'resolve_provider', return_value='anthropic'):
        stats.record_usage('claude-sonnet-5', 1000, 0, cached_tokens=400,
                           cache_write_tokens=300)

    assert stats.global_cost() == pytest.approx(715 * 0.0029296875 / 1024)
    assert stats.global_cache_tokens() == (400, 300)


def test_format_cost_reports_cache_slices() -> None:
    stats.record_usage('gpt-6-luna', 1024, 0, cached_tokens=512)

    assert '512 cached input' in stats.format_cost()
    assert '0 cache-write input' in stats.format_cost()


def test_stage_stats_bill_openai_cached_input_at_the_discount() -> None:
    # The OpenAI path feeds the raw provider response into StageStats (usage is not
    # normalized), so the cached slice must be read from prompt_tokens_details.
    res = SimpleNamespace(
        model='gpt-6-luna',
        usage=SimpleNamespace(prompt_tokens=1024, completion_tokens=0,
                              prompt_tokens_details=SimpleNamespace(cached_tokens=512)))
    with patch.object(stats, 'resolve_provider', return_value='openai'):
        stage = stats.StageStats('s', 0, 0)
        stage.update([res])

    model = stage.models['gpt-6-luna']
    assert model.input_tokens == 1024
    # 512 full + 512 at 50% = 768 full-price equivalents.
    assert model.input_cost == pytest.approx(768 * 0.00009765625 / 1024)
