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


def test_openai_cached_input_bills_at_the_documented_discount() -> None:
    # gpt-6-luna: input 0.00009765625 per 1024 tokens, cached input at 10% of that.
    # prompt_tokens (1024) includes the cached half; 512 bill full, 512 bill at 10%.
    with patch.object(stats, 'resolve_provider', return_value='openai'):
        stats.record_usage('gpt-6-luna', 1024, 0, cached_tokens=512)

    assert stats.global_cost() == pytest.approx(563.2 * 0.00009765625 / 1024)
    assert stats.global_cache_tokens() == (512, 0)


def test_openai_cached_input_uses_each_models_documented_rate() -> None:
    # gpt-6.1-terra: input 0.0009765625 per 1024 tokens, cached input at 5% of that.
    with patch.object(stats, 'resolve_provider', return_value='openai'):
        stats.record_usage('gpt-6.1-terra', 1024, 0, cached_tokens=512)

    assert stats.global_cost() == pytest.approx(537.6 * 0.0009765625 / 1024)


def test_openai_cached_input_falls_back_to_the_conservative_default() -> None:
    # gpt-4 has no documented cached rate in the table: the 0.5 default over-estimates
    # rather than under-estimating spend, so the cap errs on the safe side.
    with patch.object(stats, 'resolve_provider', return_value='openai'):
        stats.record_usage('gpt-4', 1024, 0, cached_tokens=512)

    assert stats.global_cost() == pytest.approx(768 * 0.03 / 1024)


def test_openai_cache_writes_bill_at_the_input_price_multiple() -> None:
    # 1024 = 412 base (1x) + 512 cached (0.1x) + 100 cache writes (1.25x) = 588.2.
    with patch.object(stats, 'resolve_provider', return_value='openai'):
        stats.record_usage('gpt-6-luna', 1024, 0, cached_tokens=512,
                           cache_write_tokens=100)

    assert stats.global_cost() == pytest.approx(588.2 * 0.00009765625 / 1024)
    assert stats.global_cache_tokens() == (512, 100)


def test_long_context_surcharge_prices_the_full_request() -> None:
    # A 300K-token prompt crosses luna's 272K threshold: the FULL request bills at 2x
    # input and cached rates (200K base + 100K cached at 10%) and 1.5x output.
    with patch.object(stats, 'resolve_provider', return_value='openai'):
        stats.record_usage('gpt-6-luna', 300_000, 1_000, cached_tokens=100_000)

    expected_input = (200_000 + 100_000 * 0.1) * 2 * 0.00009765625 / 1024
    expected_output = 1_000 * 0.00048828125 * 1.5 / 1024
    assert stats.global_cost() == pytest.approx(expected_input + expected_output)


def test_long_context_threshold_is_exclusive_and_model_specific() -> None:
    with patch.object(stats, 'resolve_provider', return_value='openai'):
        stats.record_usage('gpt-6-luna', 272_000, 0)
    at_threshold = stats.global_cost()
    stats.begin_invocation(None)
    with patch.object(stats, 'resolve_provider', return_value='openai'):
        stats.record_usage('gpt-6-luna', 272_001, 0)
    above_threshold = stats.global_cost()
    stats.begin_invocation(None)
    with patch.object(stats, 'resolve_provider', return_value='openai'):
        stats.record_usage('gpt-5', 300_000, 0)
    no_surcharge_model = stats.global_cost()

    assert at_threshold == pytest.approx(272_000 * 0.00009765625 / 1024)
    assert above_threshold == pytest.approx(272_001 * 2 * 0.00009765625 / 1024)
    assert no_surcharge_model == pytest.approx(300_000 * 0.001220703125 / 1024)


def test_anthropic_has_no_long_context_surcharge() -> None:
    with patch.object(stats, 'resolve_provider', return_value='anthropic'):
        stats.record_usage('claude-sonnet-5', 300_000, 0)

    assert stats.global_cost() == pytest.approx(300_000 * 0.0029296875 / 1024)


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
    # 512 full + 512 at 10% = 563.2 full-price equivalents.
    assert model.input_cost == pytest.approx(563.2 * 0.00009765625 / 1024)
