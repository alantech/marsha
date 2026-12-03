from __future__ import annotations

from typing import Any

from marsha.config import resolve_provider
from marsha.utils import write_file

# Price per 1024 tokens (input, output), matched by longest model name prefix
PRICING_MODEL: dict[str, tuple[float, float]] = {
    'gpt-6-astra': (0.009765625, 0.048828125),
    'gpt-6.1-sol': (0.001953125, 0.009765625),
    'gpt-6.1-terra': (0.0009765625, 0.0048828125),
    'gpt-6-luna': (0.00009765625, 0.00048828125),
    'gpt-6-sol': (0.001953125, 0.009765625),
    'gpt-5.6-terra': (0.001953125, 0.01171875),
    'gpt-5-mini': (0.000244140625, 0.001953125),
    'gpt-5-nano': (0.000048828125, 0.000390625),
    'gpt-5': (0.001220703125, 0.009765625),
    'gpt-4': (0.03, 0.06),
    'gpt-3.5': (0.0015, 0.002),
    'claude-haiku-4-5': (0.0009765625, 0.0048828125),
    'claude-sonnet-5': (0.0029296875, 0.0146484375),
    'claude-opus-5': (0.0146484375, 0.0732421875),
}


def price_for(model: str) -> tuple[float, float]:
    best: str | None = None
    for prefix in PRICING_MODEL:
        if model.startswith(prefix) and (best is None or len(prefix) > len(best)):
            best = prefix
    return PRICING_MODEL[best] if best else (0.0, 0.0)


def price_known(model: str) -> bool:
    # True when the model matches a price-table entry (by prefix). For other models the price
    # is unknown, which consumers must treat as neutral (not as free).
    return any(model.startswith(prefix) for prefix in PRICING_MODEL)


# Prompt-cache economics, as multipliers on the model's base input price. OpenAI caches
# request prefixes automatically (no markers) and bills the cached portion of prompt_tokens
# at a per-model documented fraction of the base input price (gpt-6-luna and gpt-6-astra:
# 10%; gpt-6.1-sol and gpt-6.1-terra: 5%), with cache writes at 1.25x. Models without a
# documented cached rate fall back to a conservative default that over-estimates rather
# than under-estimates spend. Anthropic requires explicit cache_control breakpoints;
# cached reads bill at 0.1x and cache creation (the write of a new entry) at 1.25x.
OPENAI_CACHED_INPUT_MULTIPLIER: dict[str, float] = {
    'gpt-6-luna': 0.1,
    'gpt-6-astra': 0.1,
    'gpt-6.1-sol': 0.05,
    'gpt-6.1-terra': 0.05,
}
OPENAI_CACHED_INPUT_DEFAULT = 0.5
OPENAI_CACHE_WRITE_MULTIPLIER = 1.25
ANTHROPIC_CACHE_READ_MULTIPLIER = 0.1
ANTHROPIC_CACHE_WRITE_MULTIPLIER = 1.25


# OpenAI long-context surcharge, by model prefix: a prompt with more than the threshold
# input tokens prices the FULL request at 2x the input and cached rates and 1.5x output.
LONG_CONTEXT_THRESHOLD: dict[str, int] = {
    'gpt-6-luna': 272_000,
    'gpt-6-astra': 272_000,
    'gpt-6.1-sol': 272_000,
    'gpt-6.1-terra': 272_000,
}
LONG_CONTEXT_INPUT_MULTIPLIER = 2.0
LONG_CONTEXT_OUTPUT_MULTIPLIER = 1.5


def _cached_input_multiplier(model: str) -> float:
    """The documented OpenAI cached-input fraction for a model, longest prefix first,
    falling back to the conservative default for models without a documented rate."""
    best: str | None = None
    for prefix in OPENAI_CACHED_INPUT_MULTIPLIER:
        if model.startswith(prefix) and (best is None or len(prefix) > len(best)):
            best = prefix
    if best is None:
        return OPENAI_CACHED_INPUT_DEFAULT
    return OPENAI_CACHED_INPUT_MULTIPLIER[best]


def _long_context_threshold(model: str) -> int | None:
    best: str | None = None
    for prefix in LONG_CONTEXT_THRESHOLD:
        if model.startswith(prefix) and (best is None or len(prefix) > len(best)):
            best = prefix
    return LONG_CONTEXT_THRESHOLD[best] if best is not None else None


def long_context_multipliers(model: str, prompt_tokens: int) -> tuple[float, float]:
    """(input, output) price multipliers for one request. OpenAI prices the full request
    at 2x input and cached rates and 1.5x output when the prompt exceeds the model's
    documented long-context threshold; below it, for models without a documented
    threshold, and on Anthropic, both multipliers are 1.0."""
    if resolve_provider() == 'anthropic':
        return (1.0, 1.0)
    threshold = _long_context_threshold(model)
    if threshold is None or prompt_tokens <= threshold:
        return (1.0, 1.0)
    return (LONG_CONTEXT_INPUT_MULTIPLIER, LONG_CONTEXT_OUTPUT_MULTIPLIER)


def usage_cache_slices(usage: Any) -> tuple[int, int]:
    """(cached-read input tokens, cache-write input tokens) from a usage object, whichever
    provider shaped it: the normalized Claude Usage exposes them directly; the raw OpenAI
    usage reports the cached portion of prompt_tokens under prompt_tokens_details."""
    cached = getattr(usage, 'cache_read_tokens', 0) or 0
    cache_write = getattr(usage, 'cache_write_tokens', 0) or 0
    if not cached:
        details = getattr(usage, 'prompt_tokens_details', None)
        cached = getattr(details, 'cached_tokens', 0) or 0
    return cached, cache_write


def input_cost(model: str, prompt_tokens: int, cached_tokens: int = 0,
               cache_write_tokens: int = 0) -> float:
    """The input-side cost of one response, billing cached and cache-write tokens at the
    provider's documented rates and applying the long-context surcharge. On OpenAI,
    `prompt_tokens` INCLUDES the cached portion; on Anthropic, the caller passes the true
    input total (base + cache reads + cache writes) with the cache slices broken out
    separately. When the provider does not report a cache-write slice (OpenAI's current
    usage shape), its first-use write cost stays inside the full-price base portion."""
    in_price, _out_price = price_for(model)
    in_mult, _out_mult = long_context_multipliers(model, prompt_tokens)
    if resolve_provider() == 'anthropic':
        base = max(0, prompt_tokens - cached_tokens - cache_write_tokens)
        billed = (base
                  + cached_tokens * ANTHROPIC_CACHE_READ_MULTIPLIER
                  + cache_write_tokens * ANTHROPIC_CACHE_WRITE_MULTIPLIER)
    else:
        base = max(0, prompt_tokens - cached_tokens - cache_write_tokens)
        billed = (base
                  + cached_tokens * _cached_input_multiplier(model)
                  + cache_write_tokens * OPENAI_CACHE_WRITE_MULTIPLIER)
    return billed * in_price * in_mult / 1024


def completion_cost(model: str, completion_tokens: int,
                    prompt_tokens: int = 0) -> float:
    """The output-side cost of one response, with the long-context output surcharge."""
    _in_price, out_price = price_for(model)
    _in_mult, out_mult = long_context_multipliers(model, prompt_tokens)
    return completion_tokens * out_price * out_mult / 1024


class ModelStats:
    def __init__(self, name: str, input_tokens: int, output_tokens: int,
                 input_cost: float, output_cost: float, total_cost: float) -> None:
        self.name = name
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens
        self.input_cost = input_cost
        self.output_cost = output_cost
        self.total_cost = total_cost


class StageStats:
    def __init__(self, name: str, total_time: int | str, total_calls: int) -> None:
        self.name = name
        self.total_time = total_time
        self.total_calls = total_calls
        self.models: dict[str, ModelStats] = {}

    def update(self, res: list[Any]) -> None:
        self.total_calls += len(res)
        for r in res:
            usage = r.usage
            if usage is None:
                continue
            ms = self.models.get(r.model)
            if ms is None:
                ms = self.models[r.model] = ModelStats(r.model, 0, 0, 0, 0, 0)
            cached, cache_write = usage_cache_slices(usage)
            ms.input_tokens += usage.prompt_tokens
            ms.input_cost += input_cost(r.model,
                                        usage.prompt_tokens, cached, cache_write)
            ms.output_tokens += usage.completion_tokens
            ms.output_cost += completion_cost(r.model, usage.completion_tokens,
                                              usage.prompt_tokens)
            ms.total_cost = ms.input_cost + ms.output_cost


class MarshaStats:
    total_time: int | str
    total_calls: int
    attempts: int
    total_cost: float
    first_stage: StageStats
    second_stage: StageStats
    third_stage: StageStats

    def __init__(self) -> None:
        self.total_time = 0
        self.total_calls = 0
        self.attempts = 0
        self.total_cost = 0
        self.first_stage = StageStats('first_stage', 0, 0)
        self.second_stage = StageStats('second_stage', 0, 0)
        self.third_stage = StageStats('third_stage', 0, 0)

    @property
    def stages(self) -> list[StageStats]:
        return [self.first_stage, self.second_stage, self.third_stage]

    def stage_update(self, stage: str, res: list[Any]) -> None:
        stage_stats = getattr(self, stage, None)
        if isinstance(stage_stats, StageStats):
            stage_stats.update(res)

    def aggregate(self, total_time: int | str, attempts: int) -> None:
        self.total_time = total_time
        self.attempts = attempts
        self.total_calls = sum(stage.total_calls for stage in self.stages)
        self.total_cost = sum(
            ms.total_cost for stage in self.stages for ms in stage.models.values())

    def to_file(self, filename: str = 'stats.md') -> None:
        write_file(filename, content=self.__str__())

    def __repr__(self) -> str:
        return self.__str__()

    def __str__(self) -> str:
        stage_titles = {
            'first_stage': 'First',
            'second_stage': 'Second',
            'third_stage': 'Third',
        }
        lines = ['# Stats', '']
        for stage in self.stages:
            total_cost = sum(ms.total_cost for ms in stage.models.values())
            lines.append(f'## {stage_titles[stage.name]} stage')
            lines.append(f'Total time: {stage.total_time}')
            lines.append(f'Total calls: {stage.total_calls}')
            lines.append(f'Total cost: {total_cost}')
            for ms in stage.models.values():
                lines.append(
                    f'  {ms.name}: {ms.input_tokens} input tokens, '
                    f'{ms.output_tokens} output tokens, cost {ms.total_cost}')
            lines.append('')
        lines.append('## Total')
        lines.append(f'Total time: {self.total_time}')
        lines.append(f'Total calls: {self.total_calls}')
        lines.append(f'Attempts: {self.attempts}')
        lines.append(f'Total cost: {self.total_cost}')
        return '\n'.join(lines)


stats = MarshaStats()

# Global cost accumulator for --max-price and the cost summaries used by the headless commands.
# Updated by the mappers on every LLM call (including compile's staged stats). The cached
# counters track the prompt-cache slices so the summary can show how much of the input was
# billed at the provider's discounted cache price (and whether the stable prefixes are
# actually hitting the cache).
_global_cost: float = 0.0
_global_in_tokens: int = 0
_global_out_tokens: int = 0
_global_cached_tokens: int = 0
_global_cache_write_tokens: int = 0
_max_price: float | None = None


class PriceLimitExceeded(BaseException):
    """Stop the whole command when its estimated model spend reaches the configured cap.

    This intentionally derives from BaseException so broad `except Exception` recovery paths
    cannot swallow a spend-limit stop and continue making model calls or commit partial work.
    """


def begin_invocation(max_price: float | None) -> None:
    """Reset per-command usage and install its optional estimated-spend limit."""
    global _global_cost, _global_in_tokens, _global_out_tokens
    global _global_cached_tokens, _global_cache_write_tokens, _max_price
    _global_cost = 0.0
    _global_in_tokens = 0
    _global_out_tokens = 0
    _global_cached_tokens = 0
    _global_cache_write_tokens = 0
    _max_price = max_price


def max_price_enabled() -> bool:
    return _max_price is not None


def ensure_price_limit(model: str) -> None:
    """Refuse a request when the cap is spent or its model cannot be priced."""
    if _max_price is None:
        return
    if _global_cost >= _max_price:
        raise PriceLimitExceeded(
            f'estimated model spend ${_global_cost:.6f} has reached --max-price '
            f'${_max_price:.6f}; stopping before another model request')
    if not price_known(model):
        raise PriceLimitExceeded(
            f'cannot enforce --max-price because no token pricing is configured '
            f'for model {model!r}')


def ensure_usage_available() -> None:
    """Fail closed if a capped request completed without provider token usage."""
    if _max_price is not None:
        raise PriceLimitExceeded(
            'cannot enforce --max-price because the provider returned no token usage')


def check_price_limit() -> None:
    """Stop after the completed model request that reaches or crosses the cap."""
    if _max_price is not None and _global_cost >= _max_price:
        raise PriceLimitExceeded(
            f'estimated model spend ${_global_cost:.6f} reached or exceeded '
            f'--max-price ${_max_price:.6f}; stopping before another model request')


def record_usage(model: str, prompt_tokens: int, completion_tokens: int,
                 cached_tokens: int = 0, cache_write_tokens: int = 0) -> None:
    global _global_cost, _global_in_tokens, _global_out_tokens
    global _global_cached_tokens, _global_cache_write_tokens
    _global_in_tokens += prompt_tokens
    _global_out_tokens += completion_tokens
    _global_cached_tokens += cached_tokens
    _global_cache_write_tokens += cache_write_tokens
    _global_cost += (input_cost(model, prompt_tokens, cached_tokens, cache_write_tokens)
                     + completion_cost(model, completion_tokens, prompt_tokens))


def global_cost() -> float:
    return _global_cost


def global_tokens() -> tuple[int, int]:
    return _global_in_tokens, _global_out_tokens


def global_cache_tokens() -> tuple[int, int]:
    """(cached-read input tokens, cache-write input tokens) so far this invocation."""
    return _global_cached_tokens, _global_cache_write_tokens


def format_cost() -> str:
    in_tok, out_tok = global_tokens()
    cached, cache_write = global_cache_tokens()
    cost = global_cost()
    if cached or cache_write:
        return (f'Total cost: ${round(cost, 2)} '
                f'({in_tok:,} input, {out_tok:,} output tokens; '
                f'{cached:,} cached input, {cache_write:,} cache-write input)')
    return (f'Total cost: ${round(cost, 2)} '
            f'({in_tok:,} input, {out_tok:,} output tokens)')
