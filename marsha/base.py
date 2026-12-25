from __future__ import annotations

import argparse
import asyncio
import math
import os
import signal
import sys
import tempfile
import time
import traceback
from collections.abc import Iterable
from typing import Any, NoReturn, cast
from marsha import backends
from marsha import auth_chatgpt
from marsha.config import (resolve_model, resolve_provider, resolve_api_base, is_local_backend,
                           resolve_impl_model, resolve_review_model,
                           set_cli_api_base, set_cli_model, set_cli_provider,
                           set_cli_impl_model, set_cli_review_model,
                           set_cli_impl_reasoning_effort, set_cli_review_reasoning_effort,
                           resolve_force_api_key)
from marsha.config_cli import run_config
from marsha.context import discover_models
from marsha.model_match import apply_available_models
from marsha import log
from marsha.llm import generate_code, review_and_fix
from marsha.llm_client import create_client, set_client
from marsha.diff import run_diff
from marsha.meta import MarshaMeta
from marsha.refine import run_refine
from marsha.review import run_review
from marsha.stats import (PriceLimitExceeded, begin_invocation, format_cost,
                          ensure_price_limit, stats)
from marsha.utils import read_file, copy_file, copy_tree, prettify_time_delta, write_composed

# Parse the input arguments. Subcommands hang off `marsha <command>`; the
# deprecated bare form `marsha <source> [flags]` is rewritten to `compile`
# in run() (see _normalize_argv).
parser = argparse.ArgumentParser(
    prog='marsha',
    description='Marsha AI Compiler',
)
sub = parser.add_subparsers(
    dest='command', title='commands', metavar='COMMAND')


def _positive_price(value: str) -> float:
    try:
        price = float(value)
    except ValueError as e:
        raise argparse.ArgumentTypeError(
            'must be a positive finite dollar amount') from e
    if not math.isfinite(price) or price <= 0:
        raise argparse.ArgumentTypeError(
            'must be a positive finite dollar amount')
    return price


def _add_max_price_argument(command_parser: argparse.ArgumentParser) -> None:
    command_parser.add_argument(
        '--max-price', type=_positive_price, metavar='USD',
        help='Stop before another model request when estimated cumulative spend reaches this '
             'amount in USD. The request that crosses the cap completes; in-flight requests '
             'cannot be interrupted.')


compile_parser = sub.add_parser(
    'compile',
    help='Compile a .mrsh definition into generated code and a test suite.')
compile_parser.add_argument('source')
compile_parser.add_argument('-t', '--target', default='python',
                            help='Target language for generated code by backend id or alias (default: python). Available targets: python, rust, typescript (alias: ts).')
compile_parser.add_argument('--target-version',
                            help='Stable target compiler/interpreter version; defaults to the installed version for the selected target.')
compile_parser.add_argument('-d', '--debug', action='store_true',
                            help='Turn on debug logging')
compile_parser.add_argument('--trace', action='store_true',
                            help='Also write a live, timestamped progress trace to stderr (each phase and every LLM request, with its label and duration). Implies -d. Useful for watching a slow run in real time, e.g. against a local llama.cpp server.')
compile_parser.add_argument('--trace-full', action='store_true',
                            help='As --trace, but also dump the full input prompt and output of every LLM call to stderr. Implies --trace (and -d). Use for debugging exact prompts and responses.')
compile_parser.add_argument('-q', '--quick-and-dirty', action='store_true',
                            help='Code generation with no correction stages run')
compile_parser.add_argument('-a', '--attempts', type=int, default=1)
compile_parser.add_argument(
    '-n', '--n-parallel-executions', type=int, default=3)
compile_parser.add_argument('--exclude-main-helper', action='store_true',
                            help='Skips addition of helper code for running as a script')
compile_parser.add_argument('--exclude-sanity-check', action='store_true',
                            help='Skips an initial sanity check that the definition is self-consistent')
compile_parser.add_argument('--no-tools', action='store_true',
                            help='Disable the LLM tool interface (the fake terminal where the LLM can look up dependency APIs and the web with $ commands: search-dependencies, dependency-docs, web-search, view-web-page, calc, and — in the optimize/correction loops — installed-environment introspection). Enabled by default.')
compile_parser.add_argument('--no-warn', action='store_true',
                            help='Do not display warnings about ambiguous areas of the definition from the sanity check')
compile_parser.add_argument('--optimize', type=int, default=0,
                            help='Optimization level: number of per-phase LLM review iterations (test-suite coverage/fidelity, implementation quality, and test-correction validation). 0 (default) disables the optimization loops.')
compile_parser.add_argument('--test-personas',
                            help='Comma-separated reviewer personas for the test-suite (oracle) loop. Each entry is a built-in name (e.g. ada) or a path to a custom persona file (e.g. ./sharona.md). Default: all built-in oracle reviewers.')
compile_parser.add_argument('--impl-personas',
                            help='Comma-separated reviewer personas for the implementation loop. Each entry is a built-in name (e.g. sage) or a path to a custom persona file. Default: all built-in impl reviewers.')
compile_parser.add_argument('--fix-personas',
                            help='Comma-separated reviewer personas for the test-correction (oracle-fix) loop. Each entry is a built-in name (e.g. sol) or a path to a custom persona file. Default: all built-in correction reviewers.')
compile_parser.add_argument('--optimize-severity', default='major,minor,nit',
                            help='Comma-separated finding severities to act on during --optimize (major,minor,nit). Default: all three.')
compile_parser.add_argument('--context-window', type=int, default=None,
                            help='Override the context window (in tokens) used to size review/editor prompts. Auto-detected from the service when possible, else documented defaults. Set it if your backend mis-reports its window.')
compile_parser.add_argument('--context-cap', type=float, default=0.5,
                            help='Fraction of the context window a single prompt may occupy before its findings are compacted (default 0.5).')
compile_parser.add_argument('-s', '--stats', action='store_true',
                            help='Save stats and write them to a file')
compile_parser.add_argument('--api-base',
                            help='Base URL of an OpenAI-compatible API to use for LLM requests, e.g. a local llama.cpp server. Overrides the OPENAI_BASE_URL environment variable and the config file (openai provider only)')
compile_parser.add_argument('--model',
                            help='Model to use for code generation, overriding the model in the config file')
compile_parser.add_argument('--provider',
                            choices=['openai', 'anthropic'],
                            help='LLM provider to use: openai (default; any OpenAI-compatible API) or anthropic (Claude)')
_add_max_price_argument(compile_parser)

help_parser = sub.add_parser(
    'help',
    help='Show this overview, or detailed help for a subcommand.')
help_parser.add_argument('topic', nargs='?', default=None,
                         help='Subcommand to describe (e.g. compile). '
                              'Omit for the overview.')
review_parser = sub.add_parser(
    'review',
    help='Review a branch diff against the default branch with the review personas.')
review_parser.add_argument('--pr', type=int, default=None,
                           help='GitHub PR number to review (needs the gh CLI). '
                                'By default, if the checked-out branch already contains the '
                                'PR head, the local commits are reviewed (so unpushed fixes are '
                                'picked up); otherwise the PR is checked out (clean tree needed).')
review_parser.add_argument('--remote', action='store_true',
                           help='With --pr, always check the PR out to its remote head instead '
                                'of reviewing local commits that are ahead of the PR.')
review_parser.add_argument('--consensus', type=int, default=0, metavar='N',
                           help='Run the reviewer panel N times and keep only findings a majority '
                                'of the runs corroborate (N >= 2). Stabilizes the output against '
                                'the model\'s run-to-run variance at ~Nx the cost. Default: 0 '
                                '(a single pass).')
review_parser.add_argument('--reasoning-effort',
                           choices=['none', 'low', 'medium',
                                    'high', 'xhigh', 'max'],
                           default=None,
                           help='Reasoning effort for the review LLM calls. Higher is more '
                                'thorough but slower. GPT-6 accepts none/low/medium/high/'
                                'xhigh/max. Default: high.')
review_parser.add_argument('--linear', default=None,
                           help='Linear ticket name whose requirements seed the review '
                                '(needs the linear CLI).')
review_parser.add_argument('--post-review', action='store_true',
                           help='Post the findings to the PR as an inline review '
                                '(requires --pr).')
review_parser.add_argument('--review-rounds', type=int, default=1,
                           help='Conventions-feedback rounds after the initial review: '
                                'the conventions gate rebuts findings that violate a real '
                                'convention, and the panel revises with the rebuttal. '
                                '0 disables the gate. Default: 1.')
review_parser.add_argument('--personas', default=None,
                           help='Comma-separated review personas (a built-in name or a '
                                'path). Default: all built-in impl reviewers.')
review_parser.add_argument('--target', default='python',
                           help='Target language, for reviewer guidance (default: python). '
                                'Its toolchain need not be installed.')
review_parser.add_argument('--target-version', default=None,
                           help='Target language version (for guidance).')
review_parser.add_argument('-d', '--debug', action='store_true',
                           help='Turn on debug logging')
review_parser.add_argument('--trace', action='store_true',
                           help='Live progress trace to stderr. Implies -d.')
review_parser.add_argument('--trace-full', action='store_true',
                           help='As --trace, but also dump full prompts/responses.')
review_parser.add_argument('--api-base',
                           help='OpenAI-compatible API base URL for the LLM.')
review_parser.add_argument('--model',
                           help='Model to use for the review.')
review_parser.add_argument('--provider', choices=['openai', 'anthropic'],
                           help='LLM provider: openai (default) or anthropic (Claude).')
_add_max_price_argument(review_parser)
refine_parser = sub.add_parser(
    'refine',
    help='Interactively resolve the ambiguities in a spec (.mrsh, GitHub issue, or Linear ticket) and lock it down before implementation.')
refine_parser.add_argument('source', nargs='?', default=None,
                           help='A *.mrsh file to refine. Mutually exclusive with '
                                '--issue and --linear.')
refine_parser.add_argument('--issue', default=None,
                           help='A GitHub issue to refine: a number (218), owner/repo#218, or '
                                'an issue URL (needs the gh CLI; run inside its repository). '
                                'Mutually exclusive with the positional path and --linear.')
refine_parser.add_argument('--linear', default=None,
                           help='A Linear ticket to refine by name (needs the linear CLI; run '
                                'inside a git repository). Mutually exclusive with the '
                                'positional path and --issue.')
refine_parser.add_argument('--check', action='store_true',
                           help='Headless: analyze and report the open ambiguities, exiting '
                                'non-zero if any remain. Never modifies the source.')
refine_parser.add_argument('--max-turns', type=int, default=40,
                           help='Safety cap on the number of conversation turns (default: 40).')
refine_parser.add_argument('--dry-run', action='store_true',
                           help='Show the updated source without writing it back.')
refine_parser.add_argument('--target', default='python',
                           help='Target language (for runtime setup; refine is '
                                'language-agnostic). Default: python.')
refine_parser.add_argument('--target-version', default=None,
                           help='Target language version (for runtime setup).')
refine_parser.add_argument('-d', '--debug', action='store_true',
                           help='Turn on debug logging')
refine_parser.add_argument('--trace', action='store_true',
                           help='Live progress trace to stderr. Implies -d.')
refine_parser.add_argument('--trace-full', action='store_true',
                           help='As --trace, but also dump full prompts/responses.')
refine_parser.add_argument('--model',
                           help='Model to use for the analysis and conversation.')
refine_parser.add_argument('--provider', choices=['openai', 'anthropic'],
                           help='LLM provider: openai (default) or anthropic (Claude).')
refine_parser.add_argument('--api-base',
                           help='OpenAI-compatible API base URL for the LLM.')
config_parser = sub.add_parser(
    'config',
    help='Inspect and edit the user config file.')
config_sub = config_parser.add_subparsers(dest='config_action')
config_list_parser = config_sub.add_parser(
    'list',
    help='List the values currently set and every supported key with its default and '
         'a description.')
config_list_parser.add_argument(
    '--show-secrets', action='store_true',
    help='Print API keys in plaintext instead of masking them.')
config_set_parser = config_sub.add_parser(
    'set', aliases=['add'],
    help='Set (add or update) a key in the config file.')
config_set_parser.add_argument(
    'key', help='The config key to set; see `marsha config list` for the supported keys.')
config_set_parser.add_argument('value', help='The value to set it to.')
config_unset_parser = config_sub.add_parser(
    'unset', aliases=['remove'],
    help='Remove a key from the config file.')
config_unset_parser.add_argument(
    'key', help='The config key to remove; see `marsha config list` for the supported keys.')
_add_max_price_argument(refine_parser)
login_parser = sub.add_parser(
    'login',
    help='Sign in with your ChatGPT account to run Marsha on your subscription instead of '
         'a paid API key. Opens a browser for OAuth sign-in and stores the tokens in the '
         'config directory.')
login_parser.add_argument(
    '--no-browser', action='store_true',
    help='Do not open a browser; just print the sign-in URL (e.g. over SSH). The redirect '
         'URL can then be pasted back to finish sign-in.')
logout_parser = sub.add_parser(
    'logout',
    help='Sign out of ChatGPT: revoke the stored OAuth tokens and delete them.')
diff_parser = sub.add_parser(
    'diff',
    help='Implement a design-locked spec (.mrsh, GitHub issue, or Linear ticket) in the '
    'current Git repository, with a validation and a review gate before committing.')
diff_parser.add_argument('source', nargs='?', default=None,
                         help='A *.mrsh file to implement. Mutually exclusive with '
                         '--issue and --linear.')
diff_parser.add_argument('--issue', default=None,
                         help='A GitHub issue to implement: a number (219), owner/repo#219, '
                         'or an issue URL (needs the gh CLI; run inside its '
                         'repository). Mutually exclusive with the positional path and '
                         '--linear.')
diff_parser.add_argument('--linear', default=None,
                         help='A Linear ticket to implement by name (needs the linear CLI; '
                         'run inside a git repository). Mutually exclusive with the '
                         'positional path and --issue.')
diff_parser.add_argument('--review-cycles', type=int, default=30, metavar='N',
                         help='Complete validation/review/meta-review/repair iterations (N >= 0). '
                         'The run stops clean only when findings are closed and validation passes. '
                         '0 skips code review but still runs validation. Default: 30.')
diff_parser.add_argument('--max-tool-failure', type=int, default=10, metavar='N',
                         help='Consecutive failed tool invocations before the implementor is '
                              'interrupted (N >= 1); a command that runs but reports failing '
                              'tests is validation feedback, not a failure. Default: 10.')
diff_parser.add_argument('--safe', action='store_true',
                         help='Restricted mode: no network, no dependency installation, no '
                         'destructive git operations, and no automatic commit (a '
                         'successful run leaves its edits uncommitted and skips the PR '
                         'proposal).')
diff_parser.add_argument('--no-pr', action='store_true',
                         help='Keep the interactive PR proposal (accept/reject and the '
                         'refine loop) and do nothing else with the PR: no push, no PR '
                         'creation, no CI watching. Default (flag absent): after a clean '
                         'review gate the branch is pushed, the PR is created '
                         'automatically, and the branch CI is polled, with failed runs '
                         'fed back as bounded fix rounds until green.')
diff_parser.add_argument('--resume', nargs='?', const=True, default=None, metavar='PR',
                         help='Resume an interrupted implementation. With a PR number, check '
                         'out that PR as needed and continue its CI loop. Without a value, '
                         'preserve the current working tree and continue from the source '
                         'given with --linear, --issue, or a .mrsh path.')
diff_parser.add_argument('--target', default='python',
                         help='Target language (for runtime setup; the implementation follows '
                         'the repository\'s own conventions). Default: python.')
diff_parser.add_argument('--target-version', default=None,
                         help='Target language version (for runtime setup).')
diff_parser.add_argument('-d', '--debug', action='store_true',
                         help='Turn on debug logging')
diff_parser.add_argument('--trace', action='store_true',
                         help='Live progress trace to stderr. Implies -d.')
diff_parser.add_argument('--trace-full', action='store_true',
                         help='As --trace, but also dump full prompts/responses.')
diff_parser.add_argument('--model',
                         help='Model to use for the analysis, implementation, and review. '
                              'When --impl-model / --review-model are given they override this '
                              'for their respective role.')
diff_parser.add_argument('--impl-model',
                         help='Model for the implementor (the agent that writes and repairs the '
                              'code). Defaults to --model.')
diff_parser.add_argument('--review-model',
                         help='Model for the review panel and its critic (the reviewers of the '
                              'implementor\'s work). Defaults to --model.')
diff_parser.add_argument('--impl-reasoning-effort',
                         choices=['none', 'low', 'medium',
                                  'high', 'xhigh', 'max'],
                         default=None,
                         help='Reasoning effort for the implementor LLM calls. Higher is more '
                              'thorough but slower. GPT-6-luna accepts none/low/medium/high/'
                              'xhigh (it rejects max). Default: xhigh.')
diff_parser.add_argument('--review-reasoning-effort',
                         choices=['none', 'low', 'medium',
                                  'high', 'xhigh', 'max'],
                         default=None,
                         help='Reasoning effort for the review panel/critic LLM calls. Higher is '
                              'more thorough but slower. GPT-6 accepts none/low/medium/high/'
                              'xhigh/max. Default: high.')
diff_parser.add_argument('--provider', choices=['openai', 'anthropic'],
                         help='LLM provider: openai (default) or anthropic (Claude).')
diff_parser.add_argument('--api-base',
                         help='OpenAI-compatible API base URL for the LLM.')
_add_max_price_argument(diff_parser)


def _normalize_argv(argv: list[str]) -> tuple[list[str], bool]:
    # The deprecated bare form `marsha <source> [flags]` maps onto
    # `marsha compile <source> [flags]`. `compile`/`help` are real
    # subcommands; a top-level -h/--help shows the subcommand overview.
    if not argv or argv[0] in ('compile', 'help', 'review', 'refine', 'config',
                               'diff', 'login', 'logout', '-h', '--help'):
        return argv, False
    return ['compile'] + argv, True


def print_help(topic: str | None) -> None:
    overview = (
        'Marsha AI Compiler\n'
        '\n'
        'Usage: marsha COMMAND [ARGS]\n'
        '\n'
        'Commands:\n'
        '  compile   Compile a .mrsh definition into generated code and a\n'
        '            test suite. Example: marsha compile your.mrsh\n'
        '            Key flags: -t/--target, -a/--attempts, --optimize,\n'
        '            --model, --provider, --api-base, --max-price, --trace.\n'
        '\n'
        '  review    Review a branch diff against the default branch with the\n'
        '            review personas. Example: marsha review --pr 123\n'
        '            Key flags: --pr, --linear, --post-review, --personas, --max-price.\n'
        '\n'
        '  refine    Interactively resolve the ambiguities in a spec (.mrsh, GitHub\n'
        '            issue, or Linear ticket) and lock it down before implementation.\n'
        '            Example: marsha refine spec.mrsh or marsha refine --issue 218\n'
        '            Key flags: --issue, --linear, --check, --dry-run, --max-price.\n'
        '\n'
        '  config    Inspect and edit the user config file: list the values currently\n'
        '            set and every supported key (with defaults), and set or unset keys.\n'
        '            Example: marsha config list, marsha config set model gpt-5\n'
        '            Actions: list, set (add), unset (remove).\n'
        '\n'
        '  login     Sign in with your ChatGPT account to run Marsha on your\n'
        '            subscription instead of a paid API key. The sign-in takes\n'
        '            precedence over a stored OpenAI API key unless the force_api_key\n'
        '            config key is set. Example: marsha login\n'
        '\n'
        '  logout    Sign out of ChatGPT: revoke the stored OAuth tokens and delete\n'
        '            them. Example: marsha logout\n'
        '\n'
        '  diff      Implement a design-locked spec (.mrsh, GitHub issue, or Linear\n'
        '            ticket) in the current Git repository, with a validation and a\n'
        '            review gate before committing. Example: marsha diff spec.mrsh\n'
        '            Key flags: --issue, --linear, --review-cycles, --safe, --no-pr,\n'
        '            --max-price.\n'
        '\n'
        '  help      Show this overview, or detailed help for a subcommand.\n'
        '            Example: marsha help compile\n'
        '\n'
        'Run `marsha help <command>` or `marsha <command> --help` for the full\n'
        'options. Note: `marsha <source.mrsh>` (no subcommand) is a deprecated\n'
        'alias for `marsha compile <source.mrsh>`.\n'
    )
    if topic is None:
        print(overview)
    elif topic in ('compile', 'help', 'review', 'refine', 'config', 'diff',
                   'login', 'logout'):
        submap = {'compile': compile_parser, 'help': help_parser,
                  'review': review_parser, 'refine': refine_parser,
                  'config': config_parser, 'diff': diff_parser,
                  'login': login_parser, 'logout': logout_parser}
        print(submap[topic].format_help())
    else:
        print(f'Unknown command: {topic}', file=sys.stderr)
        print(overview)


def _sigint_handler(signum: int, frame: Any) -> NoReturn:
    raise KeyboardInterrupt


def install_sigint_handler() -> None:
    # Restore the classic raise-on-Ctrl+C behavior for the whole run. asyncio's Runner would
    # otherwise install its own handler whose first Ctrl+C only *cancels* the main task and
    # returns without raising; while the main thread is blocked in a synchronous read (the
    # refine chat waits in thread.join() on its prompt's worker thread), the event loop can
    # never process that cancellation, so the interrupt is silently swallowed and the process
    # appears to ignore Ctrl+C. The Runner installs its handler only when SIGINT is still the
    # default handler, so installing this one first opts the process out.
    signal.signal(signal.SIGINT, _sigint_handler)


def run(argv: list[str] | None = None) -> int:
    if argv is None:
        argv = sys.argv[1:]
    argv, is_legacy = _normalize_argv(argv)
    if is_legacy:
        print('Warning: bare `marsha <source>` is deprecated; use '
              '`marsha compile <source>` instead. See `marsha help`.',
              file=sys.stderr)
    args = parser.parse_args(argv)
    if args.command == 'help':
        print_help(args.topic)
        return 0
    begin_invocation(getattr(args, 'max_price', None))
    try:
        if args.command == 'review':
            _setup_runtime(args, require_toolchain=False)
            return asyncio.run(run_review(args))
        if args.command == 'refine':
            # The interactive chat drives a live transcript; the per-call progress heartbeat would
            # clobber it, so it is off by default there (still available via --trace). Headless
            # `refine --check` (like compile and review) keeps it on.
            log.set_progress(args.check)
            _setup_runtime(args, require_toolchain=False)
            return asyncio.run(run_refine(args))
        if args.command == 'config':
            # No _setup_runtime: managing the config file is local file I/O and must work without
            # an LLM endpoint, API key, or target toolchain.
            if args.config_action is None:
                config_parser.print_help(sys.stderr)
                return 2
            return run_config(args)
        if args.command in ('login', 'logout'):
            # Like config: sign-in management is local I/O plus OpenAI's auth server, so
            # it runs without an LLM client or toolchain.
            return run_chatgpt_auth(args)
        if args.command == 'diff':
            # Like compile and review this is a long headless run (the brief PR-proposal prompt at
            # the end is on stdout; the progress heartbeat is on stderr, so they do not collide).
            _setup_runtime(args, require_toolchain=False)
            return asyncio.run(run_diff(args))
        if args.command != 'compile':
            parser.print_help(sys.stderr)
            return 2
        _setup_runtime(args)
        asyncio.run(main(args))
        return 0
    except PriceLimitExceeded as error:
        print(f'error: {error}', file=sys.stderr)
        print(format_cost(), file=sys.stderr)
        return 1


def run_chatgpt_auth(args: Any) -> int:
    if args.command == 'logout':
        if auth_chatgpt.logout():
            print('Signed out of ChatGPT. The stored tokens were revoked and deleted.')
        else:
            print('Not signed in to ChatGPT (nothing to remove).')
        return 0
    try:
        auth_chatgpt.login(open_browser=not args.no_browser)
    except (auth_chatgpt.ChatGPTAuthError, OSError) as e:
        print(f'error: ChatGPT sign-in failed: {e}', file=sys.stderr)
        return 1
    # Warn when the sign-in will not actually be used, so a configured override does not
    # silently surprise the user on the next run.
    if resolve_force_api_key():
        print('Note: force_api_key is set in the config file, so runs will keep using '
              'your API key until it is unset.')
    if is_local_backend():
        print('Note: a custom api_base is configured, so runs will keep using that '
              'endpoint; the ChatGPT sign-in only applies to the default OpenAI endpoint.')
    return 0


def _setup_runtime(args: Any, require_toolchain: bool = True) -> None:
    # --trace routes a live, flushed progress trace to stderr so a run can
    # be watched in real time, even when stdout is piped to a file. --trace-full
    # adds full request/response transcripts on top of the summary.
    if args.trace_full:
        log.set_level(log.TRACE_FULL)
    elif args.trace:
        log.set_level(log.TRACE_SUMMARY)
    else:
        log.set_level(log.TRACE_OFF)
    # Set up the shared LLM client
    set_cli_model(args.model)
    set_cli_provider(args.provider)
    set_cli_api_base(args.api_base)
    # Per-role overrides (only `diff` defines them; the others leave them unset and inherit the
    # standard model). An explicitly chosen per-role model is pinned (never remapped), matching
    # --model's semantics.
    set_cli_impl_model(getattr(args, 'impl_model', None))
    set_cli_review_model(getattr(args, 'review_model', None))
    set_cli_impl_reasoning_effort(getattr(args, 'impl_reasoning_effort', None))
    set_cli_review_reasoning_effort(
        getattr(args, 'review_reasoning_effort', None))
    client = create_client(args.api_base)
    set_client(client)
    # On a local/OpenAI-compatible server the requested model name is ignored
    # and whatever is loaded is served. Remap the standard/strong models to the
    # closest match served for each role (smallest-fitting vs. most capable, by
    # context size with price as a tiebreaker) so marsha logs and sends the
    # models that will really be used. Explicitly pinned models are left alone.
    if is_local_backend():
        for note in apply_available_models(discover_models(resolve_api_base())):
            print(f'Note: {note}')
    # Validate the resolved model before a subcommand starts doing repository or spec work. The
    # mapper repeats this check for fallback models and immediately before every later request.
    ensure_price_limit(resolve_model())
    # An explicitly chosen per-role model (diff) is pinned and used as-is, so validate it too;
    # the resolvers fall back to the standard model when the role is not chosen.
    ensure_price_limit(resolve_impl_model())
    ensure_price_limit(resolve_review_model())
    # Bind the target-language backend (--target) and verify its toolchain.
    target = backends.select(args.target)
    if require_toolchain and not target.toolchain_ok():
        raise Exception(f'{args.target} toolchain not found')
    # Resolve the target version (--target-version) against the backend's rules.
    if args.target_version is not None:
        target.target_version = target.resolve_target_version(
            args.target_version)
    if args.debug or args.trace or args.trace_full:
        print(f'Using target language: {target.id}')
        print(f'Using target version: {target.target_version}')
        print(f'Using LLM provider: {resolve_provider()}')
        print(f'Using LLM endpoint: {client.base_url}')
        print(f'Using LLM model: {resolve_model()}')


async def main(args: Any) -> None:
    t1 = time.time()
    input_file = args.source
    # Name without extension
    meta = await MarshaMeta(input_file).populate()
    print(f'Compiling functions for {meta.filename}...')
    quick_and_dirty = args.quick_and_dirty
    # --trace (and --trace-full) imply -d, so they get both the stdout debug detail and the stderr trace.
    debug = args.debug or args.trace or args.trace_full
    should_write_stats = args.stats
    attempts = args.attempts
    n_results = args.n_parallel_executions
    if debug:
        print(f'Number of attempts: {attempts}')
        print(f'Number of parallel executions: {n_results}')
    backend = backends.current()
    while attempts:
        attempts = attempts - 1
        # First stage: generate code for functions and classes
        try:
            cands = await generate_code(args, meta, n_results, debug)
        except Exception:
            continue
        if quick_and_dirty:
            print('Writing generated code to files...')
            project_root = backend.project_root(meta.filename)
            selected = cands[:1] if project_root is not None else cands[:2]
            for impl, oracle in selected:
                write_composed(
                    backend.compose(impl, oracle), subdir=project_root)
            attempts = attempts + 1
            break
        # Writing generated code to temporary files in preparation for next stages
        file_groups: list[list[str]] = []
        tmp_directories: list[tempfile.TemporaryDirectory[str]] = []
        for idx, (impl, oracle) in enumerate(cands):
            print('Writing generated code to temporary files...')
            tmpdir = tempfile.TemporaryDirectory(
                suffix=f'_-_{meta.filename}_{idx}')
            tmp_directories.append(tmpdir)
            file_groups = file_groups + [
                write_composed(backend.compose(impl, oracle), subdir=tmpdir.name)]
        if debug:
            for filename in [filename for file_group in file_groups for filename in file_group]:
                print(f'# {filename}\n{cast(str, read_file(filename))}\n')
        # Create tasks to run in parallel using asyncio
        tasks: list[asyncio.Task[None]] = []
        for file_group in file_groups:
            tasks.append(asyncio.create_task(
                review_and_fix(args, meta, file_group, debug), name=file_group[0]))
        try:
            done_task_name = await run_parallel_tasks(tasks)
            print('Writing generated code to files...')
            group = next(g for g in file_groups if g[0] == done_task_name)
            project_root = backend.project_root(meta.filename)
            if project_root is not None:
                candidate_root = tmp_directories[file_groups.index(group)].name
                project_files = {
                    os.path.relpath(path, candidate_root): cast(str, read_file(path))
                    for path in group
                }
                write_composed(project_files, subdir=project_root)
            else:
                source_dest = backend.source_name(meta.filename)
                copy_file(done_task_name, source_dest)
                if not args.exclude_main_helper:
                    backend.make_executable(source_dest)
                test_file = next(f for f in group if f.endswith(
                    backend.test_name(meta.filename)))
                copy_file(test_file, backend.test_name(meta.filename))
                manifests = [f for f in group if f.endswith(
                    backend.manifest_name())]
                if manifests:
                    copy_file(manifests[0], backend.manifest_name())
        except Exception as e:
            print('Failed to generate working code.')
            print(e)
            if debug:
                traceback.print_tb(e.__traceback__)
                # Copy the temporary directories to a new directory for debugging
                for tmpdir in tmp_directories:
                    tmpdir_suffix = tmpdir.name.split('_-_')[-1]
                    copy_tree(tmpdir.name, f'{tmpdir_suffix}_failed')
            print('Retrying...')
            continue
        finally:
            cleanup_tmp_directories(tmp_directories)
        # Done! Add one back to `attempts` to avoid accidentally erroring out on success
        attempts = attempts + 1
        break
    if attempts == 0:
        t2 = time.time()
        stats.aggregate(prettify_time_delta(t2 - t1), args.attempts)
        if should_write_stats:
            stats.to_file()
        raise Exception(
            f'Failed to generate working code for {meta.filename}. Total time elapsed: {prettify_time_delta(t2 - t1)}. Total cost: {round(stats.total_cost, 2)}.')
    t2 = time.time()
    stats.aggregate(prettify_time_delta(t2 - t1), args.attempts - attempts + 1)
    if should_write_stats:
        stats.to_file()
    print(
        f'{meta.filename} done! Total time elapsed: {prettify_time_delta(t2 - t1)}. Total cost: {round(stats.total_cost, 2)}.')


async def run_parallel_tasks(tasks: Iterable[asyncio.Task[None]]) -> str:
    print('Running tasks in parallel...')
    done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
    done_task = done.pop()
    if done_task.exception() is None:
        print('Task completed successfully. Cancelling pending tasks...')
        for task in pending if pending is not None else []:
            task.cancel()
        return done_task.get_name()
    elif len(pending) > 0:
        print('Task completed with error. Waiting for pending tasks to finish...')
        return await run_parallel_tasks(pending)
    else:
        print('All tasks failed. Raising exception...')
        exc = done_task.exception()
        if exc is not None:
            raise cast(Exception, exc)
        raise Exception('All tasks failed.')


def cleanup_tmp_directories(tmp_directories: list[tempfile.TemporaryDirectory[str]]) -> None:
    for tmp_directory in tmp_directories:
        try:
            tmp_directory.cleanup()
        except Exception:
            pass
