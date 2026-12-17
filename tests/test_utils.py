"""Deterministic tests for the low-level subprocess helper in marsha.utils."""

import asyncio
import os
import sys
import time
from typing import Any

from marsha.utils import (CommandGate, run_subprocess, spawn_session_kwargs,
                          write_file_no_follow)


def test_run_subprocess_timeout_kills_and_reaps() -> None:
    # On timeout the child is killed AND reaped (`await wait()`), so it is not left as a zombie
    # with open pipes; the timeout still surfaces as the documented error.
    async def scenario() -> tuple[str, int | None]:
        proc = await asyncio.create_subprocess_exec(
            'sleep', '30', stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE)
        try:
            await run_subprocess(proc, timeout=0.5)
            return ('ok', None)
        except Exception:
            return ('timeout', proc.returncode)

    kind, returncode = asyncio.run(scenario())
    assert kind == 'timeout'
    assert returncode is not None  # reaped: returncode is set, not a lingering zombie


def test_run_subprocess_returns_streams() -> None:
    # The happy path returns decoded stdout and stderr.
    async def scenario() -> tuple[str, str]:
        proc = await asyncio.create_subprocess_exec(
            'printf', 'hello', stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE)
        return await run_subprocess(proc, timeout=10)

    out, err = asyncio.run(scenario())
    assert out == 'hello'
    assert err == ''


def test_run_subprocess_cancellation_kills_the_child() -> None:
    # Cancelling the read (not just timing it out) must also kill the child: a cancelled
    # refine/review task must not leave the CLI subprocess running.
    async def scenario() -> int | None:
        proc = await asyncio.create_subprocess_exec(
            'sleep', '30', stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE)
        task = asyncio.ensure_future(
            run_subprocess(proc, timeout=30, max_bytes=1000))
        await asyncio.sleep(0.2)
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        # Give the transport a moment to reap the killed child.
        for _ in range(50):
            if proc.returncode is not None:
                break
            await asyncio.sleep(0.1)
        return proc.returncode

    returncode = asyncio.run(scenario())
    assert returncode is not None  # the child was killed, not left running


def test_run_subprocess_bounded_output() -> None:
    # With max_bytes, output within the limit is returned in full...
    async def scenario() -> tuple[str, str]:
        proc = await asyncio.create_subprocess_exec(
            'printf', 'hello', stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE)
        return await run_subprocess(proc, timeout=10, max_bytes=100)

    out, err = asyncio.run(scenario())
    assert out == 'hello'
    assert err == ''


def test_run_subprocess_bounded_merged_stderr() -> None:
    # exec and validation merge stderr into stdout (stderr=STDOUT); the bounded reader must drain
    # stdout (the only pipe) rather than assert on the absent stderr, and report err as empty.
    async def scenario() -> tuple[str, str]:
        proc = await asyncio.create_subprocess_exec(
            'sh', '-c', 'printf out; printf err 1>&2',
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT)
        return await run_subprocess(proc, timeout=10, max_bytes=1000)

    out, err = asyncio.run(scenario())
    assert out == 'outerr'
    assert err == ''


def test_run_subprocess_bounded_merged_stderr_overflow_fails() -> None:
    # The merged stream is still bounded: a child whose combined (stdout + merged stderr) output
    # exceeds the limit fails with the overflow error and is reaped, as with separate pipes.
    async def scenario() -> tuple[str, int | None]:
        proc = await asyncio.create_subprocess_exec(
            'head', '-c', '200', '/dev/zero',
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT)
        try:
            await run_subprocess(proc, timeout=10, max_bytes=100)
            return ('ok', None)
        except Exception:
            return ('overflow', proc.returncode)

    kind, returncode = asyncio.run(scenario())
    assert kind == 'overflow'
    assert returncode is not None


def test_run_subprocess_tail_mode_keeps_verbose_process_bounded() -> None:
    async def scenario() -> tuple[str, str, int | None]:
        proc = await asyncio.create_subprocess_exec(
            sys.executable, '-c',
            'import sys; sys.stdout.write("a" * 100000); sys.stderr.write("b" * 100000)',
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
        out, err = await run_subprocess(proc, timeout=10, tail_bytes=32)
        return out, err, proc.returncode

    out, err, returncode = asyncio.run(scenario())
    assert out == 'a' * 32
    assert err == 'b' * 32
    assert returncode == 0


def test_run_subprocess_bounded_drains_stderr_concurrently() -> None:
    # stderr is drained while stdout is read: a child that fills the stderr pipe (well over
    # the 64KB buffer) while still writing stdout must not deadlock the bounded reader.
    async def scenario() -> tuple[str, str]:
        proc = await asyncio.create_subprocess_exec(
            'sh', '-c', 'head -c 200000 /dev/zero 1>&2; printf ok',
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
        return await run_subprocess(proc, timeout=15, max_bytes=300000)

    out, err = asyncio.run(scenario())
    assert out == 'ok'
    assert len(err) == 200000


def test_run_subprocess_bounded_stderr_overflow_fails() -> None:
    # stderr is bounded too (the cap covers the combined output): a child that writes over
    # the limit to stderr, with little stdout, fails with the overflow error and is reaped
    # instead of buffering unbounded memory.
    async def scenario() -> tuple[str, int | None]:
        proc = await asyncio.create_subprocess_exec(
            'sh', '-c', 'head -c 200000 /dev/zero 1>&2; printf ok',
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
        try:
            await run_subprocess(proc, timeout=15, max_bytes=10000)
            return ('ok', None)
        except Exception:
            return ('overflow', proc.returncode)

    kind, returncode = asyncio.run(scenario())
    assert kind == 'overflow'
    assert returncode is not None  # reaped: returncode is set, not a lingering zombie


def test_run_subprocess_overflow_fails_and_reaps() -> None:
    # ...and output over the limit is refused (before it is buffered) with the child killed
    # and reaped, so an oversized remote response cannot exhaust memory.
    async def scenario() -> tuple[str, int | None]:
        proc = await asyncio.create_subprocess_exec(
            'head', '-c', '200', '/dev/zero', stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE)
        try:
            await run_subprocess(proc, timeout=10, max_bytes=100)
            return ('ok', None)
        except Exception:
            return ('overflow', proc.returncode)

    kind, returncode = asyncio.run(scenario())
    assert kind == 'overflow'
    assert returncode is not None  # reaped: returncode is set, not a lingering zombie


def test_write_file_no_follow_refuses_symlink(tmp_path: Any) -> None:
    # O_NOFOLLOW: writing through a path that has been swapped for a symlink must fail rather
    # than overwrite the link's target (the load-time symlink check is not atomic with the
    # write). Regular paths are written as usual.
    target = tmp_path / 'target.txt'
    target.write_text('target content')
    link = tmp_path / 'link.txt'
    os.symlink(target, link)
    try:
        write_file_no_follow(str(link), 'rewrite')
        raise AssertionError('a symlinked path must not be written through')
    except OSError:
        pass
    assert target.read_text() == 'target content'  # the target is untouched
    regular = tmp_path / 'regular.txt'
    write_file_no_follow(str(regular), 'hello')
    assert regular.read_text() == 'hello'


def test_spawn_session_kwargs() -> None:
    # On POSIX the child leads its own process group (so a timeout can stop its whole tree);
    # on Windows there are no process groups, so nothing extra is passed.
    if os.name == 'nt':
        assert spawn_session_kwargs() == {}
    else:
        assert spawn_session_kwargs() == {'start_new_session': True}


def test_run_subprocess_timeout_kills_the_whole_process_group(tmp_path: Any) -> None:
    # A child spawned with start_new_session leads its own process group. On timeout the whole
    # group is killed, so the tree (here a shell's backgrounded coprocess, standing in for
    # turbo/jest/a test database) stops instead of being orphaned to run alongside the next
    # run of the same command.
    pidfile = tmp_path / 'grandchild.pid'

    async def scenario() -> None:
        proc = await asyncio.create_subprocess_exec(
            'sh', '-c',
            f'sleep 300 & printf %s "$!" > {pidfile}; wait',
            stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL,
            **spawn_session_kwargs())
        try:
            await run_subprocess(proc, timeout=2)
            raise AssertionError('expected the read to time out')
        except Exception:
            pass

    asyncio.run(scenario())
    grandchild = int(pidfile.read_text().strip())
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        try:
            os.kill(grandchild, 0)
        except ProcessLookupError:
            return  # dead: the group kill reached the shell's backgrounded coprocess
        time.sleep(0.05)
    raise AssertionError('the grandchild survived the group kill')


def test_command_gate_key_normalizes_npm_run() -> None:
    # `npm test` and `npm run test` are the same command and key alike; other shapes are
    # untouched.
    assert CommandGate.key(['npm', 'run', 'test']) == CommandGate.key(['npm', 'test'])
    assert CommandGate.key(['npm', 'run', 'build']) == ('npm', 'build')
    assert CommandGate.key(['make', 'test']) == ('make', 'test')
    assert CommandGate.key(['npm', 'run']) == ('npm', 'run')


def test_command_gate_serializes_same_command() -> None:
    # While one run of a command is in flight, another run of the same command (in either
    # spelling) waits for it to finish: the peak in-flight count for one command is 1.
    gate = CommandGate()
    in_flight = 0
    peak = 0

    async def hold(argv: list[str]) -> None:
        nonlocal in_flight, peak
        async with gate.hold(argv):
            in_flight += 1
            peak = max(peak, in_flight)
            await asyncio.sleep(0.05)
            in_flight -= 1

    async def scenario() -> None:
        await asyncio.gather(hold(['npm', 'test']), hold(['npm', 'run', 'test']))

    asyncio.run(scenario())
    assert peak == 1


def test_command_gate_allows_distinct_commands_in_parallel() -> None:
    # The gate serializes per command, not globally: two distinct commands are both in the
    # gate at once (their hold intervals overlap).
    gate = CommandGate()
    intervals: dict[str, tuple[float, float]] = {}

    async def hold(argv: list[str], name: str) -> None:
        async with gate.hold(argv):
            loop = asyncio.get_running_loop()
            start = loop.time()
            await asyncio.sleep(0.05)
            intervals[name] = (start, loop.time())

    async def scenario() -> None:
        await asyncio.gather(hold(['npm', 'build'], 'a'), hold(['make', 'test'], 'b'))

    asyncio.run(scenario())
    (a_start, a_end), (b_start, b_end) = intervals['a'], intervals['b']
    assert a_start < b_end and b_start < a_end


def test_command_gate_releases_on_exception() -> None:
    # A holder that raises does not wedge the gate: the next run of the same command
    # acquires it without waiting.
    gate = CommandGate()

    async def scenario() -> None:
        try:
            async with gate.hold(['npm', 'test']):
                raise ValueError('boom')
        except ValueError:
            pass
        async with asyncio.timeout(2):
            async with gate.hold(['npm', 'run', 'test']):
                pass

    asyncio.run(scenario())


def test_write_file_no_follow_windows_fallback_refuses_symlink(
        tmp_path: Any, monkeypatch: Any) -> None:
    # Windows has no O_NOFOLLOW: the fallback refuses a symlink up front (and still writes
    # regular paths).
    target = tmp_path / 'target.txt'
    target.write_text('target content')
    link = tmp_path / 'link.txt'
    os.symlink(target, link)
    monkeypatch.delattr(os, 'O_NOFOLLOW', raising=False)
    try:
        write_file_no_follow(str(link), 'rewrite')
        raise AssertionError('a symlinked path must not be written through')
    except OSError:
        pass
    assert target.read_text() == 'target content'
    regular = tmp_path / 'regular.txt'
    write_file_no_follow(str(regular), 'hello')
    assert regular.read_text() == 'hello'
