"""
Unit tests for `elements.utils.timer.Timer` being safe to construct once and
reuse across many `with` blocks.

Regression coverage for a fix in this session: `process_images`/`process_rc`
(client) and the Device camera/GPS sensor loops used to construct a *new*
`Timer` on every loop iteration. `Timer.__init__` creates two
`multiprocessing.Event()` objects, which is expensive enough (especially on
Windows) to do dozens of times a second that it starved the rest of the
process. The fix was to construct each `Timer` once, outside the loop, and
reuse the same instance every iteration via `with timer:` -- these tests
confirm that pattern actually behaves correctly (times each entry
independently, respects fps pacing, doesn't leak state between uses).
"""

import time

import pytest

from elements.utils.timer import Timer

pytestmark = pytest.mark.unit


class TestTimerReuse:
    def test_same_instance_can_be_entered_multiple_times(self):
        timer = Timer("test", fps=0, print_time=False)

        with timer:
            time.sleep(0.01)
        first_elapsed = timer.elapsed_real_time()

        with timer:
            time.sleep(0.02)
        second_elapsed = timer.elapsed_real_time()

        # Each entry should measure only its own block, not accumulate.
        assert first_elapsed == pytest.approx(0.01, abs=0.05)
        assert second_elapsed == pytest.approx(0.02, abs=0.05)

    def test_fps_zero_does_not_wait_between_reused_entries(self):
        timer = Timer("test", fps=0, print_time=False)

        start = time.perf_counter()
        for _ in range(5):
            with timer:
                pass
        elapsed = time.perf_counter() - start

        # No FPS pacing configured, so five near-instant iterations should
        # not take anywhere close to, say, five seconds.
        assert elapsed < 1.0

    def test_fps_pacing_is_enforced_on_a_reused_instance(self):
        # A generous, low FPS so the test doesn't depend on tight timing
        # precision, but still meaningfully checks that reuse doesn't break
        # pacing (the bug this test guards against: a stale/shared event
        # object from a previous construction leaking state across reuses).
        timer = Timer("test", fps=20, print_time=False)  # ~50ms per iteration

        start = time.perf_counter()
        for _ in range(3):
            with timer:
                pass
        elapsed = time.perf_counter() - start

        # 3 iterations at ~50ms minimum each should take at least ~100ms.
        assert elapsed >= 0.1

    def test_reused_instance_still_reports_exceptions(self):
        timer = Timer("test", fps=0, print_time=False)

        with pytest.raises(ValueError):
            with timer:
                raise ValueError("boom")

        # The instance must still be usable after propagating an exception.
        with timer:
            pass
