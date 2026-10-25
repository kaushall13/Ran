"""Check seeded workloads, bounded load, arrival delay, and callback failures.

Use fake senders. These checks do not measure engine performance.

Flow: Build controlled cases → Run bounded senders → Check records, limits, and cancellation
"""
import asyncio
import time

import pytest

from benchmark.loadgen import arrival_schedule, run_closed_loop, run_open_loop
from benchmark.workloads import build_cases, load_workload
from telemetry.metrics import RequestRecord


def _record(case: dict, scheduled: float, sent: float | None = None) -> RequestRecord:
    """Create one completed record for a fake sender.

    Flow: Case and scheduled time supplied → Read clock → Create completed record → Return
    """
    now = time.monotonic()
    return RequestRecord(request_id=case["case_id"], outcome="completed",
                         sent_monotonic_s=now if sent is None else sent, finished_monotonic_s=now,
                         scheduled_monotonic_s=scheduled)


def test_seeded_arrivals_and_workloads(tmp_path):
    """Check reproducible schedules, explicit repetition, and prefix identity.

    Flow: Set seed → Compare schedules and cases → Check prefixes and repetition →
    Read workload file → Check mapping
    """
    assert arrival_schedule(4, 1, 9) == [0, .25, .5, .75]
    first = arrival_schedule(30, 2, 9, "poisson")
    assert first == arrival_schedule(30, 2, 9, "poisson")
    assert first != arrival_schedule(30, 2, 10, "poisson")
    assert first == sorted(first) and all(0 <= at < 2 for at in first)
    mixed = {"name": "mixed", "count": 20}
    assert build_cases(mixed, 4) == build_cases(mixed, 4)
    repeated = build_cases({"name": "repeated_prefix", "prefix": "shared", "count": 3}, 1)
    assert all(case["prompt"].startswith("shared\n") for case in repeated)
    assert {case["prefix_group"] for case in repeated} == {"shared"}
    unique = build_cases({"name": "unique_prefix", "count": 3}, 1)
    assert len({case["prefix_group"] for case in unique}) == 3
    expanded = build_cases({"prompts": ["x"], "prompt_repeat": 3, "count": 1}, 1)
    assert expanded[0]["prompt"] == "x\nx\nx"
    path = tmp_path / "workload.yaml"
    path.write_text("name: short\ncount: 3\n", encoding="utf-8")
    assert load_workload(path)["count"] == 3


@pytest.mark.parametrize("rate,duration,seed,mode", [
    (True, 1, 1, "constant"), (1, float("inf"), 1, "constant"),
    (1, 1, True, "constant"), (1, 1, 1, "bad"), (100_001, 1, 1, "constant")])
def test_invalid_arrival_inputs(rate, duration, seed, mode):
    """Reject invalid numeric fields and excessive schedules.

    Flow: Invalid arrival fields supplied → Build schedule → Check ValueError
    """
    with pytest.raises(ValueError):
        arrival_schedule(rate, duration, seed, mode)


def test_invalid_workload_inputs():
    """Reject boolean limits, unknown fields, and oversized prompt expansion.

    Flow: Invalid workload mappings supplied → Build cases → Check ValueError
    """
    for workload in [{"count": True}, {"name": "unknown"}, {"extra": 1},
                     {"priority": True}, {"max_tokens": 0}, {"prompts": [""]},
                     {"prompts": ["x" * 10_000], "prompt_repeat": 1000}]:
        with pytest.raises(ValueError):
            build_cases(workload, 1)


def test_closed_loop_bounds_and_callback_errors():
    """Bound active workers and preserve ordinary sender failures as records.

    Flow: Start two workers → Delay fake sends → Fail one callback → Drain work →
    Check active bound and outcomes
    """
    async def run():
        """Run the controlled closed-loop check.

        Flow: Build cases → Count active sends → Run fixed workers → Check results
        """
        active = peak = calls = 0

        async def send(case, scheduled):
            """Delay one fake request and fail the third callback.

            Flow: Count active send → Delay completion → Return record or raise error →
            Remove active count
            """
            nonlocal active, peak, calls
            active += 1
            peak = max(peak, active)
            calls += 1
            number = calls
            sent = time.monotonic()
            try:
                await asyncio.sleep(.003)
                if number == 3:
                    raise RuntimeError("controlled failure")
                return _record(case, scheduled, sent)
            finally:
                active -= 1

        result = await run_closed_loop(build_cases({"count": 2}, 1), send, 2, .2, max_requests=6)
        assert peak == 2 and active == 0 and result["scheduled_count"] == 6
        assert len(result["records"]) == 6
        assert sum(rec.outcome == "client_error" for rec in result["records"]) == 1
        assert all(rec.late_send_ms >= 0 for rec in result["records"])
    asyncio.run(run())


def test_open_loop_drops_without_waiting_for_capacity():
    """Preserve arrival count while capacity remains occupied.

    Flow: Schedule rapid arrivals → Hold one sender → Drop excess arrivals → Drain sender
    → Check scheduled count and missing drop send times
    """
    async def run():
        """Run one slow sender under bounded open-loop arrivals.

        Flow: Build cases → Delay sender → Run arrivals → Check drops and drain time
        """
        active = peak = 0

        async def send(case, scheduled):
            """Hold one fake send beyond the arrival interval.

            Flow: Count active send → Wait past arrival interval → Remove count → Return
            """
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            sent = time.monotonic()
            await asyncio.sleep(.08)
            active -= 1
            return _record(case, scheduled, sent)

        result = await run_open_loop(build_cases({"count": 1}, 1), send, 200, .04, 1, 1)
        drops = [rec for rec in result["records"] if rec.outcome == "client_drop"]
        assert peak == 1 and active == 0
        assert result["scheduled_count"] == 8 and len(result["records"]) == 8
        assert drops and all(rec.sent_monotonic_s is None for rec in drops)
        assert result["finished_monotonic_s"] - result["started_monotonic_s"] >= .08
    asyncio.run(run())


def test_late_arrivals_do_not_start_after_duration():
    """Record overdue arrivals without sending after the run deadline.

    Flow: Block event loop during first send → Reach duration → Record overdue drops →
    Check one callback and original scheduled times
    """
    async def run():
        """Run a deliberately late fake sender.

        Flow: Build cases → Block first callback → Resume arrivals → Check dropped work
        """
        calls = 0

        async def send(case, scheduled):
            """Block the test event loop past the arrival interval.

            Flow: Count callback → Block loop → Return record
            """
            nonlocal calls
            calls += 1
            sent = time.monotonic()
            time.sleep(.04)
            return _record(case, scheduled, sent)

        result = await run_open_loop(build_cases({"count": 1}, 1), send, 500, .02, 2, 1)
        assert calls == 1 and result["scheduled_count"] == 10
        assert sum(rec.outcome == "client_drop" for rec in result["records"]) == 9
    asyncio.run(run())


def test_late_sends_keep_original_schedule():
    """Measure send delay against the original arrival time.

    Flow: Block first send briefly → Resume overdue arrivals → Keep scheduled timestamps →
    Check positive send delay
    """
    async def run():
        """Run a controlled late send within the arrival interval.

        Flow: Build cases → Block one callback → Complete remaining sends → Check lateness
        """
        calls = 0

        async def send(case, scheduled):
            """Delay later arrivals while preserving each actual send time.

            Flow: Record send time → Block only first callback → Return timestamped record
            """
            nonlocal calls
            calls += 1
            sent = time.monotonic()
            if calls == 1:
                time.sleep(.012)
            return _record(case, scheduled, sent)

        result = await run_open_loop(build_cases({"count": 1}, 1), send, 500, .03, 2, 1)
        successful = [rec for rec in result["records"] if rec.outcome == "completed"]
        assert any(rec.late_send_ms >= 5 for rec in successful)
        assert all(rec.sent_monotonic_s >= rec.scheduled_monotonic_s for rec in successful)
    asyncio.run(run())


def test_cancellation_and_stop_control():
    """Cancel active workers and stop future arrivals through the shared event.

    Flow: Start blocked worker → Cancel run → Check sender cleanup → Set stop event →
    Check empty stopped run
    """
    async def run():
        """Run cancellation and pre-set stop checks.

        Flow: Wait for fake sender → Cancel generator → Check cancellation → Run stopped load
        """
        entered, cleaned = asyncio.Event(), asyncio.Event()

        async def send(case, scheduled):
            """Wait until cancellation and mark cleanup completion.

            Flow: Mark entry → Wait indefinitely → Cancellation arrives → Mark cleanup
            """
            entered.set()
            try:
                await asyncio.Event().wait()
            finally:
                cleaned.set()

        cases = build_cases({"count": 1}, 1)
        task = asyncio.create_task(run_closed_loop(cases, send, 1, 1))
        await entered.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert cleaned.is_set()
        stop = asyncio.Event()
        stop.set()
        result = await run_open_loop(cases, send, 100, .1, 1, 1, stop=stop)
        assert result["records"] == [] and result["scheduled_count"] == 0
        for field in [{"concurrency": True}, {"duration_s": True}, {"max_requests": True}]:
            kwargs = {"concurrency": 1, "duration_s": 1, **field}
            with pytest.raises(ValueError):
                await run_closed_loop(cases, send, **kwargs)
    asyncio.run(run())

def test_stress_variants_are_seeded_unique_and_bounded():
    """Build reproducible prompt variants with unique request identities.

    Flow: Supply bounded base cases and seed → Build variants twice → Check identity, order, and limits
    """
    from benchmark.workloads import build_stress_variants

    base = [
        {"case_id": "short", "prompt": "Explain one system limit.", "max_tokens": 64},
        {"case_id": "long", "prompt": "Explain a measured workload. " * 10, "max_tokens": 128},
    ]
    first = build_stress_variants(base, seed=5701, variants_per_case=8)
    second = build_stress_variants(base, seed=5701, variants_per_case=8)
    assert first == second
    assert len(first) == 16
    assert len({case["case_id"] for case in first}) == 16
    assert all("[variant 00001645-" in case["prompt"] for case in first)
    assert len({case["prompt"] for case in first}) == 16


def test_stress_variants_reject_bad_limits_and_duplicate_ids():
    """Reject unsafe variant counts, seeds, and duplicate base identities.

    Flow: Supply invalid variant inputs → Build variants → Check each input fails
    """
    from benchmark.workloads import build_stress_variants

    cases = [{"case_id": "same", "prompt": "one"}, {"case_id": "same", "prompt": "two"}]
    for arguments in [
        ([], 1, 1),
        ([{"case_id": "x", "prompt": "a"}], True, 1),
        ([{"case_id": "x", "prompt": "a"}], 1, 0),
        (cases, 1, 1),
    ]:
        with pytest.raises(ValueError):
            build_stress_variants(arguments[0], arguments[1], arguments[2])
