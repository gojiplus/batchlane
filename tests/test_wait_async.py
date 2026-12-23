"""Async waits pause between status calls without tying up the event loop."""

import asyncio
import threading

import httpx
import pytest
import respx

import batchlane as bl
from batchlane.adapters.openai_shaped import ROWS


@pytest.fixture
def handle():
    return bl.BatchHandle(
        provider="groq",
        job_id="b1",
        endpoint="chat.completions",
        lane="batch_file",
        created_at=bl.handle.utcnow(),
    )


@respx.mock
def test_wait_async_uses_status_and_forwards_credentials(handle):
    route = respx.get(f"{ROWS['groq'].base_url}/batches/b1").mock(
        side_effect=[
            httpx.Response(200, json={"id": "b1", "status": state})
            for state in ("in_progress", "completed")
        ]
    )
    result = asyncio.run(bl.wait_async(handle, poll_interval=0, api_key="fake"))
    assert result.state == "succeeded"
    assert route.call_count == 2
    assert route.calls.last.request.headers["authorization"] == "Bearer fake"


def test_wait_async_backs_off_and_returns_terminal_failure(handle, monkeypatch):
    delays = []
    statuses = iter(
        [bl.JobStatus(state="running", raw_state="in_progress")] * 3
        + [bl.JobStatus(state="failed", raw_state="failed")]
    )

    async def sleep(delay):
        delays.append(delay)

    monkeypatch.setattr(bl, "status", lambda *args, **kwargs: next(statuses))
    monkeypatch.setattr(asyncio, "sleep", sleep)
    result = asyncio.run(bl.wait_async(handle, poll_interval=300))
    assert result.state == "failed"
    assert delays == [300, 600, 900]


@pytest.mark.parametrize("cancel", [True, False])
def test_stop_waiting_during_a_blocking_status_request(handle, monkeypatch, cancel):
    calls = []
    release = threading.Event()

    def unexpected_cancel(*args, **kwargs):
        pytest.fail("Stopping a local wait must not cancel the remote job")

    monkeypatch.setattr(bl, "cancel", unexpected_cancel)

    async def exercise():
        loop = asyncio.get_running_loop()
        started = asyncio.Event()

        def status(job, **kwargs):
            calls.append(job)
            loop.call_soon_threadsafe(started.set)
            assert release.wait(5), "status blocked the event loop"
            return bl.JobStatus(state="running", raw_state="in_progress")

        monkeypatch.setattr(bl, "status", status)
        task = asyncio.create_task(
            bl.wait_async(handle, timeout=None if cancel else 0.5, poll_interval=0)
        )
        try:
            await asyncio.wait_for(started.wait(), timeout=2)
            if cancel:
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
            else:
                with pytest.raises(TimeoutError, match="b1"):
                    await task
        finally:
            release.set()

    asyncio.run(exercise())
    assert calls == [handle]


def test_provider_timeout_keeps_its_message(handle, monkeypatch):
    def status(*args, **kwargs):
        raise TimeoutError("provider timeout")

    monkeypatch.setattr(bl, "status", status)
    with pytest.raises(TimeoutError, match="provider timeout"):
        asyncio.run(bl.wait_async(handle, timeout=5))
