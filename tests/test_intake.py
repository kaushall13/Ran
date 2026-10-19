"""Check byte limits, upload deadlines, and bounded request intake.

ASGI means Asynchronous Server Gateway Interface.
HTTP means Hypertext Transfer Protocol.

Flow: Controlled ASGI body supplied → Intake middleware reads or rejects it → Body replay and permit ownership checked
"""
import asyncio
import json
import pytest

from inference.concurrency import AdmissionController, ConcurrencyConfig
from inference.intake import RequestIntakeMiddleware
from inference.config import load_service_config


def _settings(tmp_path, *, body_limit=4, upload_limit=0.05, intake_limit=1):
    """Load service settings with small limits for controlled intake checks.

    Flow: Service settings loaded → Test record path and intake limits set → Settings returned
    """

    cfg = load_service_config("configs/service.yaml")
    cfg.telemetry_path = tmp_path / "requests.jsonl"
    cfg.max_body_bytes = body_limit
    cfg.max_upload_s = upload_limit
    controller = AdmissionController(ConcurrencyConfig(1, 0, max_intake=intake_limit))
    return cfg, controller


async def _call(middleware, fragments, *, headers=(), app_entered=None, app_release=None,
                path="/generate"):
    """Call intake with controlled body fragments and collect response messages.

    Flow: ASGI messages queued → Scope created → Middleware called → Response messages returned
    """

    messages = asyncio.Queue()
    for message in fragments:
        await messages.put(message)
    output = []

    async def receive():
        """Return the next controlled request or disconnect message.

        Flow: Middleware requests input → Read queued ASGI message → Return message
        """

        return await messages.get()

    async def send(message):
        """Collect one response message from the controlled application.

        Flow: Application sends response message → Append message → Return
        """

        output.append(message)

    async def app(scope, replay, send_response):
        """Read the replayed body and return its byte length.

        Flow: Application entered → Mark entry → Read replayed body → Send simple response
        """

        if app_entered is not None:
            app_entered.set()
        if app_release is not None:
            await app_release.wait()
        body = (await replay())["body"]
        await send_response({"type": "http.response.start", "status": 200, "headers": []})
        await send_response({"type": "http.response.body", "body": str(len(body)).encode(), "more_body": False})

    scope = {
        "type": "http", "method": "POST", "path": path,
        "headers": list(headers), "state": {},
    }
    middleware.app = app
    await middleware(scope, receive, send)
    return scope, output


def _request(body, *, more=False):
    """Create one controlled HTTP request-body message.

    Flow: Body bytes supplied → Create request event → Set body continuation state
    """

    return {"type": "http.request", "body": body, "more_body": more}


def test_intake_replays_a_body_at_the_byte_limit(tmp_path):
    """Accept a complete body at the configured byte limit.

    Flow: Four-byte limit configured → Exact-size body supplied → Body replayed → Intake permit returned
    """

    async def run():
        """Check exact-limit acceptance and permit release.

        Flow: Middleware created → Exact-size body sent → Application receives body → Permit count checked
        """

        cfg, controller = _settings(tmp_path)
        middleware = RequestIntakeMiddleware(None, cfg, controller)
        scope, output = await _call(middleware, [_request(b"1234")])
        assert output[-1]["body"] == b"4"
        assert scope["state"]["intake_context"].body_bytes == 4
        assert controller.snapshot()["intake_in_flight"] == 0

    asyncio.run(run())


def test_intake_rejects_oversized_fragmented_body_and_records_observed_bytes(tmp_path):
    """Reject an oversized fragmented body before passing it to the application.

    Flow: Four-byte limit configured → Fragments exceed four bytes → Stop reading → HTTP 413 returned → Record and permit checked
    """

    async def run():
        """Check the body limit when the declared length is absent.

        Flow: Middleware created → Oversized fragment sent without length header → Rejection and byte count checked
        """

        cfg, controller = _settings(tmp_path)
        middleware = RequestIntakeMiddleware(None, cfg, controller)
        _, output = await _call(middleware, [
            _request(b"123", more=True), _request(b"45", more=True), _request(b"unread"),
        ])
        assert output[0]["status"] == 413
        assert b"body_too_large" in output[-1]["body"]
        assert controller.snapshot()["intake_in_flight"] == 0
        row = json.loads(cfg.telemetry_path.read_text().splitlines()[0])
        assert row["body_bytes"] == 5
        assert row["outcome"] == "body_too_large"

    asyncio.run(run())


def test_intake_bounds_generation_trailing_slash(tmp_path):
    """Apply the same body cap to the generation trailing-slash path.

    Flow: Four-byte limit configured → Oversized trailing-slash request sent → HTTP 413 returned → Intake permit released
    """

    async def run():
        """Check the trailing-slash path before the application reads the body.

        Flow: Middleware created → Oversized body sent to trailing-slash path → Rejection and permit checked
        """

        cfg, controller = _settings(tmp_path)
        middleware = RequestIntakeMiddleware(None, cfg, controller)
        _, output = await _call(middleware, [_request(b"12345")], path="/generate/")
        assert output[0]["status"] == 413
        assert controller.snapshot()["intake_in_flight"] == 0

    asyncio.run(run())


def test_intake_rejects_compressed_content_encoding(tmp_path):
    """Reject content encoding that the service does not decode.

    Flow: Content-encoding header received → Unsupported encoding checked → HTTP 415 returned → Intake permit released
    """

    async def run():
        """Check unsupported content encoding before body parsing.

        Flow: Middleware created → Compressed request headers supplied → Rejection and permit checked
        """

        cfg, controller = _settings(tmp_path)
        middleware = RequestIntakeMiddleware(None, cfg, controller)
        _, output = await _call(middleware, [_request(b"body")], headers=[
            (b"content-encoding", b"gzip"),
            (b"content-encoding", b"identity"),
        ])
        assert output[0]["status"] == 415
        assert controller.snapshot()["intake_in_flight"] == 0
        row = json.loads(cfg.telemetry_path.read_text().splitlines()[0])
        assert row["outcome"] == "unsupported_content_encoding"

    asyncio.run(run())


@pytest.mark.parametrize("total_expiry", [False, True])
def test_intake_times_out_a_fragmented_upload(tmp_path, total_expiry):
    """Stop a fragmented body when its single upload deadline expires.

    Flow: Upload or service limit configured → First fragment supplied → Later fragment absent → Timeout returned → Permit released
    """

    async def run():
        """Check that the upload deadline spans body fragments.

        Flow: First body message queued → Next fragment absent → Middleware expires upload → Timeout record checked
        """

        cfg, controller = _settings(tmp_path, upload_limit=0.01)
        if total_expiry:
            cfg.timeouts.max_total_s = 0.005
        middleware = RequestIntakeMiddleware(None, cfg, controller)
        messages = asyncio.Queue()
        await messages.put(_request(b"12", more=True))

        output = []

        async def send(message):
            """Collect the timeout response.

            Flow: Response message received → Append message
            """

            output.append(message)

        scope = {"type": "http", "method": "POST", "path": "/generate", "headers": [], "state": {}}
        await middleware(scope, messages.get, send)
        assert output[0]["status"] == (504 if total_expiry else 408)
        row = json.loads(cfg.telemetry_path.read_text().splitlines()[0])
        assert row["outcome"] == ("execution_timeout" if total_expiry else "upload_timeout")
        assert row["timeout_stage"] == ("intake" if total_expiry else "upload")
        assert row["body_bytes"] == 2
        assert controller.snapshot()["intake_in_flight"] == 0

    asyncio.run(run())


def test_intake_disconnect_records_and_releases_permit(tmp_path):
    """Record an upload disconnect without writing to the closed connection.

    Flow: Intake permit acquired → Disconnect received during upload → One cancelled record written → Permit released
    """

    async def run():
        """Check the disconnect outcome and the absence of response writes.

        Flow: Disconnect message supplied → Middleware returns without send → Record and permit checked
        """

        cfg, controller = _settings(tmp_path)
        middleware = RequestIntakeMiddleware(None, cfg, controller)
        _, output = await _call(middleware, [{"type": "http.disconnect"}])
        assert output == []
        assert controller.snapshot()["intake_in_flight"] == 0
        row = json.loads(cfg.telemetry_path.read_text().splitlines()[0])
        assert row["outcome"] == "cancelled"
        assert row["status_code"] == 499

    asyncio.run(run())


def test_intake_task_cancellation_releases_permit_and_records_once(tmp_path):
    """Release intake and record cancellation when the upload task is cancelled.

    Flow: Intake permit acquired → Body receive waits → Task cancelled → One cancellation record written → Permit released
    """

    async def run():
        """Cancel a blocked upload and check protected intake cleanup.

        Flow: Middleware waits for body → Test cancels task → Cancellation propagates after record and permit cleanup
        """

        cfg, controller = _settings(tmp_path)
        middleware = RequestIntakeMiddleware(None, cfg, controller)
        received = asyncio.Event()

        async def receive():
            """Signal the blocked receive and wait for task cancellation.

            Flow: Receive begins → Signal test → Wait until test cancels request task
            """

            received.set()
            await asyncio.Future()

        async def send(message):
            """Collect response messages if middleware sends any.

            Flow: Response message received → Append message
            """

            raise AssertionError("cancelled upload must not send a response")

        scope = {"type": "http", "method": "POST", "path": "/generate", "headers": [], "state": {}}
        task = asyncio.create_task(middleware(scope, receive, send))
        await received.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert controller.snapshot()["intake_in_flight"] == 0
        rows = [json.loads(line) for line in cfg.telemetry_path.read_text().splitlines()]
        assert len(rows) == 1
        assert rows[0]["outcome"] == "cancelled"

    asyncio.run(run())


def test_intake_rejects_without_waiting_when_full(tmp_path):
    """Reject a request when the shared intake count reaches its limit.

    Flow: One intake permit configured → First request holds permit → Second request rejected → First request finishes → Permit count returns to zero
    """

    async def run():
        """Check that excess requests do not wait for an intake permit.

        Flow: First application call starts → Second call arrives → HTTP 429 returned → First call released
        """

        cfg, controller = _settings(tmp_path)
        middleware = RequestIntakeMiddleware(None, cfg, controller)
        entered, release = asyncio.Event(), asyncio.Event()

        first = asyncio.create_task(_call(
            middleware, [_request(b"1")], app_entered=entered, app_release=release))
        await entered.wait()
        _, rejected = await _call(middleware, [_request(b"2")])
        assert rejected[0]["status"] == 429
        assert dict(rejected[0]["headers"])[b"retry-after"] == b"1"
        assert controller.snapshot()["intake_in_flight"] == 1
        release.set()
        await first
        assert controller.snapshot()["intake_in_flight"] == 0
        row = json.loads(cfg.telemetry_path.read_text().splitlines()[0])
        assert row["outcome"] == "intake_full"

    asyncio.run(run())


@pytest.mark.parametrize("declared_length", [None, b"1", b"999"])
def test_intake_counts_received_bytes_independently_of_length_header(tmp_path, declared_length):
    """Use received byte counts for fragmented input with any optional length header.

    ASGI supplies body fragments after the server handles transport framing.

    Flow: Optional header supplied → Multibyte body fragments received → Count encoded bytes → Replay complete body → Release permit
    """

    async def run():
        """Check actual byte counts at the limit with absent or different header values.

        Flow: Six-byte limit configured → Three body fragments supplied → Received size and replay checked → Permit returned
        """

        body = "é🙂".encode("utf-8")
        cfg, controller = _settings(tmp_path, body_limit=len(body))
        middleware = RequestIntakeMiddleware(None, cfg, controller)
        headers = [] if declared_length is None else [(b"content-length", declared_length)]
        scope, output = await _call(middleware, [
            _request(b"", more=True), _request(body[:1], more=True),
            _request(b"", more=True), _request(body[1:4], more=True), _request(body[4:]),
        ], headers=headers)
        assert output[0]["status"] == 200
        assert output[-1]["body"] == str(len(body)).encode()
        assert scope["state"]["intake_context"].body_bytes == len(body)
        assert controller.snapshot()["intake_in_flight"] == 0

    asyncio.run(run())

