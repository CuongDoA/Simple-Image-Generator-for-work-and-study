"""ws.py: WebSocket /ws/events (origin check, snapshot, streaming, disconnect) and event_to_message.

Events are delivered through FakeEventBus.push(), which crosses from the test thread into the
server's event loop with call_soon_threadsafe, the same way the GPU worker will publish.
"""

from __future__ import annotations

import json
import sys
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from imagegen.api.ws import event_to_message
from imagegen.jobs.models import EventType, JobEvent, JobStatus
from tests.api.conftest import FakeEventBus, make_job

LOCAL_ORIGIN = {"origin": "http://localhost:7860"}


# =====================================================================
# event_to_message
# =====================================================================


class TestEventToMessage:
    def test_progress_event_flattens_data_next_to_type_job_id_and_time(self) -> None:
        event = JobEvent(type=EventType.PROGRESS, job_id="j1", at=1700000000.5,
                         data={"step": 3, "total": 25, "preview": "UklGRg=="})

        assert event_to_message(event) == {"type": "progress", "job_id": "j1", "at": 1700000000.5,
                                           "step": 3, "total": 25, "preview": "UklGRg=="}

    def test_done_event_carries_result_fields(self) -> None:
        event = JobEvent(type=EventType.DONE, job_id="j1", at=1.0,
                         data={"history_id": 42, "image_url": "/outputs/2026-11-17/a.png", "seed": 99})

        assert event_to_message(event) == {"type": "done", "job_id": "j1", "at": 1.0, "history_id": 42,
                                           "image_url": "/outputs/2026-11-17/a.png", "seed": 99}

    def test_oom_failure_message_reaches_the_client_as_json(self) -> None:
        # VRAM handling: the worker turns CUDA OOM into a FAILED event; the UI must receive its text intact
        event = JobEvent(type=EventType.FAILED, job_id="j1", at=1.0,
                         data={"error": "Hết VRAM: giảm kích thước hoặc bật offload"})

        msg = event_to_message(event)

        assert msg["type"] == "failed"
        assert msg["error"] == "Hết VRAM: giảm kích thước hoặc bật offload"
        assert json.loads(json.dumps(msg)) == msg

    def test_event_without_data(self) -> None:
        event = JobEvent(type=EventType.STARTED, job_id="j2", at=2.0)

        assert event_to_message(event) == {"type": "started", "job_id": "j2", "at": 2.0}


# =====================================================================
# Origin check
# =====================================================================


class TestOriginCheck:
    @pytest.mark.parametrize("origin", ["http://localhost:7860", "http://127.0.0.1:7860", "https://localhost"])
    def test_local_origins_are_accepted(self, client: TestClient, jobs: MagicMock, origin: str) -> None:
        jobs.list_jobs.return_value = []

        with client.websocket_connect("/ws/events", headers={"origin": origin}) as sock:
            assert sock.receive_json()["type"] == "snapshot"

    @pytest.mark.parametrize(
        "headers",
        [{"origin": "http://evil.example"}, {"origin": "http://localhost.evil.example"}, {"origin": "null"},
         {"origin": "file://"}, {}],
        ids=["foreign-site", "lookalike-host", "null-origin", "file-scheme", "no-origin-header"],
    )
    def test_foreign_or_missing_origin_is_closed_with_1008(self, client: TestClient, event_bus: FakeEventBus,
                                                            headers: dict[str, str]) -> None:
        with pytest.raises(WebSocketDisconnect) as exc:
            with client.websocket_connect("/ws/events", headers=headers):
                pass

        assert exc.value.code == 1008
        assert event_bus.subscribed == []  # rejected before subscribing


# =====================================================================
# Snapshot + streaming
# =====================================================================


def test_first_message_is_snapshot_of_current_jobs(client: TestClient, jobs: MagicMock) -> None:
    jobs.list_jobs.return_value = [make_job("a", JobStatus.RUNNING, step=5, total_steps=25),
                                   make_job("b", JobStatus.QUEUED)]

    with client.websocket_connect("/ws/events", headers=LOCAL_ORIGIN) as sock:
        msg = sock.receive_json()

    assert msg["type"] == "snapshot"
    assert [(j["job_id"], j["status"], j["step"]) for j in msg["jobs"]] == [("a", "running", 5), ("b", "queued", 0)]


def test_events_published_after_connect_are_streamed_in_order(client: TestClient, jobs: MagicMock,
                                                             event_bus: FakeEventBus) -> None:
    jobs.list_jobs.return_value = []

    with client.websocket_connect("/ws/events", headers=LOCAL_ORIGIN) as sock:
        assert sock.receive_json()["type"] == "snapshot"
        event_bus.push(JobEvent(type=EventType.PROGRESS, job_id="j1", at=1.0, data={"step": 1, "total": 2}))
        event_bus.push(JobEvent(type=EventType.DONE, job_id="j1", at=2.0, data={"image_url": "/outputs/x.png"}))

        first, second = sock.receive_json(), sock.receive_json()

    assert first == {"type": "progress", "job_id": "j1", "at": 1.0, "step": 1, "total": 2}
    assert second == {"type": "done", "job_id": "j1", "at": 2.0, "image_url": "/outputs/x.png"}


def test_client_text_messages_are_ignored_and_stream_continues(client: TestClient, jobs: MagicMock,
                                                               event_bus: FakeEventBus) -> None:
    jobs.list_jobs.return_value = []

    with client.websocket_connect("/ws/events", headers=LOCAL_ORIGIN) as sock:
        sock.receive_json()
        sock.send_text('{"cmd": "cancel", "job_id": "j1"}')  # commands go over HTTP, not WS
        event_bus.push(JobEvent(type=EventType.STARTED, job_id="j9", at=3.0))

        assert sock.receive_json() == {"type": "started", "job_id": "j9", "at": 3.0}


def test_client_binary_message_does_not_kill_the_stream(client: TestClient, jobs: MagicMock,
                                                        event_bus: FakeEventBus) -> None:
    # Edge: "messages from the client are ignored" includes binary frames
    jobs.list_jobs.return_value = []

    with client.websocket_connect("/ws/events", headers=LOCAL_ORIGIN) as sock:
        sock.receive_json()
        sock.send_bytes(b"\x00\x01")
        event_bus.push(JobEvent(type=EventType.STARTED, job_id="j9", at=3.0))

        assert sock.receive_json() == {"type": "started", "job_id": "j9", "at": 3.0}


# =====================================================================
# Disconnect / cleanup
# =====================================================================


def test_disconnect_unsubscribes_the_queue(client: TestClient, jobs: MagicMock, event_bus: FakeEventBus) -> None:
    jobs.list_jobs.return_value = []

    with client.websocket_connect("/ws/events", headers=LOCAL_ORIGIN) as sock:
        sock.receive_json()

    assert len(event_bus.subscribed) == 1
    assert event_bus.unsubscribed == event_bus.subscribed


def test_failure_while_building_snapshot_still_unsubscribes(client: TestClient, jobs: MagicMock,
                                                            event_bus: FakeEventBus) -> None:
    # Error handling: a crash mid-handler must not leak the subscriber queue (it would grow forever)
    jobs.list_jobs.side_effect = RuntimeError("job table exploded")

    with pytest.raises(Exception):  # noqa: B017 - any server-side failure closes the socket
        with client.websocket_connect("/ws/events", headers=LOCAL_ORIGIN) as sock:
            sock.receive_json()

    assert event_bus.unsubscribed == event_bus.subscribed


def test_websocket_never_touches_torch_while_streaming_an_oom_failure(client: TestClient, jobs: MagicMock,
                                                                      event_bus: FakeEventBus) -> None:
    jobs.list_jobs.return_value = [make_job("j1", JobStatus.FAILED, error="Hết VRAM")]
    fake_torch = MagicMock(name="torch")

    with patch.dict(sys.modules, {"torch": fake_torch}):
        with client.websocket_connect("/ws/events", headers=LOCAL_ORIGIN) as sock:
            snapshot = sock.receive_json()
            event_bus.push(JobEvent(type=EventType.FAILED, job_id="j2", at=4.0, data={"error": "Hết VRAM"}))
            failed = sock.receive_json()

    assert snapshot["jobs"][0]["error"] == "Hết VRAM"
    assert failed["error"] == "Hết VRAM"
    assert fake_torch.mock_calls == []
