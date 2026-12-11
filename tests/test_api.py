"""HTTP + Qt pipeline integration using a synthetic queued camera only."""

import json
import os
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PyQt6.QtWidgets import QApplication, QWidget
from test_worker import FakeAcquisitionCamera

from bibazu_vision import review_video
from bibazu_vision import worker as worker_module
from bibazu_vision.api import VisionApi
from bibazu_vision.api_capture import ApiCapture
from bibazu_vision.camera import CameraConfig
from bibazu_vision.local_api_runtime import ApiError, SessionLease
from bibazu_vision.processing import ProcessingConfig
from bibazu_vision.recording import CaptureConfig, CaptureManager


@pytest.fixture
def harness(tmp_path, monkeypatch):
    qt = QApplication.instance() or QApplication([])
    created = []
    monkeypatch.setattr(
        worker_module,
        "BaumerCamera",
        lambda config: created.append(FakeAcquisitionCamera(config)) or created[-1],
    )
    workers = []
    pools = []
    clients = []
    windows = []

    def wait(predicate, timeout=3):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            qt.processEvents()
            if predicate():
                return
            time.sleep(0.002)
        raise AssertionError("condition timed out")

    def start(mode):
        worker = worker_module.PipelineWorker(
            CameraConfig(mode="live"),
            ProcessingConfig(threshold=100, min_area=20),
            CaptureConfig(
                start_mode=mode,
                pre_roll_seconds=0,
                quiet_seconds=0.03,
                wait_seconds=1,
                max_seconds=2,
            ),
            tmp_path / mode,
        )
        workers.append(worker)
        worker.start()
        wait(lambda: len(created) == len(workers))
        camera = created[-1]
        camera.items.put((np.full((64, 96), 185, dtype=np.uint8), False))
        wait(lambda: worker.snapshot() is not None)
        window = QWidget()
        window.worker = worker
        windows.append(window)
        api = VisionApi(window)
        client = TestClient(api.app)
        pool = ThreadPoolExecutor(1)
        pools.append(pool)
        clients.append(client)

        def request(method, path, **kwargs):
            future = pool.submit(client.request, method, "/api/v1/" + path, **kwargs)
            wait(future.done)
            return future.result()

        session = request("POST", "sessions", json={})
        assert session.status_code == 201, session.text
        return worker, camera, api, request, {"X-Session-Id": session.json()["session_id"]}

    yield start, wait
    for worker in workers:
        worker.stop()
        assert worker.wait(3000)
    for pool in pools:
        pool.shutdown()
    for client in clients:
        client.close()
    for window in windows:
        window.deleteLater()
    qt.processEvents()


def blank(camera):
    camera.items.put((np.full((64, 96), 185, dtype=np.uint8), False))


def test_trial_start_rejects_settings_in_flight_without_blocking_and_can_retry(
    harness, monkeypatch
):
    start, wait = harness
    worker, camera, api, request, headers = start("manual")
    entered, release = threading.Event(), threading.Event()
    apply = camera.apply_settings

    def delayed_apply(**values):
        entered.set()
        assert release.wait(5)
        return apply(**values)

    monkeypatch.setattr(camera, "apply_settings", delayed_apply)
    body = {"run_id": "run-settings", "trial_id": "trial-settings"}
    worker.command("camera_settings", {"exposure_us": 5000, "fps": 80})
    try:
        wait(entered.is_set)
        response = request("POST", "trials", json=body, headers=headers)
        assert response.status_code == 409
        assert "Kameraeinstellungen" in response.text
        assert not worker.api_capture.busy()
        assert request("GET", "trials/trial-settings").status_code == 404
    finally:
        release.set()
    wait(lambda: not worker.camera_settings_updating)
    assert request("POST", "trials", json=body, headers=headers).status_code == 202
    assert request("POST", "trials/trial-settings/abort", headers=headers).status_code == 202
    wait(lambda: not worker.api_capture.busy())


@pytest.mark.parametrize("mode", ["motion", "hardware", "manual"])
def test_trial_single_shot_ids_full_measurements_and_locked_reference(harness, mode):
    start, wait = harness
    worker, camera, api, request, headers = start(mode)
    body = {"run_id": "run-1", "trial_id": "trial-1", "context": {"part_name": "Dk1i"}}
    response = request("POST", "trials", json=body, headers=headers)
    assert response.status_code == 202, response.text
    wait(lambda: worker.api_capture.trials["trial-1"]["status"] == "armed")
    worker.command("config", {"threshold": 200})
    worker.command("capture_config", {"start_mode": "manual"})
    if mode == "manual":
        assert request("POST", "trials/trial-1/trigger", headers=headers).status_code == 202
    camera.send_frame(x=20, triggered=mode == "hardware")
    wait(lambda: worker.snapshot()["status"].state in {"waiting", "moving"})
    camera.send_frame(x=25)
    blank(camera)
    time.sleep(0.06)
    blank(camera)
    wait(lambda: not worker.api_capture.busy())
    result = request("GET", "trials/trial-1").json()
    assert result["status"] == "completed", result
    assert result["manifest"]["metadata"]["run_id"] == "run-1"
    assert result["manifest"]["metadata"]["trial_id"] == "trial-1"
    assert result["manifest"]["metadata"]["processing"]["threshold"] == 100
    assert len(result["measurements"]) == result["manifest"]["frame_count"]
    assert worker.snapshot()["status"].state == "idle"
    previous = worker.snapshot()["last_clip"]
    camera.send_frame(x=20, triggered=True)
    blank(camera)
    time.sleep(0.06)
    blank(camera)
    wait(lambda: camera.items.empty())
    assert worker.snapshot()["last_clip"] == previous
    assert request("POST", "trials", json=body, headers=headers).status_code == 409
    assert request("GET", "trials/missing").status_code == 404


def test_presence_override_records_two_unrotated_parts_without_hardware_trigger(harness):
    start, wait = harness
    worker, camera, api, request, headers = start("hardware")
    assert request("GET", "capabilities").json()["trial_start_mode_override"]
    for attempt in range(2):
        trial_id = f"presence-{attempt}"
        response = request(
            "POST",
            "trials",
            json={
                "run_id": "r",
                "trial_id": trial_id,
                "start_mode": "presence",
            },
            headers=headers,
        )
        assert response.status_code == 202
        wait(lambda key=trial_id: worker.api_capture.trials[key]["status"] == "armed")
        for _ in range(4):
            camera.send_frame(x=20)
        wait(lambda: worker.snapshot()["status"].state in {"waiting", "moving"})
        blank(camera)
        time.sleep(0.06)
        blank(camera)
        wait(lambda: not worker.api_capture.busy())
        result = request("GET", "trials/" + trial_id).json()
        assert result["status"] == "completed"
        assert result["manifest"]["trigger_source"] == "presence"
        assert result["manifest"]["capture_config"]["start_mode"] == "presence"
        assert worker.capture_config.start_mode == "hardware"
        assert result["manifest"]["metadata"]["trial_id"] == trial_id


def test_qualified_presence_ignores_intrusion_and_restores_config_after_trial(harness):
    start, wait = harness
    worker, camera, api, request, headers = start("hardware")
    original = worker.capture_config
    assert request("GET", "capabilities").json()["qualified_presence_start"]
    response = request(
        "POST",
        "trials",
        headers=headers,
        json={
            "run_id": "r",
            "trial_id": "qualified",
            "start_mode": "presence",
            "presence_confirm_seconds": 0.1,
        },
    )
    assert response.status_code == 202, response.text
    wait(lambda: worker.api_capture.trials["qualified"]["status"] == "armed")
    assert worker.capture_config.pre_roll_seconds >= 0.15
    camera.send_frame(x=20)
    wait(lambda: worker.snapshot()["detection"].angle_deg is not None)
    blank(camera)
    wait(lambda: worker.snapshot()["detection"].angle_deg is None)
    assert request("GET", "trials/qualified").json()["status"] == "armed"
    assert worker.snapshot()["last_clip"] is None
    for _ in range(4):
        time.sleep(0.02)
        blank(camera)
    for _ in range(8):
        camera.send_frame(x=20)
        time.sleep(0.02)
    wait(lambda: worker.api_capture.trials["qualified"]["status"] == "recording")
    blank(camera)
    time.sleep(0.06)
    blank(camera)
    wait(lambda: not worker.api_capture.busy())
    result = request("GET", "trials/qualified").json()
    assert result["status"] == "completed"
    assert result["manifest"]["capture_config"]["presence_confirm_seconds"] == 0.1
    assert worker.capture_config == original


def test_presence_confirmation_validation_does_not_reserve_rejected_id(harness):
    start, wait = harness
    worker, camera, api, request, headers = start("manual")
    body = {"run_id": "r", "trial_id": "invalid-guard", "presence_confirm_seconds": 0.1}
    assert request("POST", "trials", json=body, headers=headers).status_code == 422
    assert "invalid-guard" not in worker.api_capture.trials
    body.update(start_mode="presence", presence_confirm_seconds=0.01)
    assert request("POST", "trials", json=body, headers=headers).status_code == 422
    assert "invalid-guard" not in worker.api_capture.trials


def test_guard_is_restored_when_waiting_trial_is_aborted(harness):
    start, wait = harness
    worker, camera, api, request, headers = start("presence")
    original = worker.capture_config
    response = request(
        "POST",
        "trials",
        json={
            "run_id": "r",
            "trial_id": "cancel-guard",
            "presence_confirm_seconds": 0.2,
        },
        headers=headers,
    )
    assert response.status_code == 202
    wait(lambda: worker.api_capture.trials["cancel-guard"]["status"] == "armed")
    assert worker.capture_config.presence_confirm_seconds == 0.2
    assert request("POST", "trials/cancel-guard/abort", headers=headers).status_code == 202
    wait(lambda: not worker.api_capture.busy())
    assert worker.capture_config == original


def test_compact_trial_writes_directly_to_reserved_target(harness, tmp_path):
    from pathlib import Path

    start, wait = harness
    worker, camera, api, request, headers = start("hardware")
    destination = tmp_path / "reserved"
    destination.mkdir()
    (destination / "capture-request.json").write_text(
        json.dumps(
            {
                "format": "review_video_v1",
                "run_id": "run",
                "trial_id": "compact",
            }
        )
    )
    body = {
        "run_id": "run",
        "trial_id": "compact",
        "start_mode": "presence",
        "storage_profile": "review_video_v1",
        "output_directory": str(destination),
    }
    assert request("GET", "capabilities").json()["direct_trial_output"]
    assert (
        request("POST", "trials", json=dict(body, trial_id="wrong"), headers=headers).status_code
        == 422
    )
    assert request("POST", "trials", json=body, headers=headers).status_code == 202
    wait(lambda: worker.api_capture.trials["compact"]["status"] == "armed")
    for _ in range(4):
        camera.send_frame(x=20)
    wait(lambda: worker.snapshot()["status"].state in {"waiting", "moving"})
    blank(camera)
    time.sleep(0.06)
    blank(camera)
    wait(lambda: not worker.api_capture.busy(), timeout=5)
    result = request("GET", "trials/compact").json()
    assert result["status"] == "completed", result
    assert result["manifest"]["schema_version"] == 2
    assert result["manifest"]["media"]["state"] == "available"
    assert Path(result["clip_path"]) == destination / "clip"
    assert len(result["measurements"]) == result["manifest"]["frame_count"]
    assert not list(destination.rglob("*.npy"))
    assert not list((tmp_path / "hardware").rglob("*.mp4"))
    assert worker.capture_config.start_mode == "hardware"
    assert worker.capture.review_target is None if hasattr(worker, "capture") else True


@pytest.mark.parametrize("handoff", ["same_series", "changed_parameters", "expired"])
def test_buffered_passage_is_used_only_by_its_following_trial(tmp_path, handoff):
    queue = deque()
    initial = CaptureConfig(start_mode="motion", quiet_seconds=0.07)
    worker = SimpleNamespace(
        capture_config=initial, command=lambda _name, value: queue.append(value) or True
    )
    manager = CaptureManager(initial, tmp_path)
    api = ApiCapture(worker)
    lease = SessionLease()
    token = lease.acquire()["session_id"]
    config = asdict(initial) | {"start_mode": "presence", "presence_confirm_seconds": 0.05}

    def start(trial_id, pressure, **extras):
        destination = tmp_path / trial_id
        destination.mkdir()
        (destination / "capture-request.json").write_text(json.dumps({
            "format": "review_video_v1", "run_id": "series", "trial_id": trial_id,
        }))
        api.create({
            "run_id": "series", "trial_id": trial_id, "timeout_seconds": 60,
            "context": {"parameters": {"pressure": pressure}},
            "start_mode": "presence", "presence_confirm_seconds": 0.05,
            "storage_profile": "review_video_v1", "output_directory": str(destination),
            "capture_config": config, **extras,
        }, lease, token)
        manager.metadata = {"capture_fps": 112.829081, **api.metadata()}
        api.start(manager, queue.popleft())

    image = np.full((32, 48), 185, dtype=np.uint8)
    visible = {
        "present": True, "angle_deg": 0, "confidence": 0.9, "area": 150,
        "center": [15, 15], "box": [[5, 10], [25, 10], [25, 20], [5, 20]],
    }

    def frames(start_id, end_id, part):
        for i in range(start_id, end_id):
            manager.ingest(image, i * 0.01, i, part)
            api.tick(manager)

    try:
        frames(0, 7, {"present": False})
        start("first", 2000, buffer_following=True)
        frames(7, 27, visible)
        assert api.trials["first"]["status"] == "recording"
        frames(27, 38, {"present": False})
        frames(38, 57, visible)  # Entered and qualified before the next API request.
        assert manager.wait_until_saved(5)
        api.tick(manager)
        first = api.get("first")
        assert first["status"] == "completed"
        assert first["manifest"]["media"]["fps"] == 112.8
        if handoff == "expired":
            frames(57, 150, visible)
        start("second", 2100 if handoff == "changed_parameters" else 2000,
              previous_trial_id="first")
        api.tick(manager)
        if handoff != "same_series":
            assert api.trials["second"]["status"] == "armed"
            assert not (tmp_path / "second" / "clip").exists()
            return
        assert api.trials["second"]["status"] == "recording"
        frames(57, 68, {"present": False})
        assert manager.wait_until_saved(5)
        api.tick(manager)
        second = api.get("second")
        assert second["status"] == "completed"
        assert second["manifest"]["metadata"]["trial_id"] == "second"
        assert [f["frame_id"] for f in second["measurements"] if f["present"]][0] == 38
        assert not {f["frame_id"] for f in first["measurements"]} & {
            f["frame_id"] for f in second["measurements"]
        }
    finally:
        manager.close()


@pytest.mark.parametrize(
    "blocked_stage,abort_next",
    [("video_check", False), ("video_check", True), ("frames", False), ("low_ram", False)],
)
def test_next_trial_can_record_during_preceding_video_write(
    tmp_path, monkeypatch, blocked_stage, abort_next
):
    queue = deque()
    initial = CaptureConfig(
        start_mode="motion",
        quiet_seconds=0.07,
        max_memory_mb=0.11 if blocked_stage == "low_ram" else 256,
    )
    worker = SimpleNamespace(
        capture_config=initial, command=lambda _name, value: queue.append(value) or True
    )
    manager = CaptureManager(initial, tmp_path)
    api = ApiCapture(worker)
    lease = SessionLease()
    token = lease.acquire()["session_id"]
    config = asdict(initial) | {"start_mode": "presence", "presence_confirm_seconds": 0.05}
    checking_video, release_video = threading.Event(), threading.Event()
    video_capture = review_video.cv2.VideoCapture
    persist = manager._persist

    def wait_for_release():
        checking_video.set()
        if not release_video.wait(10):
            raise TimeoutError("Test did not release first video")

    def check_video(path):
        if str(tmp_path / "first") in path:
            wait_for_release()
        return video_capture(path)

    def write_video(capture):
        if capture.review_target == tmp_path / "first":
            wait_for_release()
        return persist(capture)

    if blocked_stage == "video_check":
        monkeypatch.setattr(review_video.cv2, "VideoCapture", check_video)
    else:
        monkeypatch.setattr(manager, "_persist", write_video)

    def start(trial_id, pressure=2000):
        destination = tmp_path / trial_id
        destination.mkdir(exist_ok=True)
        (destination / "capture-request.json").write_text(json.dumps({
            "format": "review_video_v1", "run_id": "series", "trial_id": trial_id,
        }))
        api.create({
            "run_id": "series", "trial_id": trial_id, "timeout_seconds": 60,
            "context": {"parameters": {"pressure": pressure}}, "start_mode": "presence",
            "presence_confirm_seconds": 0.05, "storage_profile": "review_video_v1",
            "output_directory": str(destination), "capture_config": config, "overlap_save": True,
        }, lease, token)
        manager.metadata = {"capture_fps": 100, **api.metadata()}
        api.start(manager, queue.popleft())

    image = np.full((32, 48), 185, dtype=np.uint8)
    clear = {"present": False}
    visible = {
        "present": True, "angle_deg": 0, "confidence": 0.9, "area": 150,
        "center": [15, 15], "box": [[5, 10], [25, 10], [25, 20], [5, 20]],
    }

    def frames(start_id, end_id, part):
        for i in range(start_id, end_id):
            manager.ingest(image, i * 0.01, i, part)
            api.tick(manager)

    try:
        frames(0, 7, clear)
        start("first")
        frames(7, 27, visible)
        frames(27, 38, clear)
        assert checking_video.wait(5)
        api.tick(manager)
        if blocked_stage != "video_check":
            assert manager.status.buffered_frames > 0
        if blocked_stage == "low_ram":
            assert api.get("first")["status"] == "saving"
            assert not api.get("first").get("successor_available")
            release_video.set()
            assert manager.wait_until_saved(5)
            api.tick(manager)
            assert api.get("first")["status"] == "completed"
            start("second")
            assert api.get("second")["ready_for_pulse"] is True
            return
        assert api.get("first")["successor_available"]
        with pytest.raises(ApiError, match="Speicherung"):
            start("second", pressure=2100)
        # A part already visible when arming still has to leave the field.
        frames(38, 48, visible)
        start("second")
        assert api.get("second")["status"] == "armed"
        assert api.get("second")["ready_for_pulse"] is False
        frames(48, 60, clear)
        assert api.get("second")["ready_for_pulse"] is True
        assert api.get("first")["status"] == "saving"
        if abort_next:
            assert api.abort_trial("second")
            api.tick(manager)
            assert api.get("second")["status"] == "aborted"
            assert api.get("first")["status"] == "saving"
            release_video.set()
            assert manager.wait_until_saved(5)
            api.tick(manager)
            assert api.get("first")["status"] == "completed"
            assert api.get("second")["clip_path"] is None
            assert worker.capture_config == initial
            return
        frames(60, 80, visible)
        assert api.get("second")["status"] == "recording"
        frames(80, 92, clear)
        assert manager.status.writer_pending == 2
        assert api.get("second")["status"] == "saving"
        release_video.set()
        assert manager.wait_until_saved(5)
        api.tick(manager)
        first, second = api.get("first"), api.get("second")
        assert first["status"] == second["status"] == "completed"
        assert first["manifest"]["metadata"]["trial_id"] == "first"
        assert second["manifest"]["metadata"]["trial_id"] == "second"
        assert all(row["frame_id"] < 38 for row in first["measurements"])
        assert all(row["frame_id"] >= 48 for row in second["measurements"])
        assert worker.capture_config == initial
    finally:
        release_video.set()
        manager.close()


def test_session_expiry_aborts_active_capture_and_reports_buffer_loss(harness):
    start, wait = harness
    worker, camera, api, request, headers = start("hardware")
    worker.api_capture.samples = deque(maxlen=2)
    request("POST", "trials", json={"run_id": "r", "trial_id": "t"}, headers=headers)
    wait(lambda: worker.api_capture.trials["t"]["status"] == "armed")
    camera.send_frame(triggered=True)
    camera.send_frame(x=25)
    camera.send_frame(x=30)
    wait(lambda: worker.api_capture.sequence >= 4)
    batch = request("GET", "measurements?after=0").json()
    assert batch["overflow"]
    assert len(batch["measurements"]) == 2
    assert "valid" in batch["measurements"][0]
    api.lease.invalidate()
    wait(lambda: not worker.api_capture.busy())
    result = request("GET", "trials/t").json()
    assert result["status"] == "aborted"
    assert result["manifest"]["aborted"]
    assert result["manifest"]["stop_reason"] == "session_expired"
    assert request("POST", "trials/t/trigger", headers=headers).status_code == 409


def test_writer_failure_is_not_completed(harness, monkeypatch):
    start, wait = harness
    worker, camera, api, request, headers = start("manual")

    def fail(*args):
        raise OSError("disk full")

    monkeypatch.setattr(CaptureManager, "_persist", fail)
    request("POST", "trials", json={"run_id": "r", "trial_id": "t"}, headers=headers)
    wait(lambda: worker.api_capture.trials["t"]["status"] == "armed")
    request("POST", "trials/t/trigger", headers=headers)
    camera.send_frame()
    camera.send_frame(x=25)
    blank(camera)
    time.sleep(0.06)
    blank(camera)
    wait(lambda: not worker.api_capture.busy())
    result = request("GET", "trials/t").json()
    assert result["status"] == "failed"
    assert "disk full" in result["error"]
    assert result["clip_path"] is None


def test_abort_while_armed_and_request_validation(harness):
    start, wait = harness
    worker, camera, api, request, headers = start("motion")
    assert (
        request("POST", "trials", json={"run_id": "", "trial_id": "t"}, headers=headers).status_code
        == 422
    )
    assert request("GET", "measurements?after=-1").status_code == 422
    request("POST", "trials", json={"run_id": "r", "trial_id": "t"}, headers=headers)
    wait(lambda: worker.api_capture.trials["t"]["status"] == "armed")
    assert request("POST", "trials/t/trigger", headers=headers).status_code == 409
    assert request("POST", "trials/t/abort", headers=headers).status_code == 202
    wait(lambda: not worker.api_capture.busy())
    assert request("GET", "trials/t").json()["status"] == "aborted"


def test_completion_between_worker_ticks_is_still_reported(tmp_path):
    config = CaptureConfig(start_mode="manual", wait_seconds=0.01, max_seconds=0.02)
    worker = SimpleNamespace(command=lambda *args: True, capture_config=config)
    api = ApiCapture(worker)
    lease = SessionLease()
    token = lease.acquire()["session_id"]
    request = {
        "run_id": "r",
        "trial_id": "t",
        "context": {},
        "timeout_seconds": 60,
        "capture_config": asdict(config),
    }
    capture = CaptureManager(config, tmp_path)
    try:
        api.create(request, lease, token)
        api.start(capture, request)
        api.trigger(capture)
        capture.poll(time.perf_counter() + 1)
        assert capture.wait_until_saved(2)
        api.tick(capture)
        result = api.get("t")
        assert result["status"] == "failed"
        assert result["clip_path"] is not None
        assert result["manifest"]["frame_count"] == 0
    finally:
        capture.close()


def test_latest_gui_capture_mode_and_results_after_disconnect(harness):
    start, wait = harness
    worker, camera, api, request, headers = start("hardware")
    api.window.capture_config = lambda: CaptureConfig(start_mode="manual", max_seconds=2)
    request("POST", "trials", json={"run_id": "r", "trial_id": "gui-mode"}, headers=headers)
    wait(lambda: worker.api_capture.trials["gui-mode"]["status"] == "armed")
    assert worker.capture_config.start_mode == "manual"
    assert request("POST", "trials/gui-mode/trigger", headers=headers).status_code == 202
    camera.send_frame()
    wait(lambda: worker.snapshot()["status"].state in {"waiting", "moving"})
    worker.stop()
    assert worker.wait(3000)
    result = request("GET", "trials/gui-mode").json()
    assert result["status"] == "aborted"
    assert result["manifest"]["metadata"]["trial_id"] == "gui-mode"
    assert result["manifest"]["capture_config"]["start_mode"] == "manual"
