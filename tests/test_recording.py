from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import dataclass

import numpy as np
import pytest

from bibazu_vision.recording import CaptureConfig, CaptureManager, load_clip


@pytest.fixture
def managers(tmp_path):
    created = []

    def make(**overrides):
        defaults = dict(pre_roll_seconds=0.1, quiet_seconds=0.1, wait_seconds=0.5, max_seconds=2)
        defaults.update(overrides)
        manager = CaptureManager(CaptureConfig(**defaults), tmp_path / "captures")
        created.append(manager)
        return manager

    yield make
    for manager in created:
        assert manager.close(timeout=5)


def frame(value=0):
    return np.full((8, 10), value, dtype=np.uint8)


def detection(present=True, motion=0.02, angle=0.0):
    return {"present": present, "motion_fraction": motion, "angle_deg": angle, "confidence": 0.9}


def saved(manager):
    assert manager.wait_until_saved(5)
    assert manager.last_clip_path is not None
    return load_clip(manager.last_clip_path)


def test_optional_belt_support_uses_the_lowest_point_of_tilted_contour(managers):
    manager = managers(start_mode="presence", pre_roll_seconds=0)
    contour = np.array([[[1, 3]], [[4, 1]], [[6, 4]], [[3, 6]]])
    part = {**detection(), "touching_border": False, "contour": contour}
    for attempt, enabled in enumerate((True, False)):
        start = float(attempt)
        manager.arm(single_shot=True, measure_belt_lift=enabled)
        for index, shape in enumerate(
            (part, {**part, "contour": contour - [0, 2]}, {**part, "touching_border": True})
        ):
            manager.ingest(frame(), start + index * 0.02, index, shape, belt_angle_deg=30)
        manager.ingest(frame(), start + 0.06, 3, detection(present=False), belt_angle_deg=30)
        manager.poll(start + 0.2)
        rows = [item["measurement"] for item in saved(manager).manifest["frames"]]
        if enabled:
            expected = -3 * 0.5 - 6 * np.sqrt(3) / 2
            assert rows[0]["belt_support_px"] == pytest.approx(expected)
            assert rows[1]["belt_support_px"] == pytest.approx(expected + np.sqrt(3))
            assert rows[2]["belt_support_px"] is None
            assert rows[3]["belt_support_px"] is None
        else:
            assert all("belt_support_px" not in row for row in rows)


def test_hardware_requires_trigger_and_waits_for_visible_motion(managers):
    manager = managers(start_mode="hardware")
    manager.arm()
    assert manager.ingest(frame(), 0.0, 1, detection()).state == "armed"
    assert manager.ingest(frame(), 0.02, 2, detection(motion=0), triggered=True).state == "waiting"
    assert manager.ingest(frame(), 0.1, 3, detection()).state == "moving"
    manager.ingest(frame(), 0.21, 4, detection(present=False, motion=0))
    clip = saved(manager)
    assert clip.manifest["stop_reason"] == "part_left"
    assert clip.manifest["trigger_source"] == "hardware"
    assert clip.manifest["motion_seen"] is True
    assert clip.frame_ids == [1, 2, 3, 4]
    assert manager.poll(0.22).state == "armed"


@pytest.mark.parametrize("angle", [0.0, None])
def test_presence_records_separate_passage_without_motion_or_valid_angle(managers, angle):
    manager = managers(start_mode="presence", pre_roll_seconds=0)
    for attempt in range(2):
        start = attempt * 2.0
        manager.arm(single_shot=True)
        assert (
            manager.ingest(
                frame(), start, attempt * 20, detection(present=False, motion=0, angle=None)
            ).state
            == "armed"
        )
        for index in range(6):
            manager.ingest(
                frame(100),
                start + 0.1 + index * 0.05,
                attempt * 20 + index + 1,
                detection(present=True, motion=0, angle=angle),
            )
        manager.ingest(
            frame(), start + 0.4, attempt * 20 + 7, detection(present=False, motion=0, angle=None)
        )
        manager.ingest(
            frame(), start + 0.55, attempt * 20 + 8, detection(present=False, motion=0, angle=None)
        )
        clip = saved(manager)
        assert clip.manifest["stop_reason"] == "part_left"
        assert clip.manifest["trigger_source"] == "presence"
        assert not clip.manifest["motion_seen"]
        assert manager.poll(start + 0.6).state == "idle"
        assert len(manager.completed_clips) == attempt + 1


def test_presence_requires_full_absence_quiet_time_even_after_motion(managers):
    manager = managers(start_mode="presence", pre_roll_seconds=0, quiet_seconds=0.1)
    manager.arm(single_shot=True)
    manager.ingest(frame(), 0.0, 1, detection(motion=0.02))
    manager.ingest(frame(), 0.2, 2, detection(motion=0))
    assert manager.ingest(frame(), 0.3, 3, detection(present=False, motion=0)).state != "idle"
    manager.ingest(frame(), 0.35, 4, detection(motion=0))
    manager.ingest(frame(), 0.4, 5, detection(present=False, motion=0))
    manager.ingest(frame(), 0.55, 6, detection(present=False, motion=0))
    assert saved(manager).manifest["end_timestamp"] == 0.55


def test_wait_timeout_without_frames_is_saved_and_never_claims_a_passage(managers):
    manager = managers(start_mode="hardware")
    assert manager.trigger(1.0).state == "waiting"
    assert manager.poll(1.6).reason == "no_motion_timeout"
    clip = saved(manager)
    assert clip.manifest["motion_seen"] is False
    assert clip.manifest["stop_reason"] == "no_motion_timeout"
    assert clip.frames == []


def test_implicit_trigger_and_poll_use_current_high_resolution_clock(managers, monkeypatch):
    clock = [1.0]
    monkeypatch.setattr("bibazu_vision.recording.time.perf_counter", lambda: clock[0])
    manager = managers(start_mode="hardware")
    manager.arm()
    manager.ingest(frame(), 0.8, 1, detection(motion=0))
    assert manager.trigger().state == "waiting"
    clock[0] = 1.6
    assert manager.poll().reason == "no_motion_timeout"
    clip = saved(manager)
    assert clip.manifest["trigger_timestamp"] == 1.0
    assert clip.manifest["end_timestamp"] == 1.6
    assert clip.frame_ids == []


def test_motion_needs_presence_and_lingering_part_is_not_finished(managers):
    manager = managers(start_mode="motion", pre_roll_seconds=0)
    manager.arm()
    assert manager.ingest(frame(), 0.0, 1, detection(present=False)).state == "armed"
    assert manager.ingest(frame(), 0.1, 2, detection()).state == "moving"
    assert manager.ingest(frame(), 0.8, 3, detection(motion=0)).state == "moving"
    assert manager.poll(2.2).reason == "max_duration"
    clip = saved(manager)
    assert clip.manifest["stop_reason"] == "max_duration"
    assert clip.frame_ids == [2, 3]


def test_exit_motion_must_settle_before_part_left(managers):
    manager = managers(pre_roll_seconds=0)
    manager.arm()
    manager.ingest(frame(), 0.0, 1, detection())
    assert manager.ingest(frame(), 0.05, 2, detection(present=False)).state == "moving"
    assert manager.ingest(frame(), 0.1, 3, detection(present=False, motion=0)).state == "moving"
    manager.ingest(frame(), 0.16, 4, detection(present=False, motion=0))
    assert saved(manager).manifest["stop_reason"] == "part_left"


def test_snapshot_immutable_originals_and_overlay_metadata_round_trip(managers, tmp_path):
    @dataclass
    class Detection:
        contour: np.ndarray
        center: tuple[float, float] = (5.0, 4.0)
        box: tuple = ((1, 1), (8, 1), (8, 6), (1, 6))
        area: float = 35.0
        angle_deg: float = 1.25
        axis_deg: float = 2.5
        confidence: float = 0.9
        touching_border: bool = False
        processing_ms: float = 0.7
        motion_fraction: float = 0.02

    manager = managers(pre_roll_seconds=0)
    manager.arm()
    image = frame(17)
    result = Detection(np.ones((4, 1, 2), dtype=np.int32))
    manager.ingest(image, 10.0, 101, result)
    image[:] = 200
    result.contour[:] = 999
    manager.disarm()
    clip = saved(manager)
    assert np.all(clip.frames[0] == 17)
    assert not clip.frames[0].flags.writeable
    assert clip.measurements[0]["present"] is True
    assert clip.measurements[0]["box"] == [[1.0, 1.0], [8.0, 1.0], [8.0, 6.0], [1.0, 6.0]]
    assert "contour" not in clip.measurements[0]
    assert clip.measurements[0]["angle_deg"] == 1.25
    assert clip.timestamps == [10.0]
    assert clip.frame_ids == [101]
    export = clip.export_csv(tmp_path / "export.csv")
    assert "1.25" in export.read_text(encoding="utf-8")
    assert (clip.path / "measurements.csv").exists()
    assert not list(clip.path.parent.glob("*.tmp"))


def test_memory_overflow_is_explicit_and_persists_retained_frames(managers):
    # Each tiny frame reserves its pixels and 512 bytes for bounded metadata.
    manager = managers(pre_roll_seconds=0, max_memory_mb=0.0012)
    manager.arm()
    manager.ingest(frame(1), 0.0, 1, detection())
    manager.ingest(frame(2), 0.01, 2, detection())
    status = manager.ingest(frame(3), 0.02, 3, detection())
    assert status.reason == "memory_limit"
    assert status.dropped_frames == 1
    assert status.buffered_bytes <= int(0.0012 * 1024 * 1024)
    clip = saved(manager)
    assert clip.manifest["aborted"] is True
    assert clip.manifest["stop_reason"] == "memory_limit"
    assert clip.manifest["dropped_frames"] == 1
    assert clip.frame_ids == [1, 2]
    assert manager.status.buffered_bytes == 0


def test_writer_is_nonblocking_and_its_frames_share_the_memory_budget(managers):
    manager = managers(
        start_mode="manual", pre_roll_seconds=0, max_memory_mb=0.002, writer_queue_depth=1
    )
    entered, release = threading.Event(), threading.Event()
    persist = manager._persist

    def slow_persist(capture):
        entered.set()
        assert release.wait(5)
        return persist(capture)

    manager._persist = slow_persist
    manager.trigger(0.0)
    manager.ingest(frame(), 0.01, 1, detection())
    manager.disarm()
    assert entered.wait(5)
    try:
        assert manager.status.buffered_bytes > 0
        assert manager.trigger(0.1).reason == "writer_busy"
        assert manager.status.rejected_triggers == 1
        assert manager.ingest(frame(), 0.11, 2, detection()).writer_pending == 1
        assert manager.status.buffered_bytes <= int(0.002 * 1024 * 1024)
    finally:
        release.set()
    saved(manager)
    assert manager.status.buffered_bytes == 0


def test_hardware_clip_contains_only_recent_pre_roll_and_detects_frame_id_gaps(managers):
    manager = managers(start_mode="hardware")
    manager.arm()
    manager.ingest(frame(), 0.0, 1, detection(motion=0))
    manager.ingest(frame(), 0.4, 8, detection(motion=0))
    manager.ingest(frame(), 0.45, 9, detection(), triggered=True)
    manager.ingest(frame(), 0.56, 12, detection(present=False, motion=0))
    clip = saved(manager)
    assert clip.frame_ids == [8, 9, 12]
    assert clip.manifest["frame_id_gaps"] == 2


def test_frame_dimensions_reset_aborts_previous_clip_safely(managers):
    manager = managers(pre_roll_seconds=0, start_mode="manual")
    manager.trigger(0)
    manager.ingest(frame(), 0.1, 1, detection())
    manager.ingest(np.zeros((12, 10), np.uint8), 0.2, 2, detection())
    clip = saved(manager)
    assert clip.manifest["stop_reason"] == "image_shape_changed"
    assert clip.manifest["aborted"] is True
    assert len(clip.frames) == 1


def test_close_flushes_active_clip_and_surfaces_disk_failure(managers):
    manager = managers(pre_roll_seconds=0)
    manager.arm()
    manager.ingest(frame(), 0.0, 1, detection())
    assert manager.close(timeout=5)
    assert load_clip(manager.last_clip_path).manifest["stop_reason"] == "closed"
    with pytest.raises(RuntimeError):
        manager.arm()

    failing = managers(pre_roll_seconds=0)
    failing._persist = lambda _capture: (_ for _ in ()).throw(OSError("disk full"))
    failing.trigger(0.0)
    failing.ingest(frame(), 0.0, 1, detection())
    failing.disarm()
    assert failing.wait_until_saved(5)
    assert "disk full" in failing.status.error
    assert failing.last_clip_path is None
    assert failing.completed_clips[-1].error == "OSError: disk full"
    assert failing.status.buffered_bytes == 0


def test_loading_rejects_external_frame_paths(managers, tmp_path):
    manager = managers(pre_roll_seconds=0)
    manager.trigger(0)
    manager.ingest(frame(), 0.0, 1, detection())
    manager.disarm()
    clip = saved(manager)
    external = tmp_path / "external.npy"
    np.save(external, frame())
    manifest = clip.manifest
    manifest["frames"][0]["file"] = str(external)
    (clip.path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="escapes"):
        load_clip(clip.path)


def test_configuration_requires_idle_and_capture_metadata_is_a_snapshot(managers):
    manager = managers(start_mode="manual")
    manager.arm()
    manager.ingest(frame(), 0.0, 1, detection(motion=0))
    assert manager.status.buffered_frames == 1
    config = CaptureConfig(start_mode="manual", pre_roll_seconds=0, max_seconds=3, max_memory_mb=1)
    manager.configure(config)
    assert manager.status.buffered_frames == 0
    manager.metadata = {"processing_config": {"reference_angle_deg": 3.5}}
    manager.trigger(0.1)
    manager.ingest(frame(), 0.1, 2, detection())
    with pytest.raises(RuntimeError, match="idle"):
        manager.configure(config)
    manager.metadata["processing_config"]["reference_angle_deg"] = 99
    manager.disarm()
    clip = saved(manager)
    assert clip.manifest["capture_config"]["max_seconds"] == 3
    assert clip.manifest["metadata"]["processing_config"]["reference_angle_deg"] == 3.5
    with pytest.raises(ValueError, match="writer_queue_depth"):
        manager.configure(CaptureConfig(writer_queue_depth=2))


@pytest.mark.parametrize(
    "arguments",
    [
        {"max_memory_mb": 0},
        {"wait_seconds": -1},
        {"start_mode": "unknown"},
        {"motion_threshold": float("nan")},
        {"writer_queue_depth": 0},
    ],
)
def test_invalid_config_rejected(arguments):
    with pytest.raises(ValueError):
        CaptureConfig(**arguments)


def wait_for_writer(predicate):
    deadline = time.perf_counter() + 3
    while time.perf_counter() < deadline:
        if predicate():
            return
        time.sleep(0.005)
    raise AssertionError("streaming writer did not make progress")


def test_timed_minute_streams_every_original_beyond_ram_budget_and_ignores_passage_end(managers):
    manager = managers(
        start_mode="hardware",
        max_seconds=0.5,
        wait_seconds=0.1,
        max_memory_mb=0.002,
        pre_roll_seconds=0,
    )
    original_config = manager.config
    status = manager.start_timed(60, now=10)
    assert status.timed_active and status.remaining_seconds == 60
    for index in range(60):
        pixels = frame(index)
        status = manager.ingest(
            pixels,
            10 + index,
            index,
            detection(present=index % 2 == 0, motion=0, angle=index),
            triggered=True,
        )
        pixels[:] = 255
        assert status.state == "moving"
        assert status.recorded_frames == index + 1
        assert status.buffered_bytes <= manager.config.max_memory_mb * 1024**2
        wait_for_writer(lambda: manager.status.buffered_frames == 0)
    assert list(manager.output_dir.glob("session_*/manifest.json")) == []
    assert len(list(manager.output_dir.glob(".session_*.tmp/frames/*.npy"))) == 60
    # The deadline is exclusive; this frame belongs after the requested minute.
    manager.ingest(frame(99), 70, 99, detection())
    clip = saved(manager)
    assert clip.manifest["stop_reason"] == "duration_elapsed"
    assert clip.manifest["end_timestamp"] == 70
    assert clip.manifest["trigger_source"] == "timed"
    assert clip.manifest["capture_config"]["duration_seconds"] == 60
    assert not clip.manifest["aborted"]
    assert clip.frame_ids == list(range(60))
    assert [row["angle_deg"] for row in clip.measurements] == list(range(60))
    for index, pixels in enumerate(clip.frames):
        np.testing.assert_array_equal(pixels, frame(index))
    assert manager.config is original_config
    assert manager.status.state == "idle"
    assert manager.status.buffered_bytes == 0


@pytest.mark.parametrize("stop", ["manual", "disconnect"])
def test_timed_recording_can_be_stopped_early_without_losing_queued_images(managers, stop):
    manager = managers()
    manager.start_timed(now=10)
    manager.ingest(frame(23), 10, 1, detection(motion=0))
    if stop == "manual":
        manager.disarm()
    else:
        assert manager.close(timeout=3)
    clip = saved(manager)
    assert clip.manifest["stop_reason"] == ("manual_stop" if stop == "manual" else "closed")
    assert clip.frame_ids == [1]
    np.testing.assert_array_equal(clip.frames[0], frame(23))
    assert manager.status.buffered_bytes == 0


def test_timed_recording_without_camera_frames_reports_failure(managers):
    manager = managers()
    manager.start_timed(1, now=10)
    manager.poll(11)
    clip = saved(manager)
    assert clip.manifest["stop_reason"] == "no_frames"
    assert clip.manifest["aborted"]
    assert manager.status.error


def test_timed_recording_writer_error_stops_acquisition_and_releases_memory(managers, monkeypatch):
    manager = managers()

    def disk_full(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(np, "save", disk_full)
    manager.start_timed(now=10)
    manager.ingest(frame(), 10, 1, detection())
    assert manager.wait_until_saved(3)
    assert "disk full" in manager.status.error
    assert manager.status.state == "idle"
    assert manager.status.buffered_bytes == 0
    assert manager.last_clip_path is None
    assert manager.completed_clips[-1].reason == "write_error"


def test_timed_recording_slow_disk_aborts_instead_of_exceeding_memory_limit(managers):
    manager = managers(max_memory_mb=0.0012)
    persist = manager._persist
    release = threading.Event()

    def slow_writer(capture):
        assert release.wait(3)
        return persist(capture)

    manager._persist = slow_writer
    try:
        manager.start_timed(now=10)
        for index in range(3):
            manager.ingest(frame(index), 10 + index * 0.01, index, detection())
        assert manager.status.reason == "memory_limit"
        assert manager.status.error
        assert manager.status.dropped_frames == 1
        assert manager.status.buffered_bytes <= manager.config.max_memory_mb * 1024**2
    finally:
        release.set()
    clip = saved(manager)
    assert clip.manifest["aborted"]
    assert clip.frame_ids == [0, 1]
    assert manager.status.buffered_bytes == 0


def test_timed_recording_refuses_armed_capture_and_invalid_durations(managers):
    manager = managers()
    for seconds in (0, -1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            manager.start_timed(seconds)
    manager.arm()
    with pytest.raises(RuntimeError, match="entschärfter"):
        manager.start_timed()


def test_clip_publication_retries_temporary_windows_directory_locks(managers, monkeypatch):
    manager = managers()
    replace = os.replace
    attempts = []

    def temporarily_locked(source, target):
        attempts.append((source, target))
        if len(attempts) < 3:
            raise PermissionError("temporary sharing violation")
        replace(source, target)

    monkeypatch.setattr(os, "replace", temporarily_locked)
    manager.start_timed(now=10)
    manager.ingest(frame(42), 10, 1, detection())
    manager.disarm()
    clip = saved(manager)
    assert len(attempts) == 3
    assert not manager.status.error
    assert clip.frame_ids == [1]
    np.testing.assert_array_equal(clip.frames[0], frame(42))
