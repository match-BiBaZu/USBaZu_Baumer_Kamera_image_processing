"""Bounded, nonblocking passage capture and lossless clip replay.

Camera timestamps must use time.perf_counter(), a high-resolution monotonic
clock. The camera worker owns public methods; a background writer owns disk IO.
Image arrays are copied once on ingestion, then ownership is transferred to the
writer. The memory limit includes pre-roll, current capture and pending writes.
"""

from __future__ import annotations

import csv
import json
import math
import os
import queue
import threading
import time
import uuid
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class CaptureConfig:
    pre_roll_seconds: float = 0.15
    quiet_seconds: float = 0.15
    wait_seconds: float = 2.0
    max_seconds: float = 5.0
    motion_threshold: float = 0.003
    max_memory_mb: float = 256.0
    start_mode: str = "motion"
    writer_queue_depth: int = 3
    presence_confirm_seconds: float = 0.0

    def __post_init__(self) -> None:
        if self.start_mode not in {"motion", "presence", "hardware", "manual"}:
            raise ValueError("start_mode must be motion, presence, hardware or manual")
        for name in ("quiet_seconds", "wait_seconds", "max_seconds", "max_memory_mb"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive and finite")
        if not math.isfinite(self.pre_roll_seconds) or self.pre_roll_seconds < 0:
            raise ValueError("pre_roll_seconds must be nonnegative and finite")
        if not math.isfinite(self.motion_threshold) or not 0 <= self.motion_threshold <= 1:
            raise ValueError("motion_threshold must be between 0 and 1")
        if self.writer_queue_depth < 1:
            raise ValueError("writer_queue_depth must be positive")
        if not math.isfinite(self.presence_confirm_seconds) or not (
            self.presence_confirm_seconds == 0 or 0.05 <= self.presence_confirm_seconds <= 0.5
        ):
            raise ValueError("presence_confirm_seconds must be 0 or between 0.05 and 0.5")
        if self.start_mode == "presence" and self.presence_confirm_seconds:
            object.__setattr__(
                self,
                "pre_roll_seconds",
                max(self.pre_roll_seconds, self.presence_confirm_seconds + 0.05),
            )


@dataclass(frozen=True)
class CaptureStatus:
    state: str
    reason: str | None
    buffered_frames: int
    buffered_bytes: int
    dropped_frames: int
    writer_pending: int
    error: str | None = None
    rejected_triggers: int = 0
    timed_active: bool = False
    recorded_frames: int = 0
    remaining_seconds: float | None = None


@dataclass(frozen=True)
class ClipSaveResult:
    path: Path | None
    reason: str
    frame_count: int
    dropped_frames: int
    error: str | None = None
    review_target: Path | None = None


@dataclass
class Clip:
    path: Path
    frames: Sequence[np.ndarray]
    timestamps: list[float]
    frame_ids: list[int | str | None]
    measurements: list[dict[str, Any]]
    manifest: dict[str, Any]

    def export_csv(self, path: str | Path) -> Path:
        """Export measurements using the same columns as automatic clip export."""
        rows = [
            {"timestamp": ts, "frame_id": frame_id, "measurement": measurement}
            for ts, frame_id, measurement in zip(
                self.timestamps, self.frame_ids, self.measurements, strict=True
            )
        ]
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        _write_csv(target, rows)
        return target


@dataclass
class _Frame:
    image: np.ndarray
    timestamp: float
    frame_id: int | str | None
    measurement: dict[str, Any]
    memory_bytes: int


@dataclass
class _Capture:
    start: float
    trigger_source: str
    created_utc: str
    capture_config: dict[str, Any]
    metadata: dict[str, Any]
    frames: deque[_Frame] = field(default_factory=deque)
    motion_seen: bool = False
    last_motion: float | None = None
    last_present: bool = False
    presence_seen: bool = False
    absent_since: float | None = None
    entry_position: tuple[float, float] | None = None
    last_position: tuple[float, float] | None = None
    dropped_frames: int = 0
    pre_roll_truncated_frames: int = 0
    end: float | None = None
    reason: str = ""
    aborted: bool = False
    duration_seconds: float | None = None
    accepted_frames: int = 0
    written_frames: int = 0
    review_target: Path | None = None


def _get(value: Any, name: str, default: Any = None) -> Any:
    return value.get(name, default) if isinstance(value, dict) else getattr(value, name, default)


def _scalar(value: Any) -> float | int | bool | str | None:
    if isinstance(value, np.generic):
        value = value.item()
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    return None


def _measurement(detection: Any) -> dict[str, Any]:
    """Keep only small overlay/measurement fields; never retain mask/contour."""
    fields = (
        "axis_deg",
        "angle_deg",
        "confidence",
        "area",
        "touching_border",
        "exit_guarded",
        "processing_ms",
        "camera_read_ms",
        "trigger_poll_ms",
        "motion_fraction",
        "motion_ratio",
        "motion_score",
    )
    result = {name: _scalar(_get(detection, name)) for name in fields}
    for name, shape in (("center", (2,)), ("box", (4, 2))):
        value = _get(detection, name)
        if value is not None:
            try:
                array = np.asarray(value, dtype=float)
                if array.shape == shape and np.all(np.isfinite(array)):
                    result[name] = array.tolist()
            except (TypeError, ValueError):
                pass
    explicit_presence = next(
        (
            _get(detection, name)
            for name in ("present", "found", "detected")
            if _get(detection, name) is not None
        ),
        None,
    )
    contour = _get(detection, "contour")
    if explicit_presence is not None:
        present = bool(explicit_presence)
    else:
        contour_present = contour is not None and np.size(contour) > 0
        area = result.get("area")
        present = (
            contour_present
            or result.get("center") is not None
            or (isinstance(area, (int, float)) and area > 0)
        )
    result["present"] = bool(present)
    return result


class CaptureManager:
    """Capture one passage at a time without performing disk IO in ingest.

    `arm()` enables automatic starts. `trigger()` starts a manual/hardware wait
    (and arms if needed). Presence mode records appearance through disappearance,
    even without rotation or a motion signal. Other modes require visible motion
    before departure. A part that remains visible ends at the explicit duration
    cap, never as a successful passage.
    """

    _FRAME_OVERHEAD = 512
    _CLEAR_SECONDS = 0.05
    _HANDOFF_SECONDS = 1.0
    _OVERLAP_RESERVE_SECONDS = 0.5

    def __init__(self, config: CaptureConfig, output_dir: str | Path):
        self.config = config
        self.output_dir = Path(output_dir)
        self.metadata: dict[str, Any] = {}
        self.review_target: Path | None = None
        self.last_clip_path: Path | None = None
        self.completed_clips: deque[ClipSaveResult] = deque(maxlen=64)
        self.finished_review: tuple[Path, str, bool] | None = None
        self._lock = threading.RLock()
        self._saved = threading.Condition(self._lock)
        self._jobs: queue.Queue[_Capture] = queue.Queue(config.writer_queue_depth)
        self._closing = threading.Event()
        self._closed = False
        self._armed = False
        self._single_shot = False
        self._buffer_following = False
        self._overlap_save = False
        self._handoff_start: float | None = None
        self._active: _Capture | None = None
        self._pre_roll: deque[_Frame] = deque()
        self._bytes = 0
        self._frames = 0
        self._pending = 0
        self._dropped_frames = 0
        self._rejected_triggers = 0
        self._pre_roll_truncated = 0
        self._presence_candidate = None
        self._presence_needs_clear = False
        self._clear_since: float | None = None
        self._last_timestamp: float | None = None
        self._last_shape: tuple[int, ...] | None = None
        self._last_frame_bytes = 0
        self._reason: str | None = None
        self._error: str | None = None
        self._thread = threading.Thread(target=self._writer, name="clip-writer", daemon=True)
        self._thread.start()

    @property
    def status(self) -> CaptureStatus:
        with self._lock:
            return self._status()

    @property
    def last_clip(self) -> Path | None:
        return self.last_clip_path

    def _status(self) -> CaptureStatus:
        if self._active is not None:
            state = (
                "moving"
                if self._active.motion_seen or self._active.duration_seconds is not None
                else "waiting"
            )
        elif self._pending and not (self._armed and self._overlap_save):
            state = "saving"
        else:
            state = "armed" if self._armed else "idle"
        timed = self._active is not None and self._active.duration_seconds is not None
        return CaptureStatus(
            state,
            self._reason,
            self._frames,
            self._bytes,
            self._dropped_frames,
            self._pending,
            self._error,
            self._rejected_triggers,
            timed,
            self._active.accepted_frames if timed else 0,
            max(
                0.0,
                self._active.start
                + self._active.duration_seconds
                - max(self._active.start, self._last_timestamp or self._active.start),
            )
            if timed
            else None,
        )

    def start_timed(self, duration_seconds: float = 60, now: float | None = None) -> CaptureStatus:
        """Stream originals immediately to disk, independently of passage end detection."""
        if not math.isfinite(duration_seconds) or duration_seconds <= 0:
            raise ValueError("duration_seconds must be positive and finite")
        with self._saved:
            self._ensure_open()
            if self._armed or self._active is not None or self._pending:
                raise RuntimeError("Zeitaufnahme nur bei beendeter, entschärfter Aufzeichnung.")
            self._discard_handoff()
            self._clear_pre_roll()
            self._armed = True
            self._single_shot = True
            self._error = None
            self._begin(self._clock(now), "timed")
            capture = self._active
            assert capture is not None
            capture.duration_seconds = float(duration_seconds)
            capture.capture_config.update(
                recording_mode="timed", duration_seconds=float(duration_seconds)
            )
            # Reserve the writer while acquisition supplies frames through the
            # bounded memory budget. The writer releases each image after saving.
            self._pending += 1
            self._jobs.put_nowait(capture)
            return self._status()

    def arm(
        self, now: float | None = None, *, single_shot: bool = False,
        buffer_following: bool = False, continue_previous: bool = False,
        overlap_save: bool = False,
    ) -> CaptureStatus:
        with self._lock:
            self._ensure_open()
            if self._active is not None and self._active.duration_seconds is not None:
                return self._status()
            self._armed = True
            self._single_shot = single_shot
            self._buffer_following = buffer_following
            self._overlap_save = overlap_save
            self._presence_candidate = None
            replay = continue_previous and self._handoff_start is not None
            self._presence_needs_clear = (
                single_shot
                and self.config.start_mode == "presence"
                and self.config.presence_confirm_seconds > 0
                and not replay
                and not self._picture_is_clear()
            )
            if self._presence_needs_clear:
                self._clear_pre_roll()
            self._reason = None
            self._error = None
            if replay:
                # The previous passage ended cleanly. Replay the original next frames
                # through the usual qualification, presence and memory checks.
                frames, self._pre_roll = self._pre_roll, deque()
                self._handoff_start = self._last_timestamp = self._clear_since = None
                while frames:
                    frame = frames.popleft()
                    self._release(frame)
                    if self._armed or self._handoff_start is not None:
                        self.ingest(frame.image, frame.timestamp, frame.frame_id, frame.measurement)
            else:
                self._discard_handoff()
            return self._status()

    def configure(self, config: CaptureConfig, *, preserve_handoff=False) -> CaptureStatus:
        """Apply next-capture settings only when no capture or write is pending."""
        with self._lock:
            self._ensure_open()
            if self._active is not None or self._pending:
                raise RuntimeError("configuration requires capture and writer to be idle")
            if config.writer_queue_depth != self.config.writer_queue_depth:
                raise ValueError("writer_queue_depth cannot change after construction")
            if not preserve_handoff or self._handoff_start is None:
                self._handoff_start = None
                self._clear_pre_roll()
            self._pre_roll_truncated = 0
            self._presence_candidate = None
            self.config = config
            self._reason = None
            return self._status()

    def ready_for_presence(self) -> bool:
        with self._lock:
            return self._armed and self._active is None and not self._presence_needs_clear

    def has_review_overlap_space(self) -> bool:
        with self._lock:
            if not self._bytes:
                return True
            fps = self.metadata.get("capture_fps")
            if not isinstance(fps, (int, float)) or not math.isfinite(fps) or fps <= 0:
                return False
            # Reserve the next clip's full pre-roll and half a second of frames
            # while the single writer finishes the preceding clip.
            seconds = self.config.pre_roll_seconds + self._OVERLAP_RESERVE_SECONDS
            reserve = math.ceil(fps * seconds) * self._last_frame_bytes
            return self._bytes + reserve <= int(self.config.max_memory_mb * 1024 * 1024)

    def review_result(self, target: Path) -> ClipSaveResult | None:
        with self._lock:
            return next(
                (clip for clip in reversed(self.completed_clips) if clip.review_target == target),
                None,
            )

    def disarm(self) -> CaptureStatus:
        with self._lock:
            self._armed = False
            self._overlap_save = False
            self._presence_candidate = None
            if self._active is not None:
                self._finish("manual_stop", self._last_timestamp or self._active.start)
            self._clear_pre_roll()
            self._handoff_start = None
            return self._status()

    def trigger(self, now: float | None = None) -> CaptureStatus:
        with self._lock:
            self._ensure_open()
            self._discard_handoff()
            self._armed = True
            stamp = self._clock(now)
            self._trim_pre_roll(stamp)
            self._begin(stamp, "manual" if self.config.start_mode == "manual" else "hardware")
            return self._status()

    def abort(self, reason="external_abort") -> CaptureStatus:
        """Stop an externally owned capture and preserve its aborted manifest."""
        with self._lock:
            self._armed = False
            self._overlap_save = False
            self._presence_candidate = None
            if self._active is not None:
                self._finish(reason, self._last_timestamp or self._active.start, aborted=True)
            self._clear_pre_roll()
            self._handoff_start = None
            return self._status()

    def _qualified_presence(self, stamp, measurement):
        """Require persistent, measurable geometry; never claim semantic part recognition."""
        if not self.config.presence_confirm_seconds:
            return measurement["present"]
        if self._presence_needs_clear:
            if self._picture_is_clear():
                self._presence_needs_clear = False
                self._clear_pre_roll()
                self._pre_roll_truncated = 0
            return False
        angle, confidence = measurement.get("angle_deg"), measurement.get("confidence")
        box, area = measurement.get("box"), measurement.get("area")
        if (
            not measurement["present"]
            or measurement.get("touching_border")
            or type(angle) not in (int, float)
            or type(confidence) not in (int, float)
            or confidence < 0.2
            or box is None
            or type(area) not in (int, float)
            or area <= 0
        ):
            self._presence_candidate = None
            return False
        sides = sorted(float(np.linalg.norm(np.subtract(box[i + 1], box[i]))) for i in (0, 1))
        geometry = (area, *sides)
        if min(geometry) <= 0:
            self._presence_candidate = None
            return False
        candidate = self._presence_candidate
        offset = (angle - candidate["angle"] + 90) % 180 - 90 if candidate else 0.0
        if candidate and (
            not 0 < stamp - candidate["last"] <= 0.05 + 1e-9
            or any(
                abs(value / reference - 1) > 0.25
                for value, reference in zip(geometry, candidate["geometry"], strict=True)
            )
            or max(candidate["high"], offset) - min(candidate["low"], offset) > 5.0 + 1e-9
        ):
            candidate = None
        if candidate is None:
            self._presence_candidate = {
                "start": stamp,
                "last": stamp,
                "count": 1,
                "angle": angle,
                "low": 0.0,
                "high": 0.0,
                "geometry": geometry,
            }
            return False
        candidate.update(
            last=stamp,
            count=candidate["count"] + 1,
            low=min(candidate["low"], offset),
            high=max(candidate["high"], offset),
        )
        return candidate["count"] >= 3 and stamp - candidate["start"] >= (
            self.config.presence_confirm_seconds - 1e-9
        )

    def _picture_is_clear(self):
        return (
            self._clear_since is not None
            and self._last_timestamp - self._clear_since >= self._CLEAR_SECONDS - 1e-9
        )

    def _next_part_entered(self, capture, stamp, measurement):
        center, box = measurement.get("center"), measurement.get("box")
        if not measurement["present"] or center is None or box is None:
            return False
        position = center[0]
        left, right = min(point[0] for point in box), max(point[0] for point in box)
        width = right - left
        if width <= 0:
            return False
        previous = capture.last_position
        capture.last_position = (stamp, position)
        if capture.entry_position is None:
            capture.entry_position = (position, width)
            return False
        entry, entry_width = capture.entry_position
        previous_stamp, previous_position = previous
        travel = previous_position - entry
        jump = position - previous_position
        # A part well downstream cannot reappear at its entry in one short tracking gap.
        return (
            0 < stamp - previous_stamp <= min(self.config.quiet_seconds, 0.15) + 1e-9
            and travel * jump < 0
            and abs(travel) >= 2 * entry_width
            and abs(jump) >= 2 * max(entry_width, width)
            and abs(position - entry) <= entry_width
        )

    def ingest(
        self,
        image: np.ndarray,
        timestamp: float,
        frame_id: int | str | None,
        detection: Any,
        triggered: bool = False,
        *,
        copy_image: bool = True,
    ) -> CaptureStatus:
        timestamp = float(timestamp)
        if not math.isfinite(timestamp):
            raise ValueError("timestamp must be finite")
        image = np.asarray(image)
        if image.ndim not in (2, 3) or image.size == 0 or image.dtype.hasobject:
            raise ValueError("image must be a nonempty numeric 2D or 3D array")
        measurement = _measurement(detection)
        motion = next(
            (
                measurement[name]
                for name in ("motion_fraction", "motion_ratio", "motion_score")
                if isinstance(measurement.get(name), (int, float))
            ),
            0.0,
        )
        moving = motion >= self.config.motion_threshold and motion > 0
        present = measurement["present"]
        with self._lock:
            self._ensure_open()
            if self._handoff_start is not None and (
                self._last_timestamp is None
                or not 0 < timestamp - self._last_timestamp <= self._CLEAR_SECONDS + 1e-9
                or self._last_shape != image.shape
            ):
                self._discard_handoff()
            if (
                present
                or self._last_timestamp is None
                or not 0 < timestamp - self._last_timestamp <= self._CLEAR_SECONDS + 1e-9
                or self._last_shape != image.shape
            ):
                self._clear_since = None
            if not present and self._clear_since is None:
                self._clear_since = timestamp
            if self._last_timestamp is not None and timestamp < self._last_timestamp:
                if self._active is not None:
                    self._finish("timestamp_reset", self._last_timestamp, aborted=True)
                self._clear_pre_roll()
                self._presence_candidate = None
            if self._last_shape is not None and image.shape != self._last_shape:
                if self._active is not None:
                    self._finish("image_shape_changed", timestamp, aborted=True)
                self._clear_pre_roll()
                self._presence_candidate = None
            self._last_timestamp = timestamp
            self._last_shape = image.shape
            self._last_frame_bytes = image.nbytes + self._FRAME_OVERHEAD
            if self._handoff_start is None:
                self._trim_pre_roll(timestamp)
            if not self._armed:
                self._buffer_handoff_frame(
                    image, timestamp, frame_id, measurement, copy_image=copy_image
                )
                return self._status()
            timed = self._active is not None and self._active.duration_seconds is not None
            if timed and timestamp >= self._active.start + self._active.duration_seconds:
                self._check_end(timestamp)
                return self._status()
            if not timed and triggered and self.config.start_mode == "hardware":
                self._begin(timestamp, "hardware")
            elif (
                not timed
                and self.config.start_mode == "motion"
                and moving
                and present
                and self._active is None
            ):
                self._begin(timestamp, "motion")
            elif (
                not timed
                and self.config.start_mode == "presence"
                and self._active is None
                and self._qualified_presence(timestamp, measurement)
            ):
                self._begin(timestamp, "presence")
            if self._active is not None:
                capture = self._active
                if (
                    capture.trigger_source == "presence"
                    and self.config.presence_confirm_seconds
                    and timestamp - capture.start < self.config.max_seconds
                    and self._next_part_entered(capture, timestamp, measurement)
                ):
                    self._finish("part_left", timestamp, entry_jump=True)
                    self._buffer_handoff_frame(
                        image, timestamp, frame_id, measurement, copy_image=copy_image
                    )
                    return self._status()
                if not self._append_frame(
                    image, timestamp, frame_id, measurement, active=True, copy_image=copy_image
                ):
                    self._active.dropped_frames += 1
                    self._dropped_frames += 1
                    if timed:
                        self._error = "Zeitaufnahme abgebrochen: Speicherpuffer voll."
                    self._finish("memory_limit", timestamp, aborted=True)
                    return self._status()
                capture.last_present = present
                if present:
                    capture.presence_seen = True
                    capture.absent_since = None
                elif capture.absent_since is None:
                    capture.absent_since = timestamp
                if moving:
                    capture.last_motion = timestamp
                    if present:
                        capture.motion_seen = True
                self._check_end(timestamp)
            elif self.config.pre_roll_seconds > 0:
                self._append_frame(
                    image, timestamp, frame_id, measurement, active=False, copy_image=copy_image
                )
            return self._status()

    def poll(self, now: float | None = None) -> CaptureStatus:
        with self._lock:
            stamp = self._clock(now)
            if self._active is not None:
                self._check_end(stamp)
            if (
                self._handoff_start is not None
                and stamp - self._handoff_start > self._HANDOFF_SECONDS
            ):
                self._discard_handoff()
            return self._status()

    def wait_until_saved(self, timeout: float | None = None) -> bool:
        """Wait for queued writes, intended for shutdown/tests, never acquisition."""
        with self._saved:
            return self._saved.wait_for(lambda: self._pending == 0, timeout)

    def close(self, wait: bool = True, timeout: float | None = 10.0) -> bool:
        with self._lock:
            if not self._closed:
                self._armed = False
                if self._active is not None:
                    self._finish("closed", self._last_timestamp or self._active.start)
                self._clear_pre_roll()
                self._closed = True
                self._closing.set()
        if wait:
            self._thread.join(timeout)
        return not self._thread.is_alive()

    shutdown = close

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("capture manager is closed")

    def _clock(self, now: float | None) -> float:
        if now is not None:
            return float(now)
        return time.perf_counter()

    def _begin(self, stamp: float, source: str) -> bool:
        if self._active is not None:
            return False
        if self._pending >= self.config.writer_queue_depth:
            self._rejected_triggers += 1
            self._reason = "writer_busy"
            return False
        self._active = _Capture(
            stamp,
            source,
            datetime.now(timezone.utc).isoformat(),
            dict(vars(self.config)),
            json.loads(json.dumps(self.metadata, default=_scalar, allow_nan=False)),
            frames=deque(self._pre_roll),
            pre_roll_truncated_frames=self._pre_roll_truncated,
            accepted_frames=len(self._pre_roll),
            review_target=self.review_target,
        )
        self._pre_roll.clear()
        self._pre_roll_truncated = 0
        self._reason = None
        if self._active.review_target is not None:
            self._pending += 1
            self._jobs.put_nowait(self._active)
        return True

    def _append_frame(
        self,
        image: np.ndarray,
        timestamp: float,
        frame_id: Any,
        measurement: dict[str, Any],
        *,
        active: bool,
        copy_image: bool = True,
    ) -> bool:
        required = image.nbytes + self._FRAME_OVERHEAD
        limit = int(self.config.max_memory_mb * 1024 * 1024)
        if not active:
            while self._pre_roll and self._bytes + required > limit:
                self._release(self._pre_roll.popleft())
                self._pre_roll_truncated += 1
        if self._bytes + required > limit:
            if not active:
                self._pre_roll_truncated += 1
            return False
        # A camera-owned frame is already separate from the recycled GenTL buffer.
        # Public callers retain the original copy semantics unless they transfer ownership.
        if copy_image or not image.flags.owndata or not image.flags.c_contiguous:
            snapshot = np.array(image, copy=True, order="C")
        else:
            snapshot = image
        snapshot.flags.writeable = False
        frame = _Frame(snapshot, timestamp, _scalar(frame_id), measurement, required)
        self._bytes += required
        self._frames += 1
        if active:
            assert self._active is not None
            self._active.frames.append(frame)
            self._active.accepted_frames += 1
            if self._active.duration_seconds is not None or self._active.review_target is not None:
                self._saved.notify_all()
        else:
            self._pre_roll.append(frame)
        return True

    def _release(self, frame: _Frame) -> None:
        self._bytes -= frame.memory_bytes
        self._frames -= 1

    def _clear_pre_roll(self) -> None:
        while self._pre_roll:
            self._release(self._pre_roll.popleft())

    def _discard_handoff(self):
        if self._handoff_start is not None:
            self._handoff_start = None
            self._clear_pre_roll()

    def _buffer_handoff_frame(self, image, timestamp, frame_id, measurement, *, copy_image=True):
        if self._handoff_start is None:
            return
        required = image.nbytes + self._FRAME_OVERHEAD
        if (
            timestamp - self._handoff_start > self._HANDOFF_SECONDS
            or self._bytes + required > int(self.config.max_memory_mb * 1024 * 1024)
        ):
            self._discard_handoff()
        else:
            self._append_frame(
                image, timestamp, frame_id, measurement, active=False, copy_image=copy_image
            )

    def _trim_pre_roll(self, now: float) -> None:
        cutoff = now - self.config.pre_roll_seconds
        while self._pre_roll and self._pre_roll[0].timestamp < cutoff:
            self._release(self._pre_roll.popleft())

    def _check_end(self, now: float) -> None:
        capture = self._active
        if capture is None:
            return
        if capture.duration_seconds is not None:
            if now - capture.start >= capture.duration_seconds:
                if capture.accepted_frames:
                    self._finish("duration_elapsed", capture.start + capture.duration_seconds)
                else:
                    self._error = "Zeitaufnahme abgebrochen: Keine Kamerabilder empfangen."
                    self._finish(
                        "no_frames", capture.start + capture.duration_seconds, aborted=True
                    )
        elif now - capture.start >= self.config.max_seconds:
            self._finish("max_duration", now)
        elif (
            self.config.start_mode == "presence"
            and capture.presence_seen
            and capture.absent_since is not None
            and now - capture.absent_since >= self.config.quiet_seconds
        ):
            self._finish("part_left", now)
        elif (
            self.config.start_mode != "presence"
            and not capture.motion_seen
            and now - capture.start >= self.config.wait_seconds
        ):
            self._finish("no_motion_timeout", now)
        elif (
            self.config.start_mode != "presence"
            and capture.motion_seen
            and not capture.last_present
            and capture.last_motion is not None
            and now - capture.last_motion >= self.config.quiet_seconds
        ):
            self._finish("part_left", now)

    def _finish(
        self, reason: str, stamp: float, *, aborted: bool = False, entry_jump: bool = False
    ) -> None:
        capture = self._active
        assert capture is not None
        capture.end = max(capture.start, stamp)
        capture.reason = reason
        capture.aborted = aborted
        self._active = None
        self._reason = reason
        if capture.review_target is not None:
            self.finished_review = (capture.review_target, reason, aborted)
        if self._single_shot:
            self._armed = False
            self._overlap_save = False
            if (
                self._buffer_following
                and reason == "part_left"
                and not aborted
                and (entry_jump or self._picture_is_clear())
            ):
                self._handoff_start = stamp
        if capture.duration_seconds is not None or capture.review_target is not None:
            self._saved.notify_all()
            return
        self._pending += 1
        # _begin reserves a queue slot, including the currently executing writer.
        self._jobs.put_nowait(capture)

    def _writer(self) -> None:
        while True:
            try:
                capture = self._jobs.get(timeout=0.05)
            except queue.Empty:
                if self._closing.is_set():
                    return
                continue
            path: Path | None = None
            error = None
            try:
                path = self._persist(capture)
            except Exception as exc:  # Surface filesystem errors to the camera worker.
                error = f"{type(exc).__name__}: {exc}"
                if capture.review_target is not None:
                    from .review_video import recover_pending

                    path = recover_pending(capture.review_target)
            with self._saved:
                if error is not None and self._active is capture:
                    # A streaming writer can fail while acquisition is active.
                    self._armed = False
                    self._finish("write_error", self._last_timestamp or capture.start, aborted=True)
                if path is not None:
                    self.last_clip_path = path
                if error is not None:
                    self._error = error
                self.completed_clips.append(
                    ClipSaveResult(
                        path,
                        capture.reason,
                        capture.accepted_frames,
                        capture.dropped_frames,
                        error,
                        capture.review_target,
                    )
                )
                for frame in capture.frames:
                    self._release(frame)
                if capture.frames:
                    del frame
                capture.frames.clear()
                self._pending -= 1
                self._saved.notify_all()
            self._jobs.task_done()

    def _persist(self, capture: _Capture) -> Path:
        if capture.review_target is not None:
            from .review_video import persist_video

            return persist_video(self, capture)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        utc_stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
        name = f"session_{utc_stamp}_{uuid.uuid4().hex[:8]}"
        temporary = self.output_dir / ("." + name + ".tmp")
        final = self.output_dir / name
        temporary.mkdir()
        frames_dir = temporary / "frames"
        frames_dir.mkdir()
        rows = []
        frame_id_gaps = 0
        previous_id = None

        def save_frame(index, frame):
            nonlocal frame_id_gaps, previous_id
            filename = f"frames/{index:06d}.npy"
            with (temporary / filename).open("wb") as stream:
                np.save(stream, frame.image, allow_pickle=False)
            rows.append(
                {
                    "file": filename,
                    "timestamp": frame.timestamp,
                    "frame_id": frame.frame_id,
                    "measurement": frame.measurement,
                }
            )
            if isinstance(frame.frame_id, int) and not isinstance(frame.frame_id, bool):
                if previous_id is not None and frame.frame_id > previous_id + 1:
                    frame_id_gaps += frame.frame_id - previous_id - 1
                previous_id = frame.frame_id
            capture.written_frames += 1

        if capture.duration_seconds is None:
            for index, frame in enumerate(capture.frames):
                save_frame(index, frame)
        else:
            while True:
                with self._saved:
                    self._saved.wait_for(lambda: capture.frames or capture.end is not None)
                    if not capture.frames:
                        break
                    frame = capture.frames.popleft()
                try:
                    save_frame(len(rows), frame)
                finally:
                    with self._saved:
                        self._release(frame)
                del frame
        manifest = {
            "schema_version": 1,
            "created_utc": capture.created_utc,
            "timebase": "monotonic_seconds",
            "trigger_timestamp": capture.start,
            "trigger_source": capture.trigger_source,
            "end_timestamp": capture.end,
            "stop_reason": capture.reason,
            "aborted": capture.aborted,
            "motion_seen": capture.motion_seen,
            "frame_count": len(rows),
            "missing_angle_frames": sum(
                row["measurement"].get("angle_deg") is None for row in rows
            ),
            "dropped_frames": capture.dropped_frames,
            "frame_id_gaps": frame_id_gaps,
            "pre_roll_truncated_frames": capture.pre_roll_truncated_frames,
            "capture_config": capture.capture_config,
            "metadata": capture.metadata,
            "frames": rows,
        }
        with (temporary / "manifest.json").open("w", encoding="utf-8") as stream:
            json.dump(manifest, stream, indent=2, allow_nan=False)
            stream.write("\n")
        _write_csv(temporary / "measurements.csv", rows)
        # Windows can briefly lock a just-written directory (e.g. while scanning
        # its files). Retry only permission/sharing failures, on the writer thread.
        for attempt in range(5):
            try:
                os.replace(temporary, final)
                break
            except PermissionError:
                if attempt == 4:
                    raise
                time.sleep(0.05)
        return final


_CSV_FIELDS = (
    "timestamp",
    "relative_seconds",
    "frame_id",
    "present",
    "angle_deg",
    "axis_deg",
    "confidence",
    "area",
    "motion_fraction",
    "touching_border",
    "exit_guarded",
    "processing_ms",
)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    start = rows[0]["timestamp"] if rows else 0
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=_CSV_FIELDS)
        writer.writeheader()
        for row in rows:
            measurement = row.get("measurement", {})
            output = {name: measurement.get(name) for name in _CSV_FIELDS}
            output.update(
                timestamp=row["timestamp"],
                relative_seconds=row["timestamp"] - start,
                frame_id=row.get("frame_id"),
            )
            writer.writerow(output)


def load_clip(path: str | Path) -> Clip:
    """Load legacy originals or lazy compact video; preserve original measurement coordinates."""
    source = Path(path)
    directory = source.parent if source.name == "manifest.json" else source
    directory = directory.resolve()
    with (directory / "manifest.json").open(encoding="utf-8") as stream:
        manifest = json.load(stream)
    if manifest.get("schema_version") not in (1, 2):
        raise ValueError("unsupported clip schema version")
    frames, timestamps, frame_ids, measurements = [], [], [], []
    if manifest["schema_version"] == 2:
        from .review_video import VideoFrames

        frames = VideoFrames(directory, manifest)
    for row in manifest.get("frames", []):
        if manifest["schema_version"] == 1:
            frame_path = (directory / row["file"]).resolve()
            if not frame_path.is_relative_to(directory):
                raise ValueError("clip frame path escapes session directory")
            frames.append(np.load(frame_path, mmap_mode="r", allow_pickle=False))
        timestamps.append(float(row["timestamp"]))
        frame_ids.append(row.get("frame_id"))
        measurements.append(row.get("measurement", {}))
    if len(timestamps) != manifest.get("frame_count"):
        raise ValueError("clip frame count does not match manifest")
    return Clip(directory, frames, timestamps, frame_ids, measurements, manifest)
