"""Worker-owned external trials and a bounded, thread-safe telemetry mailbox."""

from __future__ import annotations

import copy
import json
import threading
import time
from collections import deque
from itertools import islice
from pathlib import Path

from .local_api_runtime import ApiError
from .recording import CaptureConfig, _measurement

TERMINAL = {"completed", "failed", "aborted"}


class ApiCapture:
    def __init__(self, worker, capacity=8192):
        self.worker = worker
        self.lock = threading.RLock()
        self.trials = {}
        self.active_id = None
        self.finalizing_id = None
        self.samples = deque(maxlen=capacity)
        self.sequence = 0
        self.lease = None
        self.token = None
        self.started = 0.0
        self.seen_result = None
        self.cancel_reason = None
        self.previous_config = None

    def busy(self):
        with self.lock:
            return self.active_id is not None or self.finalizing_id is not None

    def create(self, request, lease, token):
        with self.lock:
            lease.require(token)
            if getattr(self.worker, "camera_settings_updating", False):
                raise ApiError(
                    409, "Kameraeinstellungen werden angewendet; Versuch später starten."
                )
            trial_id = request["trial_id"]
            if trial_id in self.trials:
                raise ApiError(409, "Versuchskennung wurde bereits verwendet.")
            if self.active_id:
                raise ApiError(409, "Ein Versuch läuft bereits.")
            if request.get("storage_profile") == "review_video_v1":
                from .review_video import validate_target

                try:
                    target = validate_target(
                        request.get("output_directory") or "", request["run_id"], trial_id
                    )
                    request = {**request, "output_directory": str(target)}
                except (OSError, ValueError) as exc:
                    raise ApiError(422, str(exc)) from exc
            elif request.get("output_directory") is not None:
                raise ApiError(422, "Aufnahmeziel benötigt das Profil review_video_v1.")
            epoch = getattr(self.worker, "measurement_epoch", 0)
            overlap_config = None
            if request.get("overlap_save"):
                overlap_config = CaptureConfig(**request["capture_config"])
                if (
                    request.get("storage_profile") != "review_video_v1"
                    or overlap_config.start_mode != "presence"
                    or not overlap_config.presence_confirm_seconds
                    or request.get("buffer_following")
                    or request.get("previous_trial_id")
                ):
                    raise ApiError(422, "Paralleles Speichern benötigt bestätigten Bauteilstart.")
            if self.finalizing_id:
                previous = self.trials[self.finalizing_id]
                parameters = request["context"].get("parameters")
                if not (
                    overlap_config is not None
                    and previous.get("successor_available")
                    and previous["run_id"] == request["run_id"]
                    and previous["measurement_epoch"] == epoch
                    and self.token == token
                    and isinstance(parameters, dict)
                    and parameters == previous["context"].get("parameters")
                    and overlap_config == CaptureConfig(**previous["capture_config"])
                ):
                    raise ApiError(409, "Speicherung des vorherigen Versuchs läuft noch.")
            if request.get("buffer_following") or request.get("previous_trial_id"):
                config = CaptureConfig(**request["capture_config"])
                if (
                    request.get("storage_profile") != "review_video_v1"
                    or config.start_mode != "presence"
                    or not config.presence_confirm_seconds
                ):
                    raise ApiError(
                        422, "Folgepuffer benötigt bestätigten Bauteilstart und Prüfvideo."
                    )
                previous = self.trials.get(next(reversed(self.trials), None))
                parameters = request["context"].get("parameters")
                request = {
                    **request,
                    "continue_previous": bool(
                        previous
                        and previous["trial_id"] == request.get("previous_trial_id")
                        and previous["run_id"] == request["run_id"]
                        and previous["status"] == "completed"
                        and previous.get("buffer_following")
                        and previous["measurement_epoch"] == epoch
                        and self.token == token
                        and isinstance(parameters, dict)
                        and parameters == previous["context"].get("parameters")
                        and config == CaptureConfig(**previous["capture_config"])
                    ),
                }
            record = {
                **request,
                "status": "pending",
                "error": None,
                "clip_path": None,
                "measurement_epoch": epoch,
            }
            self.trials[trial_id] = record
            if len(self.trials) > 256:
                self.trials.pop(next(iter(self.trials)))
            self.active_id = trial_id
            self.lease, self.token = lease, token
            self.cancel_reason = None
            if not self.worker.command("api_start", request):
                record.update(status="failed", error="Worker-Warteschlange voll")
                self.active_id = None
            return copy.deepcopy(record)

    def get(self, trial_id):
        with self.lock:
            if trial_id not in self.trials:
                raise ApiError(404, "Versuch nicht gefunden.")
            result = copy.deepcopy(self.trials[trial_id])
        if (
            result["status"] in TERMINAL
            and not result["clip_path"]
            and (result.get("storage_profile") == "review_video_v1")
        ):
            from .review_video import recover_pending

            recovered = recover_pending(result["output_directory"])
            if recovered:
                result["clip_path"] = str(recovered)
        if result["status"] in TERMINAL and result["clip_path"]:
            # Completed folders are published atomically by the existing writer.
            from .review_video import finalize_pending

            path = finalize_pending(result["clip_path"])
            result["clip_path"] = str(path)
            with self.lock:
                self.trials[trial_id]["clip_path"] = str(path)

            manifest = json.loads((Path(path) / "manifest.json").read_text("utf-8"))
            result["manifest"] = manifest
            result["measurements"] = [
                {
                    "timestamp": row["timestamp"],
                    "frame_id": row["frame_id"],
                    "trial_id": trial_id,
                    "valid": row["measurement"].get("angle_deg") is not None,
                    **row["measurement"],
                }
                for row in manifest["frames"]
            ]
        return result

    def measurements(self, after, limit):
        return self._read_measurements(after, limit, history=False)

    def history_measurements(self, after, limit=2048):
        """Private GUI reader, including the exact per-frame processing epoch."""
        return self._read_measurements(after, limit, history=True)

    def _read_measurements(self, after, limit, *, history):
        with self.lock:
            first = self.samples[0]["sequence"] if self.samples else self.sequence + 1
            start = max(0, after - first + 1)
            # Cursor sequences are contiguous. Bound copying while holding the
            # telemetry lock so slow GUI catch-up never copies the whole buffer.
            rows = [copy.deepcopy(s) for s in islice(self.samples, start, start + limit)]
            for row in rows:
                epoch = row.pop("_history_epoch", 0)
                if history:
                    row["epoch"] = epoch
            return {
                "measurements": rows,
                "next_cursor": rows[-1]["sequence"] if rows else after,
                "overflow": after < first - 1,
                "oldest_cursor": first,
                "latest_cursor": self.sequence,
            }

    def start(self, capture, request):
        with self.lock:
            if not self.active_id or request["trial_id"] != self.active_id:
                return
            record = self.trials[self.active_id]
            try:
                self.lease.require(self.token)
                if self.cancel_reason:
                    raise ApiError(409, self.cancel_reason)
                status = capture.status
                overlap = (
                    request.get("overlap_save")
                    and self.finalizing_id is not None
                    and status.state == "saving"
                    and status.writer_pending < capture.config.writer_queue_depth
                )
                if not overlap and (status.state != "idle" or status.writer_pending):
                    raise ApiError(
                        409, "Manuelle Aufnahme zuerst entschärfen und Speicherung abwarten."
                    )
                self.started = time.monotonic()
                self.seen_result = capture.completed_clips[-1] if capture.completed_clips else None
                if request.get("capture_config") and not overlap:
                    if (
                        self.previous_config is None
                        and (
                            request.get("start_mode") is not None
                            or request.get("presence_confirm_seconds") is not None
                        )
                    ):
                        self.previous_config = capture.config
                    capture.configure(
                        CaptureConfig(**request["capture_config"]),
                        preserve_handoff=request.get("continue_previous", False),
                    )
                    self.worker.capture_config = capture.config
                record["capture_config"] = dict(vars(capture.config))
                if request.get("storage_profile") == "review_video_v1":
                    capture.review_target = Path(request["output_directory"])
                capture.arm(
                    single_shot=True,
                    buffer_following=request.get("buffer_following", False),
                    continue_previous=request.get("continue_previous", False),
                    overlap_save=request.get("overlap_save", False),
                )
                record.update(status="armed", start_mode=capture.config.start_mode)
                if request.get("overlap_save"):
                    record["ready_for_pulse"] = capture.ready_for_presence()
            except Exception as exc:
                record.update(status="failed", error=str(exc))
                self.active_id = None
                capture.review_target = None

    def metadata(self):
        with self.lock:
            if not self.active_id:
                return {}
            record = self.trials[self.active_id]
            return {key: copy.deepcopy(record[key]) for key in ("run_id", "trial_id", "context")}

    def cancel(self, reason="external_abort"):
        with self.lock:
            if self.active_id:
                self.cancel_reason = reason

    def abort_trial(self, trial_id):
        with self.lock:
            if self.active_id == trial_id:
                self.cancel_reason = "external_abort"
            elif self.finalizing_id == trial_id:
                self.trials[trial_id].update(
                    cancel_reason="external_abort", successor_available=False
                )
            else:
                return False
            return True

    def trigger(self, capture):
        with self.lock:
            if not self.active_id or self.cancel_reason:
                return
            self.lease.require(self.token)
            if capture.config.start_mode != "manual" or capture.status.state != "armed":
                raise ApiError(409, "Manueller Trigger nur im scharfen manuellen Modus möglich.")
            capture.trigger()

    def tick(self, capture, frame=None, detection=None):
        """Called every acquisition iteration, including read timeouts."""
        with self.lock:
            if frame is not None:
                self.sequence += 1
                measurement = _measurement(detection)
                self.samples.append(
                    {
                        "sequence": self.sequence,
                        "timestamp": frame.timestamp,
                        "frame_id": frame.frame_id,
                        "trial_id": self.active_id,
                        "valid": measurement["angle_deg"] is not None,
                        "capture_state": capture.status.state,
                        "_history_epoch": getattr(self.worker, "measurement_epoch", 0),
                        **measurement,
                    }
                )
            if self.finalizing_id:
                record = self.trials[self.finalizing_id]
                completed = capture.review_result(Path(record["output_directory"]))
                if completed is not None:
                    self.complete(record, completed, record.get("cancel_reason"))
                    self.finalizing_id = None
            if self.active_id:
                self.tick_active(capture)
            if self.active_id is None and self.finalizing_id is None:
                if self.previous_config is not None and not capture.status.writer_pending:
                    capture.configure(self.previous_config, preserve_handoff=True)
                    self.worker.capture_config = self.previous_config
                    self.previous_config = None
                capture.review_target = None

    def tick_active(self, capture):
        record = self.trials[self.active_id]
        if record["status"] == "pending":
            return
        try:
            self.lease.require(self.token)
        except ApiError:
            self.cancel_reason = "session_expired"
        if time.monotonic() - self.started > record["timeout_seconds"]:
            self.cancel_reason = "trial_timeout"
        if self.cancel_reason:
            capture.abort(self.cancel_reason)
        status = capture.status
        state = status.state
        if state in {"waiting", "moving", "saving"}:
            record["status"] = "saving" if state == "saving" else "recording"
        target = capture.review_target
        if target is not None:
            completed = capture.review_result(target)
        else:
            completed = capture.completed_clips[-1] if capture.completed_clips else None
            if completed is self.seen_result or status.writer_pending:
                completed = None
        finished = capture.finished_review
        if completed is not None:
            self.complete(record, completed, self.cancel_reason)
            self.active_id = None
        elif self.cancel_reason and (
            state == "idle"
            or (
                target is not None and state == "saving" and (not finished or finished[0] != target)
            )
        ):
            record.update(status="aborted", error=self.cancel_reason)
            self.active_id = None
        elif record.get("overlap_save"):
            record["ready_for_pulse"] = capture.ready_for_presence()
            if (
                state == "saving"
                and not self.cancel_reason
                and self.finalizing_id is None
                and capture.config.writer_queue_depth > 1
                and finished == (target, "part_left", False)
                and capture.has_review_overlap_space()
            ):
                record["successor_available"] = True
                self.finalizing_id, self.active_id = self.active_id, None

    @staticmethod
    def complete(record, completed, cancel_reason):
        status = "completed"
        if cancel_reason:
            status = "aborted"
        elif completed.error or completed.reason != "part_left":
            status = "failed"
        record.update(
            status=status,
            error=cancel_reason or completed.error,
            stop_reason=completed.reason,
            clip_path=str(completed.path) if completed.path else None,
            successor_available=False,
        )

    def shutdown(self, reason):
        with self.lock:
            if self.active_id:
                self.trials[self.active_id].update(status="aborted", error=reason)
                self.active_id = None
            if self.finalizing_id:
                self.trials[self.finalizing_id].update(
                    status="aborted", error=reason, successor_available=False
                )
                self.finalizing_id = None
