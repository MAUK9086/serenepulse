from __future__ import annotations

import asyncio
import base64
import json
import multiprocessing as mp
import queue
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from scipy import signal as sp_signal

from main import (
    APP_DIR,
    BACKEND_MODE,
    CALIBRATION_SEC,
    DIAGNOSTICS_DIR,
    FINAL_WINDOW_SNR_DB_THRESHOLD,
    INITIAL_PREP_SEC,
    LIVE_SEC,
    METRIC_MIN_IBI_COUNT,
    PAPER_WINDOW_SEC,
    POSITIONING_SEC,
    ROLLING_WINDOW_SEC,
    SESSION_TOTAL_SEC,
    STATIC_DIR,
    TARGET_FPS,
    FaceMeshTracker,
    PhysiologyEngine,
    SessionManager,
    SessionState,
    SignalPipeline,
)

# Override backend label for this entrypoint.
BACKEND_MODE = "multiprocessing"


def _safe_put_latest(out_q: mp.Queue, item: Any) -> None:
    try:
        out_q.put_nowait(item)
        return
    except queue.Full:
        pass

    try:
        _ = out_q.get_nowait()
    except queue.Empty:
        pass

    try:
        out_q.put_nowait(item)
    except queue.Full:
        pass


def _producer_process(
    frame_q: mp.Queue,
    start_event: mp.Event,
    stop_event: mp.Event,
    device_id: int,
    target_fps: float,
) -> None:
    start_event.wait()

    cap = cv2.VideoCapture(device_id)
    if not cap.isOpened():
        stop_event.set()
        return

    cap.set(cv2.CAP_PROP_FPS, float(target_fps))
    period = 1.0 / max(1.0, float(target_fps))

    try:
        while not stop_event.is_set():
            loop_t0 = time.perf_counter()
            ok, frame = cap.read()
            if not ok:
                time.sleep(0.005)
                continue

            _safe_put_latest(frame_q, frame)

            elapsed = time.perf_counter() - loop_t0
            wait = period - elapsed
            if wait > 0:
                time.sleep(wait)
    finally:
        cap.release()


def _consumer_process(
    frame_q: mp.Queue,
    ui_q: mp.Queue,
    shared_roi_samples: Any,
    shared_quality: Any,
    start_event: mp.Event,
    stop_event: mp.Event,
    start_epoch: float,
) -> None:
    start_event.wait()

    tracker = FaceMeshTracker()
    pipeline = SignalPipeline()

    max_samples = int(round(SESSION_TOTAL_SEC * TARGET_FPS * 1.2))
    max_quality = int(round((SESSION_TOTAL_SEC + INITIAL_PREP_SEC) * TARGET_FPS * 1.2))

    try:
        while not stop_event.is_set():
            try:
                frame = frame_q.get(timeout=0.2)
            except queue.Empty:
                continue

            elapsed_total = max(0.0, time.time() - start_epoch)
            if elapsed_total < INITIAL_PREP_SEC:
                state = SessionState.PREPARE
                elapsed = 0.0
                prep_remaining = max(0.0, INITIAL_PREP_SEC - elapsed_total)
            else:
                elapsed = elapsed_total - INITIAL_PREP_SEC
                state = SessionManager.state_for_elapsed(elapsed)
                prep_remaining = 0.0

            landmarks = tracker.detect(frame)
            face_status = SessionManager.analyze_face_position(frame, landmarks)
            roi_coverage = 0.0

            if landmarks is not None and state in (SessionState.CALIBRATION, SessionState.LIVE):
                masks = pipeline.roi_masks(frame.shape, landmarks)
                roi_means = np.vstack([pipeline.roi_mean_rgb(frame, m) for m in masks])
                total_pixels = float(frame.shape[0] * frame.shape[1])
                roi_coverage = float(sum(np.count_nonzero(m) for m in masks) / max(total_pixels, 1.0))

                if not np.isnan(roi_means).any():
                    shared_roi_samples.append(
                        {
                            "t": float(elapsed),
                            "roi": roi_means.astype(np.float64).tolist(),
                        }
                    )
                    while len(shared_roi_samples) > max_samples:
                        shared_roi_samples.pop(0)

            shared_quality.append(
                {
                    "face_detected": 1.0 if landmarks is not None else 0.0,
                    "face_centered": 1.0 if face_status.centered else 0.0,
                    "eye_distance_px": float(face_status.eye_distance_px),
                    "roi_coverage": roi_coverage,
                }
            )
            while len(shared_quality) > max_quality:
                shared_quality.pop(0)

            payload: dict[str, Any] = {
                "type": "frame_update",
                "backend_mode": BACKEND_MODE,
                "state": state.value,
                "elapsed_sec": float(elapsed),
                "prep_seconds_remaining": float(prep_remaining),
                "progress": min(1.0, float(elapsed) / SESSION_TOTAL_SEC),
                "position_prompt": face_status.prompt,
                "eye_distance_px": float(face_status.eye_distance_px),
                "face_centered": bool(face_status.centered),
            }

            if state == SessionState.PREPARE:
                payload["position_prompt"] = f"Get ready and align your face ({prep_remaining:.1f}s)"

            ok, encoded = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
            if ok:
                payload["frame_jpeg"] = encoded.tobytes()

            _safe_put_latest(ui_q, payload)

            if state == SessionState.COMPLETE:
                stop_event.set()
                break
    finally:
        tracker.close()


class MultiprocessAnalyst:
    def __init__(self) -> None:
        self.pipeline = SignalPipeline()
        self.engine = PhysiologyEngine()
        self.session = SessionManager()

    @staticmethod
    def _safe_fs(times: list[float]) -> float:
        return SessionManager._estimate_effective_fs(times, default_fs=TARGET_FPS)

    @staticmethod
    def _nan_or(value: float, default: float = float("nan")) -> float:
        return float(value) if np.isfinite(value) else float(default)

    def _compute_live_lightweight(self, records: list[dict[str, Any]], fs: float) -> dict[str, Any]:
        if len(records) < max(30, int(round(6.0 * fs))):
            return {
                "heart_rate_bpm": float("nan"),
                "sdnn": float("nan"),
                "rmssd": float("nan"),
                "sdnn_ms": float("nan"),
                "rmssd_ms": float("nan"),
                "lf_hf_ratio": float("nan"),
                "baevsky_stress_index": float("nan"),
                "heart_coherence": float("nan"),
                "fft_bpm": float("nan"),
                "peak_bpm": float("nan"),
                "bpm_relative_difference": float("inf"),
                "confidence_label": "Low",
                "confidence_reason": "Warming up lightweight live estimator",
                "signal_quality_score": 0.0,
                "beat_stability_score": float("nan"),
                "snr_db": float("nan"),
                "spectral_peak_ratio": float("nan"),
                "ica_component_index": 1,
                "metrics_ready": False,
                "ibi_count": 0,
                "peak_count": 0,
                "rejected_peak_count": 0,
                "window_count": 0,
                "pulse_window": [],
                "metric_status": "warming_up",
                "metric_message": f"Collecting stable signal: {len(records)} samples",
            }

        roi = np.asarray([r["roi"] for r in records], dtype=np.float64)  # [N, 3, 3]
        # Lightweight live estimator: mean green-channel across ROIs.
        pulse = np.mean(roi[:, :, 1], axis=1)
        pulse = sp_signal.detrend(pulse, type="constant")

        try:
            b, a = sp_signal.butter(2, [0.75 / (0.5 * fs), 2.5 / (0.5 * fs)], btype="bandpass")
            pulse = sp_signal.filtfilt(b, a, pulse, padlen=min(12, max(1, pulse.size - 1)))
        except Exception:
            pass

        pulse_norm = self.pipeline.normalize_unit(pulse)
        candidate_peaks = self.engine.peak_indices(pulse_norm, fs)
        peaks = self.engine.sanitize_peaks(candidate_peaks, fs)
        ibi_sec = self.engine.ibi_seconds_from_peaks(peaks, fs)

        bpm_peak = self.engine.bpm(ibi_sec)
        bpm_fft = self.engine.fft_bpm(pulse_norm, fs)
        rel_diff = float(abs(bpm_fft - bpm_peak) / max(bpm_fft, bpm_peak, 1e-8)) if np.isfinite(bpm_fft) and np.isfinite(bpm_peak) else float("inf")

        snr_db = self.pipeline.estimate_snr_db(pulse_norm, fs)
        peak_ratio = self.pipeline.spectral_peak_ratio(pulse_norm, fs)
        beat_stability = self.engine.beat_stability_score(ibi_sec)
        quality, conf_label, conf_reason = self.session._confidence_from_scores(rel_diff, snr_db, beat_stability, peak_ratio)

        return {
            "heart_rate_bpm": bpm_peak,
            "sdnn": self.engine.sdnn(ibi_sec),
            "rmssd": self.engine.rmssd(ibi_sec),
            "sdnn_ms": self.engine.sdnn_ms(ibi_sec),
            "rmssd_ms": self.engine.rmssd_ms(ibi_sec),
            "lf_hf_ratio": self.engine.lf_hf_ratio(ibi_sec),
            "baevsky_stress_index": self.engine.bsi(ibi_sec),
            "heart_coherence": self.engine.heart_coherence(ibi_sec),
            "fft_bpm": bpm_fft,
            "peak_bpm": bpm_peak,
            "bpm_relative_difference": rel_diff,
            "confidence_label": conf_label,
            "confidence_reason": conf_reason,
            "signal_quality_score": quality,
            "beat_stability_score": beat_stability,
            "snr_db": snr_db,
            "spectral_peak_ratio": peak_ratio,
            "ica_component_index": 1,
            "metrics_ready": int(ibi_sec.size) >= METRIC_MIN_IBI_COUNT,
            "ibi_count": int(ibi_sec.size),
            "peak_count": int(peaks.size),
            "rejected_peak_count": int(max(0, candidate_peaks.size - peaks.size)),
            "window_count": 1,
            "pulse_window": pulse_norm[-int(3 * fs):].tolist(),
            "metric_status": "estimated",
            "metric_message": "Estimated live metrics (lightweight Green-channel path).",
        }

    def _compute_final_validated_report(self, records: list[dict[str, Any]]) -> dict[str, Any]:
        """Full-complexity final report with paper-style 10-second median aggregation.

        This path preserves:
        - 6th-order Butterworth bandpass (0.65-4.0 Hz)
        - Winsorization (0.05, 0.05) + z-score normalization
        - FastICA with forced second component
        - Non-overlapping 10-second windowing with median aggregation
        """
        if not records:
            raise ValueError("No samples available for final validated report")

        sample_times = [float(r["t"]) for r in records]
        roi = np.asarray([r["roi"] for r in records], dtype=np.float64)
        if roi.ndim != 3 or roi.shape[1:] != (3, 3):
            raise ValueError("Invalid ROI sample shape for final report")

        grgb = np.vstack([self.pipeline.compute_grgb(x) for x in roi])
        fs = self._safe_fs(sample_times)

        final = self.session._compute_paper_batch_metrics(
            grgb,
            fs=fs,
            force_second_component=True,
        )
        # Keep a full-session waveform for frontend chart compatibility.
        full_single = self.session._compute_single_window(grgb, fs, force_second_component=True)

        final_conf_score, final_rel_diff, final_conf_label = self.engine.bpm_agreement_score(
            float(final.get("peak_bpm", float("nan"))),
            float(final.get("fft_bpm", float("nan"))),
        )

        final.update(
            {
                "window_mode": "paper_non_overlapping_10s",
                "window_duration_sec": PAPER_WINDOW_SEC,
                "snr_discard_threshold_db": FINAL_WINDOW_SNR_DB_THRESHOLD,
                "accepted_window_count": int(final.get("window_count", 0)),
                "discarded_window_count": 0,
                "metrics_ready": True,
                "metric_scope": "final_validated",
                "metric_message": "Final validated metrics computed with paper-style non-overlapping 10s windows.",
                "pulse_full": np.asarray(full_single.get("pulse", []), dtype=np.float64).tolist(),
                "final_confidence_score": final_conf_score,
                "final_confidence_label": final_conf_label,
                "final_bpm_agreement_relative_diff": final_rel_diff,
                "confidence_label": final_conf_label,
                "confidence_reason": (
                    f"Final FFT vs peak BPM agreement score={final_conf_score:.2f}, "
                    f"relative_diff={final_rel_diff:.3f}"
                ),
            }
        )
        return final


def _analyst_process(
    metrics_q: mp.Queue,
    shared_roi_samples: Any,
    shared_quality: Any,
    start_event: mp.Event,
    stop_event: mp.Event,
    start_epoch: float,
) -> None:
    start_event.wait()
    analyst = MultiprocessAnalyst()

    last_emit = -1.0

    while not stop_event.is_set():
        elapsed_total = max(0.0, time.time() - start_epoch)
        elapsed = max(0.0, elapsed_total - INITIAL_PREP_SEC)

        if elapsed_total >= INITIAL_PREP_SEC and elapsed < SESSION_TOTAL_SEC and (elapsed - last_emit) >= 1.0:
            snapshot = list(shared_roi_samples)
            window_start = max(0.0, elapsed - ROLLING_WINDOW_SEC)
            recent = [r for r in snapshot if float(r["t"]) >= window_start]
            fs_live = analyst._safe_fs([float(r["t"]) for r in recent]) if recent else TARGET_FPS

            metrics = analyst._compute_live_lightweight(recent, fs=fs_live)
            metrics["type"] = "metrics_update"
            metrics["backend_mode"] = BACKEND_MODE
            metrics["metric_scope"] = "live_estimate"
            metrics["metric_stage"] = "stabilizing"
            metrics["effective_fs"] = fs_live
            metrics["sample_count"] = len(recent)
            _safe_put_latest(metrics_q, metrics)
            last_emit = elapsed

        if elapsed >= SESSION_TOTAL_SEC:
            _safe_put_latest(
                metrics_q,
                {
                    "type": "validation_status",
                    "backend_mode": BACKEND_MODE,
                    "state": "VALIDATING",
                    "position_prompt": "Validating Final Report...",
                },
            )

            all_records = list(shared_roi_samples)
            try:
                final_metrics = analyst._compute_final_validated_report(all_records)
                final_metrics["metric_status"] = "ok"
            except Exception as exc:
                final_metrics = {
                    "metric_status": "error",
                    "metric_message": f"Final metric computation failed: {exc}",
                    "metrics_ready": False,
                }

            quality_rows = list(shared_quality)
            if quality_rows:
                face_valid_ratio = float(np.mean([r["face_detected"] for r in quality_rows]))
                centered_ratio = float(np.mean([r["face_centered"] for r in quality_rows]))
                avg_eye_distance = float(np.mean([r["eye_distance_px"] for r in quality_rows]))
                avg_roi_coverage = float(np.mean([r["roi_coverage"] for r in quality_rows]))
            else:
                face_valid_ratio = 0.0
                centered_ratio = 0.0
                avg_eye_distance = 0.0
                avg_roi_coverage = 0.0

            diagnostics_payload = {
                "timestamp": datetime.now().isoformat(),
                "session_seconds": SESSION_TOTAL_SEC,
                "samples_collected": len(all_records),
                "face_valid_ratio": face_valid_ratio,
                "face_centered_ratio": centered_ratio,
                "avg_eye_distance_px": avg_eye_distance,
                "avg_roi_coverage": avg_roi_coverage,
                "final_metrics": final_metrics,
            }
            DIAGNOSTICS_DIR.mkdir(parents=True, exist_ok=True)
            run_name = datetime.now().strftime("diag_%Y%m%d_%H%M%S_%f")
            path = DIAGNOSTICS_DIR / f"{run_name}.json"
            with path.open("w", encoding="utf-8") as handle:
                json.dump(diagnostics_payload, handle, indent=2)
            final_metrics["diagnostics_path"] = str(path)

            _safe_put_latest(
                metrics_q,
                {
                    "type": "summary_report",
                    "backend_mode": BACKEND_MODE,
                    "state": SessionState.COMPLETE.value,
                    "session_seconds": SESSION_TOTAL_SEC,
                    "final_metrics": final_metrics,
                },
            )
            try:
                print("Final validated report (multiprocessing):")
                print(json.dumps(final_metrics, indent=2))
            except Exception:
                pass
            stop_event.set()
            break

        time.sleep(0.05)


class MultiprocessingSessionServer:
    def __init__(self) -> None:
        self.ctx = mp.get_context("spawn")

    async def run(self, websocket: WebSocket, force_second_component: bool = False) -> None:
        _ = force_second_component  # final path always forces second component by design.
        await websocket.accept()

        manager = self.ctx.Manager()
        shared_roi_samples = manager.list()
        shared_quality = manager.list()

        frame_q: mp.Queue = self.ctx.Queue(maxsize=10)
        ui_q: mp.Queue = self.ctx.Queue(maxsize=10)
        metrics_q: mp.Queue = self.ctx.Queue(maxsize=20)
        start_event = self.ctx.Event()
        stop_event = self.ctx.Event()

        # Shared wall-clock start for synchronized 60s progression across processes.
        start_epoch = time.time() + 0.2

        procs = [
            self.ctx.Process(
                target=_producer_process,
                args=(frame_q, start_event, stop_event, 0, TARGET_FPS),
                daemon=True,
                name="serenepulse-producer",
            ),
            self.ctx.Process(
                target=_consumer_process,
                args=(frame_q, ui_q, shared_roi_samples, shared_quality, start_event, stop_event, start_epoch),
                daemon=True,
                name="serenepulse-consumer",
            ),
            self.ctx.Process(
                target=_analyst_process,
                args=(metrics_q, shared_roi_samples, shared_quality, start_event, stop_event, start_epoch),
                daemon=True,
                name="serenepulse-analyst",
            ),
        ]

        for p in procs:
            p.start()
        start_event.set()

        completed = False
        stop_seen_at: float | None = None

        try:
            while True:
                frame_payload: dict[str, Any] | None = None
                while True:
                    try:
                        frame_payload = ui_q.get_nowait()
                    except queue.Empty:
                        break

                if frame_payload is not None:
                    frame_bytes = frame_payload.pop("frame_jpeg", None)
                    if isinstance(frame_bytes, (bytes, bytearray)):
                        frame_payload["frame_jpeg"] = base64.b64encode(frame_bytes).decode("ascii")
                    await websocket.send_json(frame_payload)

                while True:
                    msg: dict[str, Any] | None = None
                    try:
                        msg = metrics_q.get_nowait()
                    except queue.Empty:
                        break

                    if msg is None:
                        break

                    await websocket.send_json(msg)
                    if msg.get("type") == "summary_report":
                        completed = True
                        stop_event.set()
                        break

                if completed:
                    break

                if stop_event.is_set():
                    if stop_seen_at is None:
                        stop_seen_at = time.perf_counter()
                    # Allow a short grace period so queued summary/status messages can be drained.
                    if (time.perf_counter() - stop_seen_at) > 1.0:
                        break

                await asyncio.sleep(1.0 / TARGET_FPS)

        except WebSocketDisconnect:
            pass
        finally:
            stop_event.set()
            for p in procs:
                p.join(timeout=2.0)
                if p.is_alive():
                    p.terminate()
            manager.shutdown()
            try:
                await websocket.close()
            except RuntimeError:
                pass


app = FastAPI(title="SerenePulse Live (Multiprocessing)")
session_server = MultiprocessingSessionServer()


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/style.css")
async def stylesheet() -> FileResponse:
    return FileResponse(STATIC_DIR / "style.css")


@app.websocket("/ws/session")
async def ws_session(websocket: WebSocket) -> None:
    ica_mode = (websocket.query_params.get("ica_mode") or "auto").strip().lower()
    force_second_component = ica_mode == "paper"
    await session_server.run(websocket, force_second_component=force_second_component)


if __name__ == "__main__":
    # Required for numpy 2.0 compatibility in child processes.
    if not hasattr(np, "mat"):
        setattr(np, "mat", np.asmatrix)

    try:
        mp.set_start_method("spawn", force=True)
    except RuntimeError:
        pass

    import uvicorn

    local_url = "http://127.0.0.1:8000/"
    print(f"Open SerenePulse Live (multiprocessing): {local_url}")
    uvicorn.run("main_multiprocessing:app", host="127.0.0.1", port=8000, reload=False)
