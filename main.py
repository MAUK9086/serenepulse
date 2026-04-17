from __future__ import annotations

import asyncio
import base64
import json
import threading
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, cast
from urllib.request import urlretrieve

import cv2
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from scipy import integrate
from scipy import signal as sp_signal
from scipy.stats import mstats
from sklearn.decomposition import FastICA

if not hasattr(np, "mat"):
    setattr(np, "mat", np.asmatrix)

APP_DIR = Path(__file__).resolve().parent
STATIC_DIR = APP_DIR / "static"

FOREHEAD_INDICES = [68, 104, 103, 67, 109, 10, 338, 337, 297, 332, 284]
LEFT_CHEEK_INDICES = [118, 101, 111, 116, 123, 147, 213, 192, 214]
RIGHT_CHEEK_INDICES = [347, 330, 340, 345, 352, 376, 433, 416, 434]
ROI_INDEX_SETS = (FOREHEAD_INDICES, LEFT_CHEEK_INDICES, RIGHT_CHEEK_INDICES)

SESSION_TOTAL_SEC = 60.0
INITIAL_PREP_SEC = 7.0
POSITIONING_SEC = 10.0
CALIBRATION_SEC = 15.0
LIVE_SEC = 35.0
ROLLING_WINDOW_SEC = 15.0
TARGET_FPS = 30.0
METRIC_MIN_IBI_COUNT = 6
IBI_MIN_SEC = 0.33
IBI_MAX_SEC = 1.50
PAPER_WINDOW_SEC = 10.0
PAPER_BAND_LOW_HZ = 0.65
PAPER_BAND_HIGH_HZ = 4.0
PAPER_FILTER_ORDER = 6
FINAL_WINDOW_SNR_DB_THRESHOLD = 0.0
BACKEND_MODE = "single-process"
DIAGNOSTICS_DIR = APP_DIR / "diagnostics"


class SessionState(str, Enum):
    PREPARE = "PREPARE"
    POSITIONING = "POSITIONING"
    CALIBRATION = "CALIBRATION"
    LIVE = "LIVE"
    COMPLETE = "COMPLETE"


@dataclass(slots=True)
class FaceStatus:
    valid: bool
    centered: bool
    eye_distance_px: float
    prompt: str


class CameraCapture:
    """Capture webcam frames in a dedicated thread for stable frame delivery."""

    def __init__(self, device_id: int = 0) -> None:
        self.device_id = device_id
        self.cap = cv2.VideoCapture(device_id)
        if not self.cap.isOpened():
            raise RuntimeError(f"Unable to open webcam device {device_id}")

        self.cap.set(cv2.CAP_PROP_FPS, TARGET_FPS)
        self._lock = threading.Lock()
        self._latest_frame: np.ndarray | None = None
        self._running = True
        self._thread = threading.Thread(target=self._reader_loop, daemon=True)
        self._thread.start()

    def _reader_loop(self) -> None:
        while self._running:
            ok, frame = self.cap.read()
            if not ok:
                time.sleep(0.005)
                continue
            with self._lock:
                self._latest_frame = frame

    def read(self) -> np.ndarray | None:
        with self._lock:
            if self._latest_frame is None:
                return None
            return self._latest_frame.copy()

    def close(self) -> None:
        self._running = False
        if self._thread.is_alive():
            self._thread.join(timeout=0.5)
        self.cap.release()


class FaceMeshTracker:
    """MediaPipe FaceMesh wrapper with simple status checks."""

    def __init__(self) -> None:
        import mediapipe as mp

        self.mp = mp
        self.backend = "tasks"
        solutions = getattr(mp, "solutions", None)
        if solutions is not None and hasattr(solutions, "face_mesh"):
            self.backend = "solutions"
            self.detector: Any = solutions.face_mesh.FaceMesh(
                static_image_mode=False,
                max_num_faces=1,
                refine_landmarks=True,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            )
        else:
            self.backend = "tasks"
            model_path = self._ensure_task_model()
            vision = mp.tasks.vision
            options = vision.FaceLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
                running_mode=vision.RunningMode.IMAGE,
                num_faces=1,
                min_face_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            )
            self.detector = vision.FaceLandmarker.create_from_options(options)

    def _ensure_task_model(self) -> Path:
        """Download a FaceLandmarker model used by MediaPipe Tasks backend."""
        model_dir = APP_DIR / "models"
        model_dir.mkdir(parents=True, exist_ok=True)
        model_path = model_dir / "face_landmarker.task"
        if model_path.exists():
            return model_path

        url = (
            "https://storage.googleapis.com/mediapipe-models/"
            "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
        )
        urlretrieve(url, model_path)
        return model_path

    def detect(self, frame_bgr: np.ndarray) -> np.ndarray | None:
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

        if self.backend == "solutions":
            result = self.detector.process(frame_rgb)
            if not result.multi_face_landmarks:
                return None
            lms = result.multi_face_landmarks[0].landmark
            return np.array([[lm.x, lm.y, lm.z] for lm in lms], dtype=np.float32)

        mp_image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=frame_rgb)
        result = self.detector.detect(mp_image)
        if not result.face_landmarks:
            return None
        lms = result.face_landmarks[0]
        return np.array([[lm.x, lm.y, lm.z] for lm in lms], dtype=np.float32)

    def close(self) -> None:
        if hasattr(self.detector, "close"):
            self.detector.close()


class SignalPipeline:
    """Signal extraction stack: GRGB, z-score, FastICA, and filtering."""

    @staticmethod
    def normalized_to_pixels(landmarks: np.ndarray, shape: tuple[int, int, int]) -> np.ndarray:
        h, w = shape[:2]
        px = np.empty((landmarks.shape[0], 2), dtype=np.int32)
        px[:, 0] = np.clip(np.rint(landmarks[:, 0] * (w - 1)).astype(np.int32), 0, w - 1)
        px[:, 1] = np.clip(np.rint(landmarks[:, 1] * (h - 1)).astype(np.int32), 0, h - 1)
        return px

    @classmethod
    def roi_masks(cls, frame_shape: tuple[int, int, int], landmarks: np.ndarray) -> list[np.ndarray]:
        pts = cls.normalized_to_pixels(landmarks, frame_shape)
        masks: list[np.ndarray] = []
        for idx_set in ROI_INDEX_SETS:
            mask = np.zeros(frame_shape[:2], dtype=np.uint8)
            poly = cv2.convexHull(pts[idx_set])
            cv2.fillPoly(mask, [poly], 255)
            masks.append(mask)
        return masks

    @staticmethod
    def roi_mean_rgb(frame_bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
        roi_pixels = frame_bgr[mask > 0]
        if roi_pixels.size == 0:
            return np.array([np.nan, np.nan, np.nan], dtype=np.float64)
        mean_bgr = np.asarray(np.mean(roi_pixels, axis=0, dtype=np.float64), dtype=np.float64)
        return np.array([mean_bgr[2], mean_bgr[1], mean_bgr[0]], dtype=np.float64)

    @staticmethod
    def compute_grgb(roi_rgb_means: np.ndarray) -> np.ndarray:
        eps = 1e-8
        r = np.maximum(roi_rgb_means[:, 0], eps)
        g = np.maximum(roi_rgb_means[:, 1], eps)
        b = np.maximum(roi_rgb_means[:, 2], eps)
        return (g / r) + (g / b)

    @staticmethod
    def winsorize_then_zscore(values: np.ndarray, limits: tuple[float, float] = (0.05, 0.05)) -> np.ndarray:
        """Apply robust dual normalization with winsorization then z-score."""
        out = np.asarray(values, dtype=np.float64).copy()
        for i in range(out.shape[1]):
            wins = np.asarray(mstats.winsorize(out[:, i], limits=limits), dtype=np.float64)
            mu = float(np.mean(wins))
            sigma = float(np.std(wins))
            out[:, i] = (wins - mu) / (sigma + 1e-8)
        return out

    @staticmethod
    def detrend_channels(values: np.ndarray) -> np.ndarray:
        """Detrend each signal channel prior to ICA separation."""
        out = np.asarray(values, dtype=np.float64).copy()
        for i in range(out.shape[1]):
            out[:, i] = sp_signal.detrend(out[:, i], type="constant")
        return out

    @staticmethod
    def _safe_band_limits(fs: float, low_hz: float, high_hz: float) -> tuple[float, float]:
        nyquist = 0.5 * float(fs)
        if nyquist <= 0.0:
            raise ValueError("Invalid sampling rate")

        # Keep band away from Nyquist for numerical stability at lower live FPS.
        high = min(float(high_hz), 0.9 * nyquist)
        low = max(0.05, float(low_hz))
        if high <= low + 0.05:
            high = min(0.9 * nyquist, low + 0.1)
        if high <= low:
            raise ValueError("Bandpass cutoff frequencies invalid for measured sampling rate")
        return low, high

    @staticmethod
    def pre_ica_filter_channels(values: np.ndarray, fs: float) -> np.ndarray:
        """Apply paper-style 6th-order bandpass to each channel prior to ICA."""
        arr = np.asarray(values, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] < 8:
            return arr

        low_hz, high_hz = SignalPipeline._safe_band_limits(fs, PAPER_BAND_LOW_HZ, PAPER_BAND_HIGH_HZ)
        nyquist = 0.5 * fs
        wn = [low_hz / nyquist, high_hz / nyquist]
        b, a = cast(
            tuple[np.ndarray, np.ndarray],
            sp_signal.butter(PAPER_FILTER_ORDER, wn, btype="bandpass", output="ba"),
        )
        out = arr.copy()
        padlen = min(18, arr.shape[0] - 1)
        for i in range(out.shape[1]):
            out[:, i] = sp_signal.filtfilt(b, a, out[:, i], padlen=padlen)
        return out

    @staticmethod
    def run_fastica(channels: np.ndarray) -> np.ndarray:
        try:
            ica = FastICA(
                n_components=3,
                random_state=42,
                whiten="unit-variance",
                max_iter=1000,
                tol=1e-4,
            )
            components = ica.fit_transform(channels)
        except Exception as exc:
            if "whiten" not in str(exc):
                raise
            ica = FastICA(
                n_components=3,
                random_state=42,
                whiten=True,
                max_iter=1000,
                tol=1e-4,
            )
            components = ica.fit_transform(channels)
        return np.asarray(components, dtype=np.float64)

    @staticmethod
    def estimate_snr_db(signal_values: np.ndarray, fs: float) -> float:
        values = np.asarray(signal_values, dtype=np.float64)
        if values.size < 8:
            return float("nan")

        freqs, psd = sp_signal.welch(values, fs=fs, nperseg=min(256, values.size))
        band = (freqs >= PAPER_BAND_LOW_HZ) & (freqs <= min(PAPER_BAND_HIGH_HZ, 0.9 * (0.5 * fs)))
        if not np.any(band):
            return float("nan")

        bfreqs = freqs[band]
        bpsd = psd[band]
        peak_idx = int(np.argmax(bpsd))
        peak_f = float(bfreqs[peak_idx])
        sig_band = (freqs >= peak_f - 0.1) & (freqs <= peak_f + 0.1)
        noise_band = band & (~sig_band)
        sig_power = float(np.sum(psd[sig_band])) + 1e-12
        noise_power = float(np.sum(psd[noise_band])) + 1e-12
        return float(10.0 * np.log10(sig_power / noise_power))

    @staticmethod
    def spectral_peak_ratio(signal_values: np.ndarray, fs: float) -> float:
        values = np.asarray(signal_values, dtype=np.float64)
        if values.size < 8:
            return float("nan")

        freqs, psd = sp_signal.welch(values, fs=fs, nperseg=min(256, values.size))
        band = (freqs >= PAPER_BAND_LOW_HZ) & (freqs <= min(PAPER_BAND_HIGH_HZ, 0.9 * (0.5 * fs)))
        if not np.any(band):
            return float("nan")

        bpsd = psd[band]
        total = float(np.sum(bpsd)) + 1e-12
        peak = float(np.max(bpsd))
        return float(peak / total)

    def select_best_component(self, components: np.ndarray, fs: float) -> tuple[np.ndarray, int, float, float]:
        """Select ICA component with best physiological-band quality score."""
        values = np.asarray(components, dtype=np.float64)
        best_score = -1e9
        best_idx = 1 if values.shape[1] > 1 else 0
        best_signal = values[:, best_idx]
        best_snr = float("nan")
        best_peak_ratio = float("nan")

        for i in range(values.shape[1]):
            raw = values[:, i]
            try:
                filtered = self.bandpass(raw, fs)
            except ValueError:
                continue
            snr_db = self.estimate_snr_db(filtered, fs)
            peak_ratio = self.spectral_peak_ratio(filtered, fs)
            score = (0.7 * (snr_db if np.isfinite(snr_db) else -10.0)) + (30.0 * (peak_ratio if np.isfinite(peak_ratio) else 0.0))
            if score > best_score:
                best_score = score
                best_idx = i
                best_signal = raw
                best_snr = snr_db
                best_peak_ratio = peak_ratio

        return best_signal, best_idx, best_snr, best_peak_ratio

    @staticmethod
    def bandpass(signal_values: np.ndarray, fs: float) -> np.ndarray:
        values = np.asarray(signal_values, dtype=np.float64)
        low_hz, high_hz = SignalPipeline._safe_band_limits(fs, PAPER_BAND_LOW_HZ, PAPER_BAND_HIGH_HZ)
        nyquist = 0.5 * fs
        low = low_hz / nyquist
        high = high_hz / nyquist
        b, a = cast(
            tuple[np.ndarray, np.ndarray],
            sp_signal.butter(PAPER_FILTER_ORDER, [low, high], btype="bandpass", output="ba"),
        )
        return sp_signal.filtfilt(b, a, values, padlen=min(12, values.size - 1))

    @staticmethod
    def normalize_unit(signal_values: np.ndarray) -> np.ndarray:
        values = np.asarray(signal_values, dtype=np.float64)
        min_v = float(np.min(values))
        max_v = float(np.max(values))
        if max_v - min_v < 1e-12:
            return np.zeros_like(values)
        return (values - min_v) / (max_v - min_v)


class PhysiologyEngine:
    """Computes live physiology metrics from pulse and inter-beat intervals."""

    @staticmethod
    def peak_indices(pulse: np.ndarray, fs: float) -> np.ndarray:
        min_distance = max(1, int(round(0.35 * fs)))
        prominence = max(0.02, float(np.std(pulse) * 0.2))
        peaks, _ = sp_signal.find_peaks(pulse, distance=min_distance, prominence=prominence)
        return peaks.astype(np.int64)

    @staticmethod
    def sanitize_peaks(peaks: np.ndarray, fs: float) -> np.ndarray:
        """Filter peaks by physiological IBI limits and remove ectopic-like outliers."""
        peak_arr = np.asarray(peaks, dtype=np.int64)
        if peak_arr.size < 2:
            return peak_arr

        accepted = [int(peak_arr[0])]
        for p in peak_arr[1:]:
            ibi = (int(p) - accepted[-1]) / fs
            if IBI_MIN_SEC <= ibi <= IBI_MAX_SEC:
                accepted.append(int(p))

        if len(accepted) < 3:
            return np.asarray(accepted, dtype=np.int64)

        accepted_arr = np.asarray(accepted, dtype=np.int64)
        ibis = np.diff(accepted_arr) / fs
        med = float(np.median(ibis))
        mad = float(np.median(np.abs(ibis - med))) + 1e-9

        refined = [int(accepted_arr[0])]
        for i in range(1, accepted_arr.size):
            ibi = (int(accepted_arr[i]) - refined[-1]) / fs
            z = abs(ibi - med) / (1.4826 * mad)
            if z <= 3.5 and IBI_MIN_SEC <= ibi <= IBI_MAX_SEC:
                refined.append(int(accepted_arr[i]))
        return np.asarray(refined, dtype=np.int64)

    @staticmethod
    def ibi_seconds_from_peaks(peaks: np.ndarray, fs: float) -> np.ndarray:
        if peaks.size < 2:
            return np.array([], dtype=np.float64)
        return np.diff(peaks).astype(np.float64) / fs

    @staticmethod
    def beat_stability_score(ibi_sec: np.ndarray) -> float:
        """Return stability score in [0,1] from coefficient of variation of IBIs."""
        values = np.asarray(ibi_sec, dtype=np.float64)
        if values.size < 3:
            return 0.0
        mean_ibi = float(np.mean(values))
        std_ibi = float(np.std(values))
        if mean_ibi <= 1e-12:
            return 0.0
        cv = std_ibi / mean_ibi
        return float(np.clip(1.0 - (cv / 0.25), 0.0, 1.0))

    @staticmethod
    def bpm(ibi_sec: np.ndarray) -> float:
        if ibi_sec.size == 0:
            return float("nan")
        return float(60.0 / np.mean(ibi_sec))

    @staticmethod
    def sdnn(ibi_sec: np.ndarray) -> float:
        if ibi_sec.size == 0:
            return float("nan")
        return float(np.sqrt(np.var(ibi_sec)))

    @staticmethod
    def sdnn_ms(ibi_sec: np.ndarray) -> float:
        """SDNN in milliseconds for user-facing display."""
        sdnn_sec = PhysiologyEngine.sdnn(ibi_sec)
        if not np.isfinite(sdnn_sec):
            return float("nan")
        return float(sdnn_sec * 1000.0)

    @staticmethod
    def rmssd(ibi_sec: np.ndarray) -> float:
        if ibi_sec.size < 2:
            return float("nan")
        d = np.diff(ibi_sec)
        return float(np.sqrt(np.mean(d * d)))

    @staticmethod
    def rmssd_ms(ibi_sec: np.ndarray) -> float:
        """RMSSD in milliseconds for user-facing display."""
        rmssd_sec = PhysiologyEngine.rmssd(ibi_sec)
        if not np.isfinite(rmssd_sec):
            return float("nan")
        return float(rmssd_sec * 1000.0)

    @staticmethod
    def lf_hf_ratio(ibi_sec: np.ndarray) -> float:
        if ibi_sec.size < 4:
            return float("nan")

        t_beats = np.cumsum(np.r_[0.0, ibi_sec[:-1]])
        if t_beats[-1] <= 0.0:
            return float("nan")

        fs_interp = 4.0
        t_uniform = np.arange(0.0, t_beats[-1], 1.0 / fs_interp)
        if t_uniform.size < 8:
            return float("nan")

        ibi_interp = np.interp(t_uniform, t_beats, ibi_sec)
        ibi_interp = sp_signal.detrend(ibi_interp, type="constant")
        freqs, psd = sp_signal.welch(ibi_interp, fs=fs_interp, nperseg=min(256, ibi_interp.size))

        lf_mask = (freqs >= 0.04) & (freqs < 0.15)
        hf_mask = (freqs >= 0.15) & (freqs <= 0.40)
        if not np.any(lf_mask) or not np.any(hf_mask):
            return float("nan")

        lf_freqs = freqs[lf_mask]
        lf_psd = psd[lf_mask]
        hf_freqs = freqs[hf_mask]
        hf_psd = psd[hf_mask]

        freq_step = float(np.mean(np.diff(freqs))) if freqs.size > 1 else 0.0
        lf = float(integrate.trapezoid(lf_psd, lf_freqs)) if lf_freqs.size > 1 else float(lf_psd[0] * max(freq_step, 1e-6))
        hf = float(integrate.trapezoid(hf_psd, hf_freqs)) if hf_freqs.size > 1 else float(hf_psd[0] * max(freq_step, 1e-6))
        if hf <= 1e-12:
            return float("nan")
        return float(lf / hf)

    @staticmethod
    def bsi(ibi_sec: np.ndarray) -> float:
        if ibi_sec.size == 0:
            return float("nan")

        ibi_ms = ibi_sec * 1000.0
        sdnn_ms = float(np.sqrt(np.var(ibi_ms)))
        if sdnn_ms <= 1e-12:
            return float("nan")

        bin_width = 50.0
        min_v = float(np.min(ibi_ms))
        max_v = float(np.max(ibi_ms))
        bins = np.arange(min_v, max_v + bin_width, bin_width)
        if bins.size < 2:
            mode_val = float(np.mean(ibi_ms))
            amp_percent = 100.0
        else:
            hist, edges = np.histogram(ibi_ms, bins=bins)
            mode_idx = int(np.argmax(hist))
            mode_val = float((edges[mode_idx] + edges[mode_idx + 1]) * 0.5)
            amp_percent = float(hist[mode_idx] / max(1, ibi_ms.size) * 100.0)

        denom = 2.0 * mode_val * 3.92 * sdnn_ms
        if denom <= 1e-12:
            return float("nan")
        return float(amp_percent / denom)

    @staticmethod
    def heart_coherence(ibi_sec: np.ndarray) -> float:
        """Heart coherence from the HRV spectrum of interpolated IBI tachogram."""
        values = np.asarray(ibi_sec, dtype=np.float64)
        if values.size < 4:
            return float("nan")

        t_beats = np.cumsum(np.r_[0.0, values[:-1]])
        if t_beats[-1] <= 0.0:
            return float("nan")

        fs_interp = 4.0
        t_uniform = np.arange(0.0, t_beats[-1], 1.0 / fs_interp)
        if t_uniform.size < 8:
            return float("nan")

        ibi_interp = np.interp(t_uniform, t_beats, values)
        ibi_interp = sp_signal.detrend(ibi_interp, type="constant")
        freqs, psd = sp_signal.welch(ibi_interp, fs=fs_interp, nperseg=min(256, ibi_interp.size))

        band = (freqs >= 0.04) & (freqs <= 0.40)
        if not np.any(band):
            return float("nan")

        band_freqs = freqs[band]
        band_psd = psd[band]
        freq_step = float(np.mean(np.diff(freqs))) if freqs.size > 1 else 0.0
        total_power = float(integrate.trapezoid(band_psd, band_freqs)) if band_freqs.size > 1 else float(band_psd[0] * max(freq_step, 1e-6))
        if total_power <= 1e-12:
            return float("nan")

        dom_freq = float(freqs[band][int(np.argmax(psd[band]))])
        narrow = (freqs >= (dom_freq - 0.015)) & (freqs <= (dom_freq + 0.015))
        if np.any(narrow):
            narrow_freqs = freqs[narrow]
            narrow_psd = psd[narrow]
            if narrow_freqs.size > 1:
                narrow_power = float(integrate.trapezoid(narrow_psd, narrow_freqs))
            else:
                narrow_power = float(narrow_psd[0] * max(freq_step, 1e-6))
        else:
            narrow_power = 0.0
        return float(narrow_power / total_power)

    @staticmethod
    def fft_bpm(pulse: np.ndarray, fs: float) -> float:
        pulse_values = sp_signal.detrend(np.asarray(pulse, dtype=np.float64), type="constant")
        freqs, psd = sp_signal.welch(pulse_values, fs=fs, nperseg=min(256, pulse_values.size))
        band = (freqs >= 0.75) & (freqs <= 2.5)
        if not np.any(band):
            return float("nan")
        dom = float(freqs[band][int(np.argmax(psd[band]))])
        return dom * 60.0

    @staticmethod
    def bpm_agreement_score(peak_bpm: float, fft_bpm: float) -> tuple[float, float, str]:
        """Return confidence score [0,1] from agreement between peak and FFT BPM."""
        if not np.isfinite(peak_bpm) or not np.isfinite(fft_bpm):
            return 0.0, float("inf"), "Low"
        rel_diff = float(abs(fft_bpm - peak_bpm) / max(fft_bpm, peak_bpm, 1e-8))
        score = float(np.clip(1.0 - (rel_diff / 0.25), 0.0, 1.0))
        if score >= 0.75:
            label = "High"
        elif score >= 0.50:
            label = "Medium"
        else:
            label = "Low"
        return score, rel_diff, label


class SessionManager:
    """Controls the 60-second state machine and rolling-window analytics."""

    def __init__(self) -> None:
        self.pipeline = SignalPipeline()
        self.engine = PhysiologyEngine()
        self.sample_buffer: deque[tuple[float, np.ndarray]] = deque(maxlen=int(90 * TARGET_FPS))
        self.quality_buffer: deque[dict[str, float]] = deque(maxlen=int(90 * TARGET_FPS))

    @staticmethod
    def _save_session_diagnostics(summary: dict[str, Any]) -> str:
        DIAGNOSTICS_DIR.mkdir(parents=True, exist_ok=True)
        run_name = datetime.now().strftime("diag_%Y%m%d_%H%M%S_%f")
        path = DIAGNOSTICS_DIR / f"{run_name}.json"
        with path.open("w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2)
        return str(path)

    @staticmethod
    def _estimate_effective_fs(sample_times: list[float], default_fs: float = TARGET_FPS) -> float:
        """Estimate effective sampling rate from timestamped ROI samples."""
        if len(sample_times) < 2:
            return float(default_fs)
        duration = float(sample_times[-1] - sample_times[0])
        if duration <= 1e-6:
            return float(default_fs)
        fs_est = float((len(sample_times) - 1) / duration)
        return float(np.clip(fs_est, 5.0, default_fs))

    @staticmethod
    def state_for_elapsed(elapsed: float) -> SessionState:
        if elapsed < POSITIONING_SEC:
            return SessionState.POSITIONING
        if elapsed < POSITIONING_SEC + CALIBRATION_SEC:
            return SessionState.CALIBRATION
        if elapsed < SESSION_TOTAL_SEC:
            return SessionState.LIVE
        return SessionState.COMPLETE

    @staticmethod
    def analyze_face_position(frame: np.ndarray, landmarks: np.ndarray | None) -> FaceStatus:
        if landmarks is None:
            return FaceStatus(False, False, 0.0, "Face not detected")

        h, w = frame.shape[:2]
        xy = landmarks[:, :2]
        cx = float(np.mean(xy[:, 0]) * w)
        cy = float(np.mean(xy[:, 1]) * h)
        centered = abs(cx - (w * 0.5)) < (w * 0.18) and abs(cy - (h * 0.5)) < (h * 0.20)

        left_eye = xy[33]
        right_eye = xy[263]
        eye_distance_px = float(np.linalg.norm((left_eye - right_eye) * np.array([w, h], dtype=np.float32)))

        if eye_distance_px < 100.0:
            prompt = "Move Closer"
        elif not centered:
            prompt = "Center your face"
        else:
            prompt = "Hold still"

        return FaceStatus(True, centered, eye_distance_px, prompt)

    async def run(self, websocket: WebSocket, force_second_component: bool = False) -> None:
        await websocket.accept()

        camera = CameraCapture(device_id=0)
        tracker = FaceMeshTracker()
        self.sample_buffer.clear()
        self.quality_buffer.clear()
        start_ts = time.perf_counter()
        last_metric_ts = 0.0
        last_metrics: dict[str, Any] | None = None
        last_metric_error: str | None = None

        try:
            while True:
                frame = camera.read()
                if frame is None:
                    await asyncio.sleep(0.01)
                    continue

                now = time.perf_counter()
                elapsed_total = now - start_ts

                if elapsed_total < INITIAL_PREP_SEC:
                    state = SessionState.PREPARE
                    elapsed = 0.0
                    prep_remaining = max(0.0, INITIAL_PREP_SEC - elapsed_total)
                else:
                    elapsed = elapsed_total - INITIAL_PREP_SEC
                    state = self.state_for_elapsed(elapsed)
                    prep_remaining = 0.0

                landmarks = tracker.detect(frame)
                face_status = self.analyze_face_position(frame, landmarks)
                roi_coverage = 0.0

                if landmarks is not None and state in (SessionState.CALIBRATION, SessionState.LIVE):
                    masks = self.pipeline.roi_masks(frame.shape, landmarks)
                    roi_means = np.vstack([self.pipeline.roi_mean_rgb(frame, m) for m in masks])
                    total_pixels = float(frame.shape[0] * frame.shape[1])
                    roi_coverage = float(sum(np.count_nonzero(m) for m in masks) / max(total_pixels, 1.0))
                    if not np.isnan(roi_means).any():
                        grgb = self.pipeline.compute_grgb(roi_means)
                        self.sample_buffer.append((elapsed, grgb))

                self.quality_buffer.append(
                    {
                        "face_detected": 1.0 if landmarks is not None else 0.0,
                        "face_centered": 1.0 if face_status.centered else 0.0,
                        "eye_distance_px": float(face_status.eye_distance_px),
                        "roi_coverage": roi_coverage,
                    }
                )

                progress = min(1.0, elapsed / SESSION_TOTAL_SEC)
                payload: dict[str, Any] = {
                    "type": "frame_update",
                    "backend_mode": BACKEND_MODE,
                    "state": state.value,
                    "elapsed_sec": elapsed,
                    "prep_seconds_remaining": prep_remaining,
                    "progress": progress,
                    "position_prompt": face_status.prompt,
                    "eye_distance_px": face_status.eye_distance_px,
                    "face_centered": face_status.centered,
                    "confidence_label": "Low",
                    "signal_quality_score": float(last_metrics.get("signal_quality_score", 0.0)) if last_metrics else 0.0,
                }

                if state == SessionState.PREPARE:
                    payload["position_prompt"] = f"Get ready and align your face ({prep_remaining:.1f}s)"

                ok, encoded = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
                if ok:
                    payload["frame_jpeg"] = base64.b64encode(encoded.tobytes()).decode("ascii")

                if state == SessionState.LIVE and (elapsed - last_metric_ts) >= 1.0:
                    window_start = elapsed - ROLLING_WINDOW_SEC
                    recent_records = [(t, sample) for t, sample in self.sample_buffer if t >= window_start]
                    samples = [sample for _, sample in recent_records]
                    sample_times = [t for t, _ in recent_records]
                    fs_live = self._estimate_effective_fs(sample_times, default_fs=TARGET_FPS)
                    min_required = max(30, int(round(6.0 * fs_live)))

                    if len(samples) >= min_required:
                        try:
                            metrics = self._compute_live_metrics(
                                np.vstack(samples),
                                fs=fs_live,
                                force_second_component=force_second_component,
                            )
                            last_metric_error = None
                        except Exception as exc:
                            try:
                                metrics = self._compute_fallback_metrics_simple(
                                    np.vstack(samples),
                                    fs=fs_live,
                                    force_second_component=force_second_component,
                                )
                                metrics["metric_status"] = "warning"
                                metrics["metric_message"] = f"Advanced path fallback used: {exc}"
                                last_metric_error = str(exc)
                            except Exception as fallback_exc:
                                if last_metrics is not None:
                                    metrics = dict(last_metrics)
                                    metrics["metric_status"] = "warning"
                                    metrics["metric_message"] = f"Using last stable metrics after failure: {fallback_exc}"
                                else:
                                    metrics = {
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
                                        "confidence_reason": "No valid metric window",
                                        "signal_quality_score": float("nan"),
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
                                        "metric_status": "error",
                                        "metric_message": f"Live metric update failed: {fallback_exc}",
                                    }
                                last_metric_error = f"{exc} | fallback={fallback_exc}"
                        metrics["metric_scope"] = "live_estimate"
                        metrics["metric_stage"] = "stabilizing"
                        if metrics.get("metric_status") not in ("error", "warning"):
                            metrics["metric_status"] = "estimated"
                            metrics["metric_message"] = "Estimated live metrics (stabilizing). Final validated report will appear after session ends."
                        last_metrics = metrics
                        payload["type"] = "metrics_update"
                        payload["backend_mode"] = BACKEND_MODE
                        payload.update(metrics)
                        payload["sample_count"] = len(samples)
                        payload["effective_fs"] = fs_live
                        last_metric_ts = elapsed
                    else:
                        if last_metrics is not None:
                            metrics = dict(last_metrics)
                            metrics["metrics_ready"] = False
                            metrics["metric_status"] = "warming_up"
                            metrics["metric_message"] = (
                                f"Collecting stable signal: {len(samples)} / {min_required} samples"
                            )
                            metrics["sample_count"] = len(samples)
                            metrics["effective_fs"] = fs_live
                            metrics["metric_scope"] = "live_estimate"
                            metrics["metric_stage"] = "stabilizing"
                            payload["type"] = "metrics_update"
                            payload["backend_mode"] = BACKEND_MODE
                            payload.update(metrics)
                        else:
                            payload["type"] = "metrics_update"
                            payload.update(
                                {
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
                                    "confidence_reason": "Warming up signal window",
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
                                    "metric_message": (
                                        f"Collecting stable signal: {len(samples)} / {min_required} samples"
                                    ),
                                    "sample_count": len(samples),
                                    "effective_fs": fs_live,
                                    "metric_scope": "live_estimate",
                                    "metric_stage": "stabilizing",
                                }
                            )
                            payload["backend_mode"] = BACKEND_MODE
                        last_metric_ts = elapsed

                await websocket.send_json(payload)

                if state == SessionState.COMPLETE:
                    await websocket.send_json(
                        {
                            "type": "validation_status",
                            "backend_mode": BACKEND_MODE,
                            "state": "VALIDATING",
                            "position_prompt": "Validating Final Report...",
                        }
                    )

                    all_records = list(self.sample_buffer)
                    all_samples = [sample for _, sample in all_records]
                    all_times = [t for t, _ in all_records]
                    fs_final = self._estimate_effective_fs(all_times, default_fs=TARGET_FPS)
                    final_metrics: dict[str, Any]
                    if len(all_samples) >= max(40, int(round(8 * fs_final))):
                        try:
                            final_metrics = self._compute_final_validated_report(
                                np.vstack(all_samples),
                                fs=fs_final,
                                force_second_component=True,
                            )
                            final_metrics["metric_status"] = "ok"
                        except Exception as exc:
                            final_metrics = last_metrics or {}
                            final_metrics["metric_status"] = "error"
                            final_metrics["metric_message"] = f"Final metric computation failed: {exc}"
                    else:
                        final_metrics = last_metrics or {}
                        final_metrics["metric_status"] = "insufficient_signal"
                        final_metrics["metric_message"] = (
                            "Not enough stable face-tracked samples were collected. "
                            "Keep face centered and steady for the full session."
                        )

                    if last_metric_error and "metric_message" not in final_metrics:
                        final_metrics["metric_message"] = f"Last live metric error: {last_metric_error}"

                    quality_rows = list(self.quality_buffer)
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
                        "samples_collected": len(all_samples),
                        "face_valid_ratio": face_valid_ratio,
                        "face_centered_ratio": centered_ratio,
                        "avg_eye_distance_px": avg_eye_distance,
                        "avg_roi_coverage": avg_roi_coverage,
                        "window_diagnostics": final_metrics.get("window_diagnostics", []),
                        "final_metrics": final_metrics,
                    }
                    diagnostics_path = self._save_session_diagnostics(diagnostics_payload)
                    final_metrics["diagnostics_path"] = diagnostics_path

                    summary = {
                        "type": "summary_report",
                        "backend_mode": BACKEND_MODE,
                        "state": SessionState.COMPLETE.value,
                        "session_seconds": SESSION_TOTAL_SEC,
                        "final_metrics": final_metrics,
                    }
                    await websocket.send_json(summary)
                    break

                await asyncio.sleep(1.0 / TARGET_FPS)

        except WebSocketDisconnect:
            pass
        finally:
            tracker.close()
            camera.close()
            try:
                await websocket.close()
            except RuntimeError:
                pass

    @staticmethod
    def _nanmedian(values: list[float]) -> float:
        arr = np.asarray(values, dtype=np.float64)
        valid = arr[np.isfinite(arr)]
        if valid.size == 0:
            return float("nan")
        return float(np.median(valid))

    @staticmethod
    def _nanmedian_int(values: list[float], default: int = 0) -> int:
        med = SessionManager._nanmedian(values)
        if not np.isfinite(med):
            return int(default)
        return int(round(med))

    def _confidence_from_scores(
        self,
        bpm_relative_diff: float,
        snr_db: float,
        beat_stability: float,
        spectral_peak_ratio: float,
    ) -> tuple[float, str, str]:
        bpm_agreement = float(np.clip(1.0 - (bpm_relative_diff / 0.25), 0.0, 1.0))
        snr_score = float(np.clip((snr_db + 5.0) / 15.0, 0.0, 1.0)) if np.isfinite(snr_db) else 0.0
        spectral_score = float(np.clip(spectral_peak_ratio / 0.22, 0.0, 1.0)) if np.isfinite(spectral_peak_ratio) else 0.0
        beat_score = float(np.clip(beat_stability, 0.0, 1.0))

        composite = (0.35 * bpm_agreement) + (0.25 * snr_score) + (0.20 * beat_score) + (0.20 * spectral_score)

        if composite >= 0.75:
            label = "High"
        elif composite >= 0.50:
            label = "Medium"
        else:
            label = "Low"

        reason = (
            f"agreement={bpm_agreement:.2f}, snr={snr_score:.2f}, "
            f"beat_stability={beat_score:.2f}, spectrum={spectral_score:.2f}"
        )
        return float(composite), label, reason

    def _compute_single_window(
        self,
        grgb_window: np.ndarray,
        fs: float,
        force_second_component: bool = False,
    ) -> dict[str, Any]:
        grgb_norm = self.pipeline.winsorize_then_zscore(grgb_window)
        grgb_detrended = self.pipeline.detrend_channels(grgb_norm)
        grgb_filtered = self.pipeline.pre_ica_filter_channels(grgb_detrended, fs)
        grgb_final = self.pipeline.winsorize_then_zscore(grgb_filtered)
        components = self.pipeline.run_fastica(grgb_final)
        if force_second_component:
            component_idx = 1 if components.shape[1] > 1 else 0
            pulse_raw = components[:, component_idx]
            pulse_tmp = self.pipeline.bandpass(pulse_raw, fs)
            comp_snr = self.pipeline.estimate_snr_db(pulse_tmp, fs)
            comp_peak_ratio = self.pipeline.spectral_peak_ratio(pulse_tmp, fs)
        else:
            try:
                pulse_raw, component_idx, comp_snr, comp_peak_ratio = self.pipeline.select_best_component(components, fs)
            except Exception:
                component_idx = 1 if components.shape[1] > 1 else 0
                pulse_raw = components[:, component_idx]
                pulse_tmp = self.pipeline.bandpass(pulse_raw, fs)
                comp_snr = self.pipeline.estimate_snr_db(pulse_tmp, fs)
                comp_peak_ratio = self.pipeline.spectral_peak_ratio(pulse_tmp, fs)
        pulse_filt = self.pipeline.bandpass(pulse_raw, fs)
        pulse_norm = self.pipeline.normalize_unit(pulse_filt)

        candidate_peaks = self.engine.peak_indices(pulse_norm, fs)
        peaks = self.engine.sanitize_peaks(candidate_peaks, fs)
        ibi_sec = self.engine.ibi_seconds_from_peaks(peaks, fs)

        bpm_peak = self.engine.bpm(ibi_sec)
        bpm_fft = self.engine.fft_bpm(pulse_norm, fs)
        rel_diff = float(abs(bpm_fft - bpm_peak) / max(bpm_fft, bpm_peak, 1e-8)) if np.isfinite(bpm_fft) and np.isfinite(bpm_peak) else float("inf")

        beat_stability = self.engine.beat_stability_score(ibi_sec)
        signal_quality_score, confidence, confidence_reason = self._confidence_from_scores(
            rel_diff,
            comp_snr,
            beat_stability,
            comp_peak_ratio,
        )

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
            "confidence_label": confidence,
            "confidence_reason": confidence_reason,
            "signal_quality_score": signal_quality_score,
            "beat_stability_score": beat_stability,
            "snr_db": comp_snr,
            "spectral_peak_ratio": comp_peak_ratio,
            "ica_component_index": int(component_idx),
            "metrics_ready": int(ibi_sec.size) >= METRIC_MIN_IBI_COUNT,
            "ibi_count": int(ibi_sec.size),
            "peak_count": int(peaks.size),
            "rejected_peak_count": int(max(0, candidate_peaks.size - peaks.size)),
            "pulse": pulse_norm,
        }

    def _compute_fallback_metrics_simple(
        self,
        grgb_window: np.ndarray,
        fs: float,
        force_second_component: bool = False,
    ) -> dict[str, Any]:
        """Fallback metric path for intermittent advanced-pipeline failures."""
        values = np.asarray(grgb_window, dtype=np.float64)
        grgb_norm = self.pipeline.winsorize_then_zscore(values)
        grgb_detrended = self.pipeline.detrend_channels(grgb_norm)
        grgb_filtered = self.pipeline.pre_ica_filter_channels(grgb_detrended, fs)
        grgb_final = self.pipeline.winsorize_then_zscore(grgb_filtered)
        components = self.pipeline.run_fastica(grgb_final)
        if force_second_component:
            component_idx = 1 if components.shape[1] > 1 else 0
        else:
            component_idx = 1 if components.shape[1] > 1 else 0
        pulse_raw = components[:, component_idx]
        pulse_filt = self.pipeline.bandpass(pulse_raw, fs)
        pulse_norm = self.pipeline.normalize_unit(pulse_filt)

        peaks = self.engine.peak_indices(pulse_norm, fs)
        peaks = self.engine.sanitize_peaks(peaks, fs)
        ibi_sec = self.engine.ibi_seconds_from_peaks(peaks, fs)

        bpm_peak = self.engine.bpm(ibi_sec)
        bpm_fft = self.engine.fft_bpm(pulse_norm, fs)
        rel_diff = float(abs(bpm_fft - bpm_peak) / max(bpm_fft, bpm_peak, 1e-8)) if np.isfinite(bpm_fft) and np.isfinite(bpm_peak) else float("inf")
        snr_db = self.pipeline.estimate_snr_db(pulse_filt, fs)
        peak_ratio = self.pipeline.spectral_peak_ratio(pulse_filt, fs)
        beat_stability = self.engine.beat_stability_score(ibi_sec)
        composite_score, confidence, confidence_reason = self._confidence_from_scores(rel_diff, snr_db, beat_stability, peak_ratio)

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
            "confidence_label": confidence,
            "confidence_reason": confidence_reason,
            "signal_quality_score": composite_score,
            "beat_stability_score": beat_stability,
            "snr_db": snr_db,
            "spectral_peak_ratio": peak_ratio,
            "ica_component_index": int(component_idx),
            "metrics_ready": int(ibi_sec.size) >= max(4, METRIC_MIN_IBI_COUNT - 1),
            "ibi_count": int(ibi_sec.size),
            "peak_count": int(peaks.size),
            "rejected_peak_count": 0,
            "window_count": 1,
            "pulse_window": pulse_norm[-int(3 * fs):].tolist(),
        }

    def _compute_live_metrics(
        self,
        grgb_window: np.ndarray,
        fs: float,
        include_full_wave: bool = False,
        force_second_component: bool = False,
    ) -> dict[str, Any]:
        values = np.asarray(grgb_window, dtype=np.float64)
        if values.ndim != 2 or values.shape[0] < int(6 * fs):
            raise ValueError("Insufficient signal window for robust metric computation")

        base = self._compute_single_window(values, fs, force_second_component=force_second_component)

        sub_metrics: list[dict[str, Any]] = []
        sub_len = int(10 * fs)
        sub_step = int(2 * fs)
        if values.shape[0] >= sub_len:
            for start in range(0, values.shape[0] - sub_len + 1, max(1, sub_step)):
                stop = start + sub_len
                try:
                    sub_metrics.append(
                        self._compute_single_window(
                            values[start:stop],
                            fs,
                            force_second_component=force_second_component,
                        )
                    )
                except Exception:
                    continue

        fused_candidates = sub_metrics if sub_metrics else [base]
        out: dict[str, Any] = {
            "heart_rate_bpm": self._nanmedian([m["heart_rate_bpm"] for m in fused_candidates]),
            "sdnn": self._nanmedian([m["sdnn"] for m in fused_candidates]),
            "rmssd": self._nanmedian([m["rmssd"] for m in fused_candidates]),
            "sdnn_ms": self._nanmedian([m["sdnn_ms"] for m in fused_candidates]),
            "rmssd_ms": self._nanmedian([m["rmssd_ms"] for m in fused_candidates]),
            "lf_hf_ratio": self._nanmedian([m["lf_hf_ratio"] for m in fused_candidates]),
            "baevsky_stress_index": self._nanmedian([m["baevsky_stress_index"] for m in fused_candidates]),
            "heart_coherence": self._nanmedian([m["heart_coherence"] for m in fused_candidates]),
            "fft_bpm": self._nanmedian([m["fft_bpm"] for m in fused_candidates]),
            "peak_bpm": self._nanmedian([m["peak_bpm"] for m in fused_candidates]),
            "bpm_relative_difference": self._nanmedian([m["bpm_relative_difference"] for m in fused_candidates]),
            "signal_quality_score": self._nanmedian([m["signal_quality_score"] for m in fused_candidates]),
            "beat_stability_score": self._nanmedian([m["beat_stability_score"] for m in fused_candidates]),
            "snr_db": self._nanmedian([m["snr_db"] for m in fused_candidates]),
            "spectral_peak_ratio": self._nanmedian([m["spectral_peak_ratio"] for m in fused_candidates]),
            "ica_component_index": self._nanmedian_int([float(m["ica_component_index"]) for m in fused_candidates], default=1),
            "ibi_count": self._nanmedian_int([float(m["ibi_count"]) for m in fused_candidates], default=0),
            "peak_count": self._nanmedian_int([float(m["peak_count"]) for m in fused_candidates], default=0),
            "rejected_peak_count": self._nanmedian_int([float(m["rejected_peak_count"]) for m in fused_candidates], default=0),
            "window_count": len(fused_candidates),
        }

        composite_score, conf_label, conf_reason = self._confidence_from_scores(
            out["bpm_relative_difference"],
            out["snr_db"],
            out["beat_stability_score"],
            out["spectral_peak_ratio"],
        )
        out["confidence_label"] = conf_label
        out["confidence_reason"] = conf_reason
        out["signal_quality_score"] = composite_score
        out["metrics_ready"] = out["ibi_count"] >= METRIC_MIN_IBI_COUNT

        pulse_for_display = np.asarray(base["pulse"], dtype=np.float64)
        out["pulse_window"] = pulse_for_display[-int(3 * fs):].tolist()
        if include_full_wave:
            out["pulse_full"] = pulse_for_display.tolist()
        return out

    def _compute_paper_batch_metrics(
        self,
        grgb_window: np.ndarray,
        fs: float,
        force_second_component: bool = True,
    ) -> dict[str, Any]:
        """Compute final report metrics using non-overlapping 10-second windows."""
        values = np.asarray(grgb_window, dtype=np.float64)
        if values.ndim != 2:
            raise ValueError("Expected 2D signal window")

        win_len = int(round(PAPER_WINDOW_SEC * fs))
        if win_len < 10:
            raise ValueError("Sampling rate too low for 10-second paper windows")

        sub_metrics: list[dict[str, Any]] = []
        for start in range(0, values.shape[0] - win_len + 1, win_len):
            stop = start + win_len
            try:
                sub_metrics.append(
                    self._compute_single_window(
                        values[start:stop],
                        fs,
                        force_second_component=force_second_component,
                    )
                )
            except Exception:
                continue

        if not sub_metrics:
            raise ValueError("No valid 10-second windows for final report")

        out: dict[str, Any] = {
            "heart_rate_bpm": self._nanmedian([m["heart_rate_bpm"] for m in sub_metrics]),
            "sdnn": self._nanmedian([m["sdnn"] for m in sub_metrics]),
            "rmssd": self._nanmedian([m["rmssd"] for m in sub_metrics]),
            "sdnn_ms": self._nanmedian([m["sdnn_ms"] for m in sub_metrics]),
            "rmssd_ms": self._nanmedian([m["rmssd_ms"] for m in sub_metrics]),
            "lf_hf_ratio": self._nanmedian([m["lf_hf_ratio"] for m in sub_metrics]),
            "baevsky_stress_index": self._nanmedian([m["baevsky_stress_index"] for m in sub_metrics]),
            "heart_coherence": self._nanmedian([m["heart_coherence"] for m in sub_metrics]),
            "fft_bpm": self._nanmedian([m["fft_bpm"] for m in sub_metrics]),
            "peak_bpm": self._nanmedian([m["peak_bpm"] for m in sub_metrics]),
            "bpm_relative_difference": self._nanmedian([m["bpm_relative_difference"] for m in sub_metrics]),
            "signal_quality_score": self._nanmedian([m["signal_quality_score"] for m in sub_metrics]),
            "beat_stability_score": self._nanmedian([m["beat_stability_score"] for m in sub_metrics]),
            "snr_db": self._nanmedian([m["snr_db"] for m in sub_metrics]),
            "spectral_peak_ratio": self._nanmedian([m["spectral_peak_ratio"] for m in sub_metrics]),
            "ica_component_index": self._nanmedian_int([float(m["ica_component_index"]) for m in sub_metrics], default=1),
            "ibi_count": self._nanmedian_int([float(m["ibi_count"]) for m in sub_metrics], default=0),
            "peak_count": self._nanmedian_int([float(m["peak_count"]) for m in sub_metrics], default=0),
            "rejected_peak_count": self._nanmedian_int([float(m["rejected_peak_count"]) for m in sub_metrics], default=0),
            "window_count": len(sub_metrics),
            "window_mode": "paper_non_overlapping_10s",
            "window_duration_sec": PAPER_WINDOW_SEC,
        }

        composite_score, conf_label, conf_reason = self._confidence_from_scores(
            out["bpm_relative_difference"],
            out["snr_db"],
            out["beat_stability_score"],
            out["spectral_peak_ratio"],
        )
        out["signal_quality_score"] = composite_score
        out["confidence_label"] = conf_label
        out["confidence_reason"] = conf_reason
        out["metrics_ready"] = out["ibi_count"] >= METRIC_MIN_IBI_COUNT

        if sub_metrics:
            out["pulse_window"] = np.asarray(sub_metrics[-1]["pulse"], dtype=np.float64)[-int(3 * fs):].tolist()
        else:
            out["pulse_window"] = []
        return out

    def _compute_final_validated_report(
        self,
        grgb_window: np.ndarray,
        fs: float,
        force_second_component: bool = True,
    ) -> dict[str, Any]:
        """Post-session high-fidelity batch report using one full-session window."""
        values = np.asarray(grgb_window, dtype=np.float64)
        if values.ndim != 2:
            raise ValueError("Expected 2D signal window")

        full_metrics = self._compute_single_window(values, fs, force_second_component=force_second_component)
        snr_db = float(full_metrics.get("snr_db", float("nan")))
        accepted = bool(np.isfinite(snr_db) and (snr_db >= FINAL_WINDOW_SNR_DB_THRESHOLD))

        window_diagnostics: list[dict[str, Any]] = [
            {
                "window_index": 1,
                "start_sec": 0.0,
                "end_sec": float(values.shape[0] / fs),
                "snr_db": snr_db,
                "accepted": accepted,
                "heart_rate_bpm": float(full_metrics.get("heart_rate_bpm", float("nan"))),
                "fft_bpm": float(full_metrics.get("fft_bpm", float("nan"))),
                "sdnn_ms": float(full_metrics.get("sdnn_ms", float("nan"))),
                "rmssd_ms": float(full_metrics.get("rmssd_ms", float("nan"))),
                "lf_hf_ratio": float(full_metrics.get("lf_hf_ratio", float("nan"))),
                "baevsky_stress_index": float(full_metrics.get("baevsky_stress_index", float("nan"))),
                "heart_coherence": float(full_metrics.get("heart_coherence", float("nan"))),
                "ibi_count": int(full_metrics.get("ibi_count", 0)),
            }
        ]

        out: dict[str, Any] = {
            "heart_rate_bpm": float(full_metrics.get("heart_rate_bpm", float("nan"))),
            "sdnn": float(full_metrics.get("sdnn", float("nan"))),
            "rmssd": float(full_metrics.get("rmssd", float("nan"))),
            "sdnn_ms": float(full_metrics.get("sdnn_ms", float("nan"))),
            "rmssd_ms": float(full_metrics.get("rmssd_ms", float("nan"))),
            "lf_hf_ratio": float(full_metrics.get("lf_hf_ratio", float("nan"))),
            "baevsky_stress_index": float(full_metrics.get("baevsky_stress_index", float("nan"))),
            "heart_coherence": float(full_metrics.get("heart_coherence", float("nan"))),
            "fft_bpm": float(full_metrics.get("fft_bpm", float("nan"))),
            "peak_bpm": float(full_metrics.get("peak_bpm", float("nan"))),
            "bpm_relative_difference": float(full_metrics.get("bpm_relative_difference", float("inf"))),
            "signal_quality_score": float(full_metrics.get("signal_quality_score", float("nan"))),
            "beat_stability_score": float(full_metrics.get("beat_stability_score", float("nan"))),
            "snr_db": snr_db,
            "spectral_peak_ratio": float(full_metrics.get("spectral_peak_ratio", float("nan"))),
            "ica_component_index": 1,
            "ibi_count": int(full_metrics.get("ibi_count", 0)),
            "peak_count": int(full_metrics.get("peak_count", 0)),
            "rejected_peak_count": int(full_metrics.get("rejected_peak_count", 0)),
            "window_count": 1,
            "window_mode": "full_session_single_window_60s",
            "window_duration_sec": float(values.shape[0] / fs),
            "snr_discard_threshold_db": FINAL_WINDOW_SNR_DB_THRESHOLD,
            "accepted_window_count": 1,
            "discarded_window_count": 0,
            "window_diagnostics": window_diagnostics,
            "metrics_ready": True,
            "metric_scope": "final_validated",
        }

        final_conf_score, final_rel_diff, final_conf_label = self.engine.bpm_agreement_score(
            float(full_metrics.get("peak_bpm", float("nan"))),
            float(full_metrics.get("fft_bpm", float("nan"))),
        )
        out["final_confidence_score"] = final_conf_score
        out["final_confidence_label"] = final_conf_label
        out["final_bpm_agreement_relative_diff"] = final_rel_diff
        out["confidence_label"] = final_conf_label
        out["confidence_reason"] = (
            f"Full-session FFT vs peak BPM agreement score={final_conf_score:.2f}, "
            f"relative_diff={final_rel_diff:.3f}"
        )

        composite_score, _, _ = self._confidence_from_scores(
            out["bpm_relative_difference"],
            out["snr_db"],
            out["beat_stability_score"],
            out["spectral_peak_ratio"],
        )
        out["signal_quality_score"] = composite_score
        out["pulse_window"] = np.asarray(full_metrics["pulse"], dtype=np.float64)[-int(3 * fs):].tolist()
        out["pulse_full"] = np.asarray(full_metrics["pulse"], dtype=np.float64).tolist()
        out["metric_message"] = "Final validated metrics computed from one full-session window."
        return out


app = FastAPI(title="SerenePulse Live")
session_manager = SessionManager()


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
    await session_manager.run(websocket, force_second_component=force_second_component)


if __name__ == "__main__":
    import uvicorn

    local_url = "http://127.0.0.1:8000/"
    print(f"Open SerenePulse Live: {local_url}")
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=False)
