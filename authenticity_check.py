"""Live webcam authenticity test using SerenePulse-style rPPG processing.

This script captures a 60-second webcam stream, extracts three facial ROIs
(forehead/left-cheek/right-cheek), computes GRGB signals, applies dual-stage
normalization and FastICA, and calculates advanced physiology metrics.
"""
from __future__ import annotations  # Keep this as line 1

import json
import time
from typing import Any, cast
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from urllib.request import urlretrieve

import cv2
import matplotlib
import numpy as np
import yaml
from scipy import integrate
from scipy import signal as sp_signal
from scipy.stats import mstats
from sklearn.decomposition import FastICA

if not hasattr(np, "mat"):
    setattr(np, "mat", np.asmatrix)

matplotlib.use("Agg")
import matplotlib.pyplot as plt

FOREHEAD_INDICES = [68, 104, 103, 67, 109, 10, 338, 337, 297, 332, 284]
LEFT_CHEEK_INDICES = [118, 101, 111, 116, 123, 147, 213, 192, 214]
RIGHT_CHEEK_INDICES = [347, 330, 340, 345, 352, 376, 433, 416, 434]
ROI_INDEX_SETS = (FOREHEAD_INDICES, LEFT_CHEEK_INDICES, RIGHT_CHEEK_INDICES)
EDGE_TRIM_SEC = 2.0
PAPER_WINDOW_SEC = 10.0
PAPER_BAND_LOW_HZ = 0.65
PAPER_BAND_HIGH_HZ = 4.0
PAPER_FILTER_ORDER = 6
CALC_BUFFER_FRAMES = 15


@dataclass(slots=True)
class WebcamConfig:
    """Configuration values for webcam capture and output exports."""

    device_id: int
    duration_sec: int
    target_fps: int
    min_valid_frames: int
    output_dir: Path
    pulse_plot_name: str
    metrics_json_name: str


class FaceTracker:
    """MediaPipe face landmark tracker with tasks/solutions compatibility."""

    def __init__(self) -> None:
        import mediapipe as mp

        self.mp = mp
        self.backend = "tasks"
        self.detector: Any = None

        solutions = getattr(mp, "solutions", None)
        if solutions is not None and hasattr(solutions, "face_mesh"):
            self.backend = "solutions"
            self.detector = solutions.face_mesh.FaceMesh(
                static_image_mode=False,
                max_num_faces=1,
                refine_landmarks=True,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            )
        else:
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
        """Download FaceLandmarker model for MediaPipe Tasks backend if missing."""
        model_dir = Path("results") / "models"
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

    def detect_landmarks(self, frame_bgr: np.ndarray) -> np.ndarray | None:
        """Return normalized landmarks as (N, 3), or None if no face is found."""
        if self.detector is None:
            return None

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
        """Close underlying detector resources."""
        if hasattr(self.detector, "close"):
            self.detector.close()


class VideoProcessor:
    """Capture video and extract per-frame RGB averages from three facial ROIs."""

    def __init__(self, device_id: int, duration_sec: int, target_fps: int) -> None:
        self.device_id = device_id
        self.duration_sec = duration_sec
        self.target_fps = target_fps

    def capture(self) -> tuple[list[np.ndarray], float]:
        """Capture webcam frames and return BGR frames plus measured sampling rate."""
        cap = cv2.VideoCapture(self.device_id)
        if not cap.isOpened():
            raise RuntimeError(f"Unable to open webcam device {self.device_id}")

        cap.set(cv2.CAP_PROP_FPS, float(self.target_fps))
        start = time.time()
        frames: list[np.ndarray] = []

        while time.time() - start < self.duration_sec:
            ok, frame = cap.read()
            if not ok:
                continue
            frames.append(frame)

            cv2.imshow("rPPG capture preview (press q to stop)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        cap.release()
        cv2.destroyAllWindows()

        elapsed = max(1e-6, time.time() - start)
        fs = float(len(frames) / elapsed)
        return frames, fs

    @staticmethod
    def normalized_to_pixels(landmarks: np.ndarray, shape: tuple[int, int, int]) -> np.ndarray:
        """Convert normalized landmarks to integer pixel coordinates."""
        h, w = shape[:2]
        px = np.empty((landmarks.shape[0], 2), dtype=np.int32)
        px[:, 0] = np.clip(np.rint(landmarks[:, 0] * (w - 1)).astype(np.int32), 0, w - 1)
        px[:, 1] = np.clip(np.rint(landmarks[:, 1] * (h - 1)).astype(np.int32), 0, h - 1)
        return px

    @classmethod
    def build_roi_masks(cls, frame_shape: tuple[int, int, int], landmarks: np.ndarray) -> list[np.ndarray]:
        """Build binary masks for forehead, left cheek, and right cheek polygons."""
        pts = cls.normalized_to_pixels(landmarks, frame_shape)
        masks: list[np.ndarray] = []
        for idx_set in ROI_INDEX_SETS:
            mask = np.zeros(frame_shape[:2], dtype=np.uint8)
            poly = cv2.convexHull(pts[idx_set])
            cv2.fillPoly(mask, [poly], color=255)
            masks.append(mask)
        return masks

    @staticmethod
    def spatial_average_rgb(frame_bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """Compute spatial RGB average over ROI pixels for one frame."""
        roi_pixels = frame_bgr[mask > 0]
        if roi_pixels.size == 0:
            return np.array([np.nan, np.nan, np.nan], dtype=np.float64)

        mean_bgr = np.asarray(np.mean(roi_pixels, axis=0, dtype=np.float64), dtype=np.float64)
        return np.array([mean_bgr[2], mean_bgr[1], mean_bgr[0]], dtype=np.float64)

    def extract_roi_means(
        self,
        frames_bgr: list[np.ndarray],
        tracker: FaceTracker,
    ) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray]]:
        """Extract per-frame RGB means for each ROI and retain valid frames/landmarks.

        Returns:
            roi_rgb_means: array shaped (T, 3, 3) as [time, roi, rgb]
            valid_frames_bgr: original frames where face landmarks were detected
            valid_landmarks: corresponding normalized landmarks
        """
        roi_rgb_means: list[np.ndarray] = []
        valid_frames_bgr: list[np.ndarray] = []
        valid_landmarks: list[np.ndarray] = []

        for frame in frames_bgr:
            landmarks = tracker.detect_landmarks(frame)
            if landmarks is None:
                continue

            masks = self.build_roi_masks(frame.shape, landmarks)
            roi_rgb = np.vstack([self.spatial_average_rgb(frame, m) for m in masks])
            if np.isnan(roi_rgb).any():
                continue

            roi_rgb_means.append(roi_rgb)
            valid_frames_bgr.append(frame)
            valid_landmarks.append(landmarks)

        if not roi_rgb_means:
            return np.empty((0, 3, 3), dtype=np.float64), valid_frames_bgr, valid_landmarks
        return np.asarray(roi_rgb_means, dtype=np.float64), valid_frames_bgr, valid_landmarks


class SignalExtractor:
    """Convert ROI color traces into cardiac pulse using GRGB + ICA + bandpass."""

    def __init__(self, fs: float) -> None:
        self.fs = fs

    def _safe_band_limits(self, low_hz: float = PAPER_BAND_LOW_HZ, high_hz: float = PAPER_BAND_HIGH_HZ) -> tuple[float, float]:
        nyquist = 0.5 * self.fs
        if nyquist <= 0.0:
            raise ValueError("Invalid sampling rate")
        high = min(float(high_hz), 0.9 * nyquist)
        low = max(0.05, float(low_hz))
        if high <= low + 0.05:
            high = min(0.9 * nyquist, low + 0.1)
        if high <= low:
            raise ValueError("Bandpass cutoff frequencies invalid for measured sampling rate")
        return low, high

    @staticmethod
    def compute_grgb_ratio(roi_rgb_means: np.ndarray) -> np.ndarray:
        """Compute GRGB=(G/R + G/B) for each ROI across time.

        Input shape is (T, 3, 3) with [time, roi, rgb]. Output shape is (T, 3).
        """
        rgb = np.asarray(roi_rgb_means, dtype=np.float64)
        if rgb.ndim != 3 or rgb.shape[1:] != (3, 3):
            raise ValueError("Expected ROI RGB means with shape (T, 3, 3)")

        eps = 1e-8
        red = np.maximum(rgb[:, :, 0], eps)
        green = np.maximum(rgb[:, :, 1], eps)
        blue = np.maximum(rgb[:, :, 2], eps)

        gr = green / red
        gb = green / blue
        return gr + gb

    @staticmethod
    def winsorize_then_zscore(signals: np.ndarray, limits: tuple[float, float] = (0.05, 0.05)) -> np.ndarray:
        """Apply dual-stage normalization: Winsorization then Z-score per channel."""
        values = np.asarray(signals, dtype=np.float64)
        if values.ndim != 2:
            raise ValueError("Expected 2D signal matrix with shape (T, C)")

        normalized = np.zeros_like(values)
        for i in range(values.shape[1]):
            wins = np.asarray(mstats.winsorize(values[:, i], limits=limits), dtype=np.float64)
            mean = float(np.mean(wins))
            std = float(np.std(wins))
            normalized[:, i] = (wins - mean) / (std + 1e-8)
        return normalized

    def pre_ica_filter_channels(self, signals: np.ndarray) -> np.ndarray:
        """Apply 6th-order paper-style bandpass per channel before ICA."""
        values = np.asarray(signals, dtype=np.float64)
        if values.ndim != 2 or values.shape[0] < 8:
            return values

        low_hz, high_hz = self._safe_band_limits()
        nyquist = 0.5 * self.fs
        wn = [low_hz / nyquist, high_hz / nyquist]
        b, a = cast(
            tuple[np.ndarray, np.ndarray],
            sp_signal.butter(PAPER_FILTER_ORDER, wn, btype="bandpass", output="ba"),
        )
        out = values.copy()
        padlen = min(18, values.shape[0] - 1)
        for i in range(out.shape[1]):
            out[:, i] = sp_signal.filtfilt(b, a, out[:, i], padlen=padlen)
        return out

    def run_fastica(self, mixed_signals: np.ndarray) -> np.ndarray:
        """Separate three source components using FastICA."""
        values = np.asarray(mixed_signals, dtype=np.float64)
        if values.shape[1] != 3:
            raise ValueError("FastICA expects exactly 3 mixed channels")

        # sklearn>=1.3 expects whiten to be a string, while older versions allow True.
        try:
            ica = FastICA(
                n_components=3,
                random_state=42,
                whiten="unit-variance",
                max_iter=1000,
                tol=1e-4,
            )
            return ica.fit_transform(values)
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
            return ica.fit_transform(values)

    def select_primary_component(self, components: np.ndarray) -> np.ndarray:
        """Select the second FastICA component as the primary pulse candidate."""
        values = np.asarray(components, dtype=np.float64)
        if values.ndim != 2 or values.shape[1] < 2:
            raise ValueError("Need at least 2 ICA components to select the second component")
        return values[:, 1]

    def bandpass_filter(self, signal_values: np.ndarray) -> np.ndarray:
        """Apply 6th-order zero-phase Butterworth filter (0.65-4.0 Hz)."""
        values = np.asarray(signal_values, dtype=np.float64)
        if values.size < 8:
            raise ValueError("Signal too short for bandpass filtering")

        low_hz, high_hz = self._safe_band_limits()
        nyquist = 0.5 * self.fs
        low = low_hz / nyquist
        high = high_hz / nyquist

        ba = cast(
            tuple[np.ndarray, np.ndarray],
            sp_signal.butter(PAPER_FILTER_ORDER, [low, high], btype="bandpass", output="ba"),
        )
        b, a = ba
        padlen = min(12, values.size - 1)
        return sp_signal.filtfilt(b, a, values, padlen=padlen)

    @staticmethod
    def trim_edges(signal_values: np.ndarray, fs: float, edge_sec: float = EDGE_TRIM_SEC) -> np.ndarray:
        """Trim filter transients from both edges prior to peak/HRV analysis."""
        values = np.asarray(signal_values, dtype=np.float64)
        trim_n = int(round(edge_sec * fs))
        if trim_n <= 0 or values.size <= (2 * trim_n):
            return values
        return values[trim_n:-trim_n]

    @staticmethod
    def normalize_unit_range(signal_values: np.ndarray) -> np.ndarray:
        """Map pulse signal into [0, 1] for robust peak picking."""
        values = np.asarray(signal_values, dtype=np.float64)
        if values.size == 0:
            return values
        min_v = float(np.min(values))
        max_v = float(np.max(values))
        if max_v - min_v < 1e-12:
            return np.zeros_like(values)
        return (values - min_v) / (max_v - min_v)

    def detect_peaks(self, signal_values: np.ndarray) -> np.ndarray:
        """Detect systolic peaks with a refractory period and adaptive prominence."""
        values = np.asarray(signal_values, dtype=np.float64)
        if values.size < 4:
            return np.array([], dtype=np.int32)

        min_distance = max(1, int(round(0.35 * self.fs)))
        prominence = max(0.02, float(np.std(values) * 0.2))
        peaks, _ = sp_signal.find_peaks(values, distance=min_distance, prominence=prominence)
        return peaks.astype(np.int32)

    def estimate_fft_bpm(self, signal_values: np.ndarray) -> float:
        """Estimate BPM from dominant power spectral peak in 0.65-4.0 Hz band."""
        values = np.asarray(signal_values, dtype=np.float64)
        if values.size < 8:
            return float("nan")

        freqs, psd = sp_signal.welch(values, fs=self.fs, nperseg=min(256, values.size))
        high_hz = min(PAPER_BAND_HIGH_HZ, 0.9 * (0.5 * self.fs))
        band_mask = (freqs >= PAPER_BAND_LOW_HZ) & (freqs <= high_hz)
        if not np.any(band_mask):
            return float("nan")

        band_freqs = freqs[band_mask]
        band_psd = psd[band_mask]
        dom_idx = int(np.argmax(band_psd))
        return float(band_freqs[dom_idx] * 60.0)


class PhysiologyCalculator:
    """Compute HRV and stress/coherence metrics from inter-beat intervals (IBI)."""

    @staticmethod
    def ibi_from_peaks(peak_indices: np.ndarray, fs: float) -> np.ndarray:
        """Convert detected peak indices into IBI sequence in milliseconds."""
        peaks = np.asarray(peak_indices, dtype=np.int64)
        if peaks.size < 2:
            return np.array([], dtype=np.float64)
        ibi_sec = np.diff(peaks) / float(fs)
        return ibi_sec * 1000.0

    @staticmethod
    def heart_rate_bpm(ibi_ms: np.ndarray) -> float:
        """Compute heart rate from mean IBI: BPM = 60 / mean(IBI_seconds)."""
        values = np.asarray(ibi_ms, dtype=np.float64)
        if values.size == 0:
            return float("nan")
        mean_ibi_sec = float(np.mean(values) / 1000.0)
        if mean_ibi_sec <= 0.0:
            return float("nan")
        return float(60.0 / mean_ibi_sec)

    @staticmethod
    def sdnn_ms(ibi_ms: np.ndarray) -> float:
        """Compute SDNN in milliseconds using sample standard deviation."""
        values = np.asarray(ibi_ms, dtype=np.float64)
        if values.size < 2:
            return float("nan")
        return float(np.std(values, ddof=1))

    @staticmethod
    def rmssd_ms(ibi_ms: np.ndarray) -> float:
        """Compute RMSSD in milliseconds from successive IBI differences."""
        values = np.asarray(ibi_ms, dtype=np.float64)
        if values.size < 2:
            return float("nan")
        diffs = np.diff(values)
        if diffs.size == 0:
            return float("nan")
        return float(np.sqrt(np.sum(diffs ** 2) / (values.size - 1)))

    @staticmethod
    def lf_hf_ratio(ibi_ms: np.ndarray) -> float:
        """Compute LF/HF ratio from interpolated IBI tachogram PSD."""
        values = np.asarray(ibi_ms, dtype=np.float64)
        if values.size < 4:
            return float("nan")

        ibi_sec = values / 1000.0
        t_beats = np.cumsum(np.r_[0.0, ibi_sec[:-1]])
        if t_beats[-1] <= 0.0:
            return float("nan")

        fs_interp = 4.0
        t_uniform = np.arange(0.0, t_beats[-1], 1.0 / fs_interp)
        if t_uniform.size < 8:
            return float("nan")

        ibi_interp = np.interp(t_uniform, t_beats, ibi_sec)
        freqs, psd = sp_signal.welch(ibi_interp, fs=fs_interp, nperseg=min(256, ibi_interp.size))

        lf_mask = (freqs >= 0.04) & (freqs < 0.15)
        hf_mask = (freqs >= 0.15) & (freqs <= 0.40)
        if not np.any(lf_mask) or not np.any(hf_mask):
            return float("nan")

        lf_power = float(integrate.trapezoid(psd[lf_mask], freqs[lf_mask]))
        hf_power = float(integrate.trapezoid(psd[hf_mask], freqs[hf_mask]))
        if hf_power <= 1e-12:
            return float("nan")
        return float(lf_power / hf_power)

    @staticmethod
    def baevsky_stress_index(ibi_ms: np.ndarray) -> float:
        """Compute Baevsky Stress Index using 50 ms modal bin amplitude and SDNN."""
        values = np.asarray(ibi_ms, dtype=np.float64)
        if values.size < 2:
            return float("nan")

        sdnn = PhysiologyCalculator.sdnn_ms(values)
        if not np.isfinite(sdnn) or sdnn <= 1e-12:
            return float("nan")

        bin_width = 50.0
        min_v = float(np.min(values))
        max_v = float(np.max(values))
        if max_v - min_v < bin_width:
            mode_val = float(np.mean(values))
            amp_percent = 100.0
        else:
            bins = np.arange(min_v, max_v + bin_width, bin_width)
            hist, edges = np.histogram(values, bins=bins)
            mode_idx = int(np.argmax(hist))
            mode_val = float((edges[mode_idx] + edges[mode_idx + 1]) * 0.5)
            amp_percent = float(hist[mode_idx] / max(1, values.size) * 100.0)

        denominator = 2.0 * mode_val * 3.92 * sdnn
        if denominator <= 1e-12:
            return float("nan")
        return float(amp_percent / denominator)

    @staticmethod
    def heart_coherence(ibi_ms: np.ndarray) -> float:
        """Compute Heart Coherence on interpolated IBI tachogram over 0.04-0.40 Hz."""
        values = np.asarray(ibi_ms, dtype=np.float64)
        if values.size < 4:
            return float("nan")

        ibi_sec = values / 1000.0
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

        band_mask = (freqs >= 0.04) & (freqs <= 0.40)
        if not np.any(band_mask):
            return float("nan")

        band_freqs = freqs[band_mask]
        band_psd = psd[band_mask]
        total_power = float(integrate.trapezoid(band_psd, band_freqs))
        if total_power <= 1e-12:
            return float("nan")

        f0 = float(band_freqs[int(np.argmax(band_psd))])

        peak_mask = (freqs >= (f0 - 0.015)) & (freqs <= (f0 + 0.015))
        peak_power = float(integrate.trapezoid(psd[peak_mask], freqs[peak_mask])) if np.any(peak_mask) else 0.0
        return float(peak_power / total_power)


def create_run_output_dir(base_output_dir: Path) -> Path:
    """Create a unique run folder to avoid overwriting prior outputs."""
    base_output_dir.mkdir(parents=True, exist_ok=True)
    run_name = datetime.now().strftime("run_%Y%m%d_%H%M%S")
    run_dir = base_output_dir / run_name

    counter = 1
    while run_dir.exists():
        run_dir = base_output_dir / f"{run_name}_{counter:02d}"
        counter += 1

    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def load_config(path: Path) -> WebcamConfig:
    """Load YAML settings used by the live authenticity script."""
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)

    return WebcamConfig(
        device_id=int(data["WEBCAM"]["DEVICE_ID"]),
        duration_sec=int(data["WEBCAM"]["DURATION_SEC"]),
        target_fps=int(data["WEBCAM"]["TARGET_FPS"]),
        min_valid_frames=int(data["WEBCAM"]["MIN_VALID_FRAMES"]),
        output_dir=Path(data["RESULTS"]["OUTPUT_DIR"]),
        pulse_plot_name=str(data["RESULTS"]["PULSE_PLOT_NAME"]),
        metrics_json_name=str(data["RESULTS"]["METRICS_JSON_NAME"]),
    )


def save_face_mesh_figure(frame_bgr: np.ndarray, landmarks: np.ndarray, path: Path) -> None:
    """Save a face snapshot with all detected mesh landmarks overlaid."""
    path.parent.mkdir(parents=True, exist_ok=True)
    points = VideoProcessor.normalized_to_pixels(landmarks, frame_bgr.shape)
    vis = frame_bgr.copy()
    for x, y in points:
        cv2.circle(vis, (int(x), int(y)), 1, (0, 255, 255), -1, lineType=cv2.LINE_AA)
    vis_rgb = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.imshow(vis_rgb)
    ax.set_title("Face Mesh Landmark Snapshot")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_roi_highlight_figure(frame_bgr: np.ndarray, landmarks: np.ndarray, path: Path) -> None:
    """Save a snapshot that highlights forehead and cheek ROIs on the face."""
    path.parent.mkdir(parents=True, exist_ok=True)
    masks = VideoProcessor.build_roi_masks(frame_bgr.shape, landmarks)

    union_mask = np.zeros(frame_bgr.shape[:2], dtype=np.uint8)
    for mask in masks:
        union_mask = cv2.bitwise_or(union_mask, mask)

    base = frame_bgr.astype(np.float32)
    dimmed = (base * 0.45).astype(np.uint8)
    out = dimmed.copy()
    out[union_mask > 0] = frame_bgr[union_mask > 0]

    green_overlay = np.zeros_like(out)
    green_overlay[:, :, 1] = 255
    alpha = 0.35
    roi_pixels = union_mask > 0
    blended = cv2.addWeighted(out, 1.0 - alpha, green_overlay, alpha, 0)
    out[roi_pixels] = blended[roi_pixels]

    pts = VideoProcessor.normalized_to_pixels(landmarks, frame_bgr.shape)
    for idx_set in ROI_INDEX_SETS:
        poly = cv2.convexHull(pts[idx_set])
        cv2.polylines(out, [poly], isClosed=True, color=(0, 255, 255), thickness=2, lineType=cv2.LINE_AA)

    out_rgb = cv2.cvtColor(out, cv2.COLOR_BGR2RGB)
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.imshow(out_rgb)
    ax.set_title("Focused rPPG Regions (Forehead + Cheeks)")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_multi_pane_figure(
    grgb_norm: np.ndarray,
    ica_component: np.ndarray,
    pulse_filtered: np.ndarray,
    peak_indices: np.ndarray,
    fs: float,
    path: Path,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Save a 4-panel diagnostics figure for GRGB, ICA, pulse, and PSD."""
    path.parent.mkdir(parents=True, exist_ok=True)
    t = np.arange(pulse_filtered.size, dtype=np.float64) / fs

    freqs, psd = sp_signal.welch(pulse_filtered, fs=fs, nperseg=min(256, pulse_filtered.size))
    band_mask = (freqs >= 0.75) & (freqs <= 2.5)
    dom_freq = float("nan")
    if np.any(band_mask):
        band_freqs = freqs[band_mask]
        band_psd = psd[band_mask]
        dom_freq = float(band_freqs[int(np.argmax(band_psd))])

    fig, axes = plt.subplots(4, 1, figsize=(13, 11), sharex=False)

    axes[0].plot(t, grgb_norm[:, 0], color="#1d3557", linewidth=1.1, label="Forehead")
    axes[0].plot(t, grgb_norm[:, 1], color="#2a9d8f", linewidth=1.1, label="Left Cheek")
    axes[0].plot(t, grgb_norm[:, 2], color="#e76f51", linewidth=1.1, label="Right Cheek")
    axes[0].set_title("Normalized GRGB Signals")
    axes[0].set_ylabel("Z-score")
    axes[0].legend(loc="upper right")

    axes[1].plot(t, ica_component, color="#5f0f40", linewidth=1.2)
    axes[1].set_title("Selected ICA Component (Component 2)")
    axes[1].set_ylabel("Amplitude")

    axes[2].plot(t, pulse_filtered, color="#0f4c5c", linewidth=1.4, label="Filtered Pulse")
    if peak_indices.size > 0:
        axes[2].scatter(t[peak_indices], pulse_filtered[peak_indices], color="#d62828", s=20, label="Systolic Peaks")
    axes[2].set_title("Final Filtered Pulse With Peaks")
    axes[2].set_ylabel("Amplitude")
    axes[2].legend(loc="upper right")

    axes[3].plot(freqs, psd, color="#003049", linewidth=1.4)
    axes[3].axvspan(0.75, 2.5, color="#fcbf49", alpha=0.25, label="45-150 BPM")
    if np.isfinite(dom_freq):
        axes[3].axvline(dom_freq, color="#d62828", linestyle="--", linewidth=1.2, label=f"Dominant HR: {dom_freq * 60.0:.1f} BPM")
    axes[3].set_title("Frequency Spectrum (PSD)")
    axes[3].set_xlabel("Frequency (Hz)")
    axes[3].set_ylabel("Power")
    axes[3].legend(loc="upper right")

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return dom_freq * 60.0 if np.isfinite(dom_freq) else float("nan"), freqs, psd


def save_pulse_overlay_video(
    frames_bgr: list[np.ndarray],
    landmarks_seq: list[np.ndarray],
    pulse_values: np.ndarray,
    fs: float,
    path: Path,
    bpm_text: float,
) -> None:
    """Save debug video where ROI intensity tracks normalized pulse amplitude."""
    if not frames_bgr or not landmarks_seq:
        return

    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames_bgr[0].shape[:2]
    fourcc = cv2.VideoWriter.fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, float(max(1.0, fs)), (w, h))
    if not writer.isOpened():
        raise RuntimeError(f"Unable to open video writer for {path}")

    pulse_arr = np.asarray(pulse_values, dtype=np.float64)
    if pulse_arr.size == 0:
        writer.release()
        return

    n = min(len(frames_bgr), len(landmarks_seq))
    if pulse_arr.size != n:
        old_idx = np.linspace(0.0, 1.0, pulse_arr.size)
        new_idx = np.linspace(0.0, 1.0, n)
        pulse_arr = np.interp(new_idx, old_idx, pulse_arr)

    for i in range(n):
        frame = frames_bgr[i].copy()
        masks = VideoProcessor.build_roi_masks(frame.shape, landmarks_seq[i])
        union_mask = np.zeros(frame.shape[:2], dtype=np.uint8)
        for m in masks:
            union_mask = cv2.bitwise_or(union_mask, m)

        alpha = float(np.clip(0.15 + 0.55 * pulse_arr[i], 0.0, 0.8))
        green_layer = np.zeros_like(frame)
        green_layer[:, :, 1] = 255
        mixed = cv2.addWeighted(frame, 1.0 - alpha, green_layer, alpha, 0)
        roi_pixels = union_mask > 0
        frame[roi_pixels] = mixed[roi_pixels]

        cv2.putText(
            frame,
            f"Pulse Overlay | BPM {bpm_text:.1f}",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (255, 255, 255),
            2,
            lineType=cv2.LINE_AA,
        )
        writer.write(frame)

    writer.release()


def compute_confidence_label(peak_bpm: float, fft_bpm: float) -> tuple[float, str]:
    """Label confidence using relative BPM difference between peak and FFT estimates."""
    if not np.isfinite(peak_bpm) or not np.isfinite(fft_bpm):
        return float("inf"), "Low Confidence"

    ratio = abs(fft_bpm - peak_bpm) / max(fft_bpm, peak_bpm, 1e-8)
    return float(ratio), "Low Confidence" if ratio > 0.10 else "High Confidence"


def aggregate_non_overlapping_windows(
    grgb_values: np.ndarray,
    extractor: SignalExtractor,
    fs: float,
) -> dict[str, float]:
    """Compute paper-style final metrics from non-overlapping 10-second windows."""
    values = np.asarray(grgb_values, dtype=np.float64)
    win_len = int(round(PAPER_WINDOW_SEC * fs))
    if values.ndim != 2 or win_len < 10 or values.shape[0] < win_len:
        return {
            "heart_rate_bpm": float("nan"),
            "fft_bpm": float("nan"),
            "sdnn_ms": float("nan"),
            "rmssd_ms": float("nan"),
            "lf_hf_ratio": float("nan"),
            "baevsky_stress_index": float("nan"),
            "heart_coherence": float("nan"),
            "window_count": 0.0,
        }

    rows: list[dict[str, float]] = []
    for start in range(0, values.shape[0] - win_len + 1, win_len):
        stop = start + win_len
        window = values[start:stop]
        try:
            w_norm = extractor.winsorize_then_zscore(window)
            w_filt = extractor.pre_ica_filter_channels(w_norm)
            w_final = extractor.winsorize_then_zscore(w_filt)
            comps = extractor.run_fastica(w_final)
            pulse_ica = extractor.select_primary_component(comps)
            pulse_filtered = extractor.bandpass_filter(pulse_ica)
            pulse_unit = extractor.normalize_unit_range(pulse_filtered)
            peaks = extractor.detect_peaks(pulse_unit)
            ibi_ms = PhysiologyCalculator.ibi_from_peaks(peaks, fs)

            rows.append(
                {
                    "heart_rate_bpm": PhysiologyCalculator.heart_rate_bpm(ibi_ms),
                    "fft_bpm": extractor.estimate_fft_bpm(pulse_unit),
                    "sdnn_ms": PhysiologyCalculator.sdnn_ms(ibi_ms),
                    "rmssd_ms": PhysiologyCalculator.rmssd_ms(ibi_ms),
                    "lf_hf_ratio": PhysiologyCalculator.lf_hf_ratio(ibi_ms),
                    "baevsky_stress_index": PhysiologyCalculator.baevsky_stress_index(ibi_ms),
                    "heart_coherence": PhysiologyCalculator.heart_coherence(ibi_ms),
                }
            )
        except Exception:
            continue

    if not rows:
        return {
            "heart_rate_bpm": float("nan"),
            "fft_bpm": float("nan"),
            "sdnn_ms": float("nan"),
            "rmssd_ms": float("nan"),
            "lf_hf_ratio": float("nan"),
            "baevsky_stress_index": float("nan"),
            "heart_coherence": float("nan"),
            "window_count": 0.0,
        }

    def med(key: str) -> float:
        arr = np.asarray([float(r[key]) for r in rows], dtype=np.float64)
        valid = arr[np.isfinite(arr)]
        if valid.size == 0:
            return float("nan")
        return float(np.median(valid))

    return {
        "heart_rate_bpm": med("heart_rate_bpm"),
        "fft_bpm": med("fft_bpm"),
        "sdnn_ms": med("sdnn_ms"),
        "rmssd_ms": med("rmssd_ms"),
        "lf_hf_ratio": med("lf_hf_ratio"),
        "baevsky_stress_index": med("baevsky_stress_index"),
        "heart_coherence": med("heart_coherence"),
        "window_count": float(len(rows)),
    }


def main() -> None:
    """Run webcam capture, SerenePulse signal extraction, and metric export."""
    cfg = load_config(Path("config_unsupervised.yaml"))
    cfg.duration_sec = max(cfg.duration_sec, 60)

    run_output_dir = create_run_output_dir(cfg.output_dir)

    video = VideoProcessor(cfg.device_id, cfg.duration_sec, cfg.target_fps)
    frames_bgr, measured_fs = video.capture()

    min_capture_frames = max(cfg.min_valid_frames, int(round(measured_fs * cfg.duration_sec * 0.9)))
    if len(frames_bgr) < min_capture_frames:
        raise RuntimeError(
            f"Insufficient captured frames ({len(frames_bgr)}). "
            f"Need at least {min_capture_frames} for stable analysis at measured FPS {measured_fs:.2f}."
        )

    tracker = FaceTracker()
    try:
        roi_rgb_means, valid_frames_bgr, valid_landmarks = video.extract_roi_means(frames_bgr, tracker)
    finally:
        tracker.close()

    min_roi_frames = max(cfg.min_valid_frames, int(round(measured_fs * (cfg.duration_sec - 4) * 0.6)))
    if roi_rgb_means.shape[0] < min_roi_frames:
        raise RuntimeError(
            f"Insufficient valid face-tracked frames ({roi_rgb_means.shape[0]}). "
            f"Need at least {min_roi_frames} valid ROI frames. "
            "Try improving lighting and reducing head movement."
        )

    # Use only the latest fixed-size frame buffer for downstream signal processing.
    if roi_rgb_means.shape[0] < CALC_BUFFER_FRAMES:
        raise RuntimeError(
            f"Need at least {CALC_BUFFER_FRAMES} valid ROI frames for buffer-based processing. "
            f"Got {roi_rgb_means.shape[0]} frames."
        )

    roi_rgb_means = roi_rgb_means[-CALC_BUFFER_FRAMES:]
    valid_frames_bgr = valid_frames_bgr[-CALC_BUFFER_FRAMES:]
    valid_landmarks = valid_landmarks[-CALC_BUFFER_FRAMES:]

    fs = float(min(max(measured_fs, 20.0), 60.0))
    extractor = SignalExtractor(fs)

    grgb = extractor.compute_grgb_ratio(roi_rgb_means)
    grgb_norm = extractor.winsorize_then_zscore(grgb)
    grgb_pre_ica = extractor.pre_ica_filter_channels(grgb_norm)
    grgb_for_ica = extractor.winsorize_then_zscore(grgb_pre_ica)
    ica_components = extractor.run_fastica(grgb_for_ica)
    pulse_ica = extractor.select_primary_component(ica_components)
    pulse_filtered = extractor.bandpass_filter(pulse_ica)

    pulse_trim = extractor.trim_edges(pulse_filtered, fs, edge_sec=EDGE_TRIM_SEC)
    grgb_trim = extractor.trim_edges(grgb_for_ica, fs, edge_sec=EDGE_TRIM_SEC)
    ica_trim = extractor.trim_edges(pulse_ica, fs, edge_sec=EDGE_TRIM_SEC)

    pulse_analysis = extractor.normalize_unit_range(pulse_trim)
    if pulse_analysis.size < 4:
        # For very short frame buffers, fall back to untrimmed filtered signal.
        pulse_analysis = extractor.normalize_unit_range(pulse_filtered)
    if pulse_analysis.size < 4:
        raise RuntimeError("Signal too short after buffer selection; increase CALC_BUFFER_FRAMES.")

    peak_indices = extractor.detect_peaks(pulse_analysis)
    ibi_ms = PhysiologyCalculator.ibi_from_peaks(peak_indices, fs)

    paper_batch = aggregate_non_overlapping_windows(grgb_for_ica, extractor, fs)

    peak_bpm = paper_batch["heart_rate_bpm"] if np.isfinite(paper_batch["heart_rate_bpm"]) else PhysiologyCalculator.heart_rate_bpm(ibi_ms)
    fft_bpm = paper_batch["fft_bpm"] if np.isfinite(paper_batch["fft_bpm"]) else extractor.estimate_fft_bpm(pulse_analysis)
    bpm_ratio, confidence_label = compute_confidence_label(peak_bpm, fft_bpm)

    sdnn = paper_batch["sdnn_ms"] if np.isfinite(paper_batch["sdnn_ms"]) else PhysiologyCalculator.sdnn_ms(ibi_ms)
    rmssd = paper_batch["rmssd_ms"] if np.isfinite(paper_batch["rmssd_ms"]) else PhysiologyCalculator.rmssd_ms(ibi_ms)
    lf_hf = paper_batch["lf_hf_ratio"] if np.isfinite(paper_batch["lf_hf_ratio"]) else PhysiologyCalculator.lf_hf_ratio(ibi_ms)
    bsi = paper_batch["baevsky_stress_index"] if np.isfinite(paper_batch["baevsky_stress_index"]) else PhysiologyCalculator.baevsky_stress_index(ibi_ms)
    coherence = paper_batch["heart_coherence"] if np.isfinite(paper_batch["heart_coherence"]) else PhysiologyCalculator.heart_coherence(ibi_ms)

    representative_idx = len(valid_frames_bgr) // 2
    mesh_path = run_output_dir / "face_mesh.png"
    roi_highlight_path = run_output_dir / "roi_highlight.png"
    pulse_overlay_video_path = run_output_dir / "pulse_overlay.mp4"
    multipane_path = run_output_dir / cfg.pulse_plot_name

    save_face_mesh_figure(valid_frames_bgr[representative_idx], valid_landmarks[representative_idx], mesh_path)
    save_roi_highlight_figure(valid_frames_bgr[representative_idx], valid_landmarks[representative_idx], roi_highlight_path)

    pane_fft_bpm, freqs, psd = save_multi_pane_figure(
        grgb_trim,
        ica_trim,
        pulse_analysis,
        peak_indices,
        fs,
        multipane_path,
    )

    trim_n = int(round(EDGE_TRIM_SEC * fs))
    if 0 < trim_n < len(valid_frames_bgr) // 2:
        overlay_frames = valid_frames_bgr[trim_n:-trim_n]
        overlay_landmarks = valid_landmarks[trim_n:-trim_n]
    else:
        overlay_frames = valid_frames_bgr
        overlay_landmarks = valid_landmarks

    save_pulse_overlay_video(
        overlay_frames,
        overlay_landmarks,
        pulse_analysis,
        fs,
        pulse_overlay_video_path,
        peak_bpm if np.isfinite(peak_bpm) else 0.0,
    )

    summary = {
        "measured_fs": measured_fs,
        "analysis_fs": fs,
        "capture_duration_sec": cfg.duration_sec,
        "captured_frames": len(frames_bgr),
        "valid_roi_frames": int(roi_rgb_means.shape[0]),
        "calculation_buffer_frames": CALC_BUFFER_FRAMES,
        "heart_rate_bpm": peak_bpm,
        "peak_bpm": peak_bpm,
        "fft_bpm": fft_bpm,
        "fft_bpm_from_multipane_psd": pane_fft_bpm,
        "bpm_relative_difference": bpm_ratio,
        "confidence_label": confidence_label,
        "sdnn_ms": sdnn,
        "rmssd_ms": rmssd,
        "lf_hf_ratio": lf_hf,
        "baevsky_stress_index": bsi,
        "heart_coherence": coherence,
        "paper_window_mode": "non_overlapping_10s",
        "paper_window_count": int(round(paper_batch["window_count"])),
        "ibi_ms": ibi_ms.tolist(),
        "detected_peaks": peak_indices.tolist(),
        "psd_frequency_hz": freqs.tolist(),
        "psd_power": psd.tolist(),
        "run_output_dir": str(run_output_dir),
        "multipane_plot": str(multipane_path),
        "face_mesh_plot": str(mesh_path),
        "roi_highlight_plot": str(roi_highlight_path),
        "pulse_overlay_video": str(pulse_overlay_video_path),
    }

    summary_path = run_output_dir / cfg.metrics_json_name
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    print("Authenticity test complete")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
