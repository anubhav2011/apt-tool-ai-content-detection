# detection_service.py
"""
Detection Service — Gaze detection, head pose estimation, violation tracking.

Architecture (v3.0 — pluggable detection clients):
  - Per-frame detection is fully delegated to a ``BaseDetectionClient``
    implementation selected at startup via the ``DETECTION_CLIENT`` env var.
  - Supported values: ``mediapipe`` (default), ``intel``.
  - All higher-level logic (ViolationTracker, TVT, velocity histories,
    hysteresis, gap-bridging, head-gated gaze, safe-look suppression) lives here.
  - Swapping backends requires only an env-var change; no code edits needed.
"""

import os
import numpy as np
from collections import deque
import math
from collections import Counter
from typing import Any, Dict, List, Literal, Optional, Tuple

from numpy.typing import NDArray

from .base_proctoring_processing_service import BaseService
from app.client.detection import get_detection_client
from app.client.detection.face_tracking.intel_client import classify_velocity
from app.utils.logger import debug_logger


def _face_missing_segment_cap_sec(config) -> float:
    """
    Max wall-clock length for one emitted face_missing row (kill-switch & duration cap).
    TRACKER_MAX_ACTIVE_SEC <= 0 falls back — disabling the cap lets a bogus open span reach EOF (~full video duration).
    """
    raw = float(getattr(config, "FACE_MISSING_TRACKER_MAX_ACTIVE_SEC", 0.0) or 0.0)
    if raw > 0.0:
        return raw
    return float(getattr(config, "FACE_MISSING_FALLBACK_SEGMENT_BOUND_SEC", 60.0) or 60.0)


def _head_motion_context(
        abs_yaw_deg: float,
        abs_pitch_deg: float,
        stable_yaw: float,
        stable_pitch: float,
        active_yaw: float,
        active_pitch: float,
) -> Literal["STABLE", "ACTIVE", "EXTREME"]:
    """
    Motion envelope classifier: stable (tracking) vs moderate head motion vs extreme pose.

    Stable uses the same limits as directional head thresholds; ACTIVE is an outer envelope;
    EXTREME is everything beyond ACTIVE on either axis.
    """
    ay = abs(float(abs_yaw_deg))
    ap = abs(float(abs_pitch_deg))
    if ay < stable_yaw and ap < stable_pitch:
        return "STABLE"
    if ay < active_yaw and ap < active_pitch:
        return "ACTIVE"
    return "EXTREME"


def _infer_face_detector_confidence(frame_result: Dict[str, Any]) -> float:
    """
    Proxy for SSD-style face presence when the active client omits
    ``face_detector_confidence`` (e.g. MediaPipe two-pass path). Uses head/gaze
    signals and occlusion — not a binary 0/0.9 — so the face-missing FSM can
    smooth and recover realistically.
    """
    nf = int(frame_result.get("num_faces", 0) or 0)
    if nf <= 0:
        return 0.0
    hc = float(frame_result.get("head_confidence") or 0.0)
    gc = float(frame_result.get("gaze_confidence") or 0.0)
    occ = float(np.clip(float(frame_result.get("occlusion_ratio") or 0.0), 0.0, 1.0))
    visibility = float(np.clip(1.0 - occ, 0.0, 1.0))
    yaw = frame_result.get("yaw")
    pitch = frame_result.get("pitch")
    gh = frame_result.get("gaze_h")
    gv = frame_result.get("gaze_v")
    pose_sig = max(hc, 0.0) if (yaw is not None or pitch is not None) else 0.0
    gaze_sig = max(gc, 0.0) if (gh is not None and gv is not None) else 0.0
    blended = (
            0.28 * visibility
            + 0.42 * max(pose_sig, gaze_sig)
            + 0.18 * pose_sig
            + 0.12 * gaze_sig
    )
    return float(np.clip(blended, 0.0, 1.0))


# ======================================================================
# DetectionService
# ======================================================================

class DetectionService(BaseService):
    """
    Orchestrates per-frame detection via a pluggable client and feeds
    results into the ViolationTracker state machine.

    The active detection backend is chosen by the ``DETECTION_CLIENT``
    environment variable (default: ``mediapipe``).
    """

    def __init__(self, config) -> None:
        super().__init__(config)

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------

    def _setup(self) -> None:
        c = self.config

        # ── Detection client (pluggable backend) ──────────────────────
        self._detection_client = get_detection_client(c)

        # ── Motion history — (timestamp, angle) pairs per stream (alignment-safe). ───
        self.yaw_history = deque(maxlen=c.VELOCITY_HISTORY_SIZE)
        self.pitch_history = deque(maxlen=c.VELOCITY_HISTORY_SIZE)
        self.eye_angle_history = deque(maxlen=c.VELOCITY_HISTORY_SIZE)

        # ── Violation tracker ─────────────────────────────────────────
        self.violation_tracker = ViolationTracker(self.config)

        # ── Eye movement detector (Intel gaze-vector FSM) ──────────────
        self.eye_detector = EyeMovementDetector(self.config)

    # ------------------------------------------------------------------
    # Gaze detection — delegates to client
    # ------------------------------------------------------------------

    def detect_gaze(self, frame: NDArray[np.uint8]) -> Tuple[
        Optional[float], Optional[float], int,
        Optional[Tuple[float, float]], float, float,
    ]:
        return self._detection_client.detect_gaze(frame)

    # ------------------------------------------------------------------
    # Head pose detection — delegates to client
    # ------------------------------------------------------------------

    def detect_head_pose(
            self, frame: NDArray[np.uint8]
    ) -> Tuple[Optional[float], Optional[float], Optional[float], float]:
        return self._detection_client.detect_head_pose(frame)

    def detect_frame(
            self, frame: NDArray[np.uint8], timestamp: float,
    ) -> Dict[str, Any]:
        """Single-pass inference when backend supports ``detect_frame``; else merges gaze + head."""
        client = self._detection_client
        if hasattr(client, "detect_frame"):
            setattr(client, "_frame_timestamp", float(timestamp))
            res = client.detect_frame(frame, float(timestamp))
            if "face_detector_confidence" not in res or res.get("face_detector_confidence") is None:
                res["face_detector_confidence"] = _infer_face_detector_confidence(res)
            return res

        gaze_h, gaze_v, num_faces, _bbox, gaze_conf, occ = client.detect_gaze(frame)
        yaw, pitch, roll, head_conf = client.detect_head_pose(frame)
        merged = {
            "num_faces": num_faces,
            "yaw": yaw,
            "pitch": pitch,
            "roll": roll,
            "gaze_h": gaze_h,
            "gaze_v": gaze_v,
            "head_confidence": float(head_conf),
            "gaze_confidence": float(gaze_conf),
            "bbox_center": _bbox,
            "occlusion_ratio": float(occ),
        }
        merged["face_detector_confidence"] = _infer_face_detector_confidence(merged)
        return merged

    # ------------------------------------------------------------------
    # Violation update
    # ------------------------------------------------------------------

    def update_violations_from_result(
            self,
            timestamp: float,
            frame_result: Dict[str, Any],
            thresholds: Dict[str, float],
    ) -> None:
        yaw = frame_result.get("yaw")
        pitch = frame_result.get("pitch")
        gaze_h = frame_result.get("gaze_h")
        gaze_v = frame_result.get("gaze_v")
        gaze_confidence = frame_result.get("gaze_confidence", 0.0)

        if yaw is not None:
            self.yaw_history.append((float(timestamp), float(yaw)))
        if pitch is not None:
            self.pitch_history.append((float(timestamp), float(pitch)))
        if gaze_h is not None and gaze_v is not None:
            self.eye_angle_history.append((
                float(timestamp),
                float(np.sqrt(gaze_h ** 2 + gaze_v ** 2)),
            ))

        self.violation_tracker.update(
            timestamp,
            frame_result,
            thresholds,
            self.yaw_history,
            self.pitch_history,
            self.eye_angle_history,
        )

        # Update eye detector with gaze vector and head magnitude
        # Convert gaze angles (degrees) to 3D vector format
        if gaze_h is not None and gaze_v is not None:
            # Construct 3D gaze vector from angles
            # gaze_h = horizontal angle (yaw), gaze_v = vertical angle (pitch)
            # Convert to radians for vector calculation
            h_rad = math.radians(float(gaze_h))
            v_rad = math.radians(float(gaze_v))

            # Standard gaze vector: (sin(h)*cos(v), sin(v), cos(h)*cos(v))
            gaze_vector = (
                math.sin(h_rad) * math.cos(v_rad),
                math.sin(v_rad),
                math.cos(h_rad) * math.cos(v_rad),
            )
        else:
            gaze_vector = None

        # Calculate head magnitude for head compensation
        if yaw is not None and pitch is not None:
            head_magnitude = math.sqrt(float(yaw) ** 2 + float(pitch) ** 2)
        else:
            head_magnitude = 0.0

        # Store head magnitude for use in effective_eye calculation
        self.eye_detector._current_head_magnitude = float(head_magnitude)

        self.eye_detector.update(
            gaze_vector=gaze_vector,
            timestamp=float(timestamp),
            model_confidence=float(gaze_confidence),
        )

    def update_violations(
            self,
            timestamp: float,
            gaze_h: Optional[float],
            gaze_v: Optional[float],
            yaw: Optional[float],
            pitch: Optional[float],
            roll: Optional[float],
            num_faces: int,
            thresholds: Dict[str, float],
            gaze_confidence: float = 0.0,
            head_confidence: float = 0.0,
            occlusion_ratio: float = 0.0,
    ) -> None:
        frame_result = {
            "num_faces": num_faces,
            "yaw": yaw,
            "pitch": pitch,
            "roll": roll,
            "gaze_h": gaze_h,
            "gaze_v": gaze_v,
            "head_confidence": float(head_confidence),
            "gaze_confidence": float(gaze_confidence),
            "bbox_center": None,
            "occlusion_ratio": float(occlusion_ratio),
        }
        self.update_violations_from_result(timestamp, frame_result, thresholds)

    # ------------------------------------------------------------------
    # Accessors
    # ------------------------------------------------------------------

    def get_counts(self) -> Dict[str, int]:
        return self.violation_tracker.get_counts()

    def get_all_timestamps(self) -> Dict[str, List[float]]:
        return {k: self.violation_tracker.get_timestamps(k)
                for k in self.violation_tracker.counts}

    def get_all_max_intensities(self) -> Dict[str, float]:
        return self.violation_tracker.max_intensities.copy()

    def get_violation_events(self) -> List[Dict]:
        violation_events = self.violation_tracker.get_all_events()
        eye_events = self.eye_detector.events

        # Combine and sort by timestamp
        all_events = violation_events + eye_events
        return sorted(all_events, key=lambda x: x.get("timestamp", 0))

    def cleanup(self) -> None:
        # Delegate native-resource cleanup to the active detection client
        client = getattr(self, "_detection_client", None)
        if client is not None:
            try:
                client.cleanup()
            except Exception:
                pass
        self.violation_tracker.finalize()
        self.violation_tracker.reset_face_conf_tracking()
        # Finalize eye detector to flush open events at end of video
        self.eye_detector.finalize()


# ======================================================================
# EyeMovementDetector (Intel gaze-vector temporal FSM)
# ======================================================================

class EyeMovementDetector:
    """
    Stateful eye-movement detector driven by Intel gaze-estimation *vector* output.

    IMPORTANT:
    - Emits events only when the FSM closes (no per-frame rows).
    - Uses angle-based intensity in degrees (not binary).
    - Gap-bridges short dropouts to avoid fragmenting events.
    """

    _IDLE = "IDLE"
    _ACTIVE = "ACTIVE"
    _GAP = "GAP"

    def __init__(self, config: Any) -> None:
        self.config = config

        # EMA state
        self.prev_yaw: Optional[float] = None
        self.prev_pitch: Optional[float] = None
        self.prev_raw_intensity: Optional[float] = None  # Track previous intensity for velocity calc

        # FSM state
        self.state: str = EyeMovementDetector._IDLE
        self.start_time: Optional[float] = None
        self.last_seen_time: Optional[float] = None
        self.gap_start_time: Optional[float] = None
        self.max_intensity: float = 0.0
        self.start_intensity: Optional[float] = None
        self.direction_accumulator: List[str] = []
        self._conf_sum: float = 0.0
        self._conf_n: int = 0
        self._intensity_samples: List[float] = []  # Track all intensity samples
        self._velocity_samples: List[float] = []  # Track velocity samples

        # Output
        self.events: List[Dict[str, Any]] = []
        self._last_emitted_ts: Optional[float] = None

        # Tunables (final industry sweet spot for Intel models)
        self.alpha: float = float(getattr(config, "EYE_MOVEMENT_EMA_ALPHA", 0.6) or 0.6)
        # START threshold: 12° (Intel models work well here)
        self.eye_threshold_deg: float = float(
            getattr(config, "EYE_MOVEMENT_THRESHOLD_DEG", 12.0) or 12.0
        )
        # END threshold: 8° (hysteresis prevents flickering)
        self.eye_end_threshold_deg: float = float(
            getattr(config, "EYE_MOVEMENT_END_THRESHOLD_DEG", 8.0) or 8.0
        )
        # Minimum duration: 0.3s (captures real behavior, filters spikes)
        self.min_duration_sec: float = float(
            getattr(config, "EYE_MOVEMENT_MIN_DURATION_SEC", 0.3) or 0.3
        )
        # Gap tolerance: 0.2s (smooth gap handling)
        self.gap_tolerance_sec: float = float(
            getattr(config, "EYE_MOVEMENT_GAP_TOLERANCE_SEC", 0.2) or 0.2
        )
        # Minimum confidence: 0.6 (Intel models unreliable below this)
        self.min_confidence: float = float(
            getattr(config, "EYE_MOVEMENT_MIN_CONFIDENCE", 0.6) or 0.6
        )
        # Minimum velocity: 15°/s (removes slow drift, keeps intentional movement)
        self.min_velocity_deg_per_sec: float = float(
            getattr(config, "EYE_MOVEMENT_MIN_VELOCITY_DEG_PER_SEC", 15.0) or 15.0
        )
        # Head compensation: 0.5 (effective_eye = gaze - head×factor)
        self.head_compensation_factor: float = float(
            getattr(config, "EYE_HEAD_COMPENSATION_FACTOR", 0.5) or 0.5
        )
        # Cooldown: 0.2s (stops rapid splitting)
        self.cooldown_sec: float = float(
            getattr(config, "EYE_MOVEMENT_COOLDOWN_SEC", 0.2) or 0.2
        )
        # Smoothing window: 5 frames
        self.smoothing_frames: int = int(getattr(config, "EYE_MOVEMENT_SMOOTHING_FRAMES", 5) or 5)
        # Last event close time for cooldown enforcement
        self._last_close_time: Optional[float] = None

    def estimate_intensity_deg(
            self,
            *,
            gaze_vector: Optional[Tuple[float, float, float]],
            model_confidence: float,
    ) -> Optional[float]:
        """
        Per-frame intensity estimate (degrees) - raw measurement without clamping.
        Returns None when the observation should be treated as inactive.
        """
        if gaze_vector is None:
            return None
        conf = float(model_confidence or 0.0)
        if conf + 1e-9 < float(self.min_confidence):
            return None
        try:
            gx, gy, gz = float(gaze_vector[0]), float(gaze_vector[1]), float(gaze_vector[2])
        except Exception:
            return None
        n = math.sqrt(gx * gx + gy * gy + gz * gz)
        if not (n > 1e-9) or not math.isfinite(n):
            return None
        gx /= n
        gy /= n
        gz /= n
        if gz < 0.0:
            gx, gy, gz = -gx, -gy, -gz
        yaw = math.degrees(math.atan2(gx, gz))
        pitch = math.degrees(math.atan2(gy, gz))
        # Return raw intensity without clamping for accurate measurements
        return float(max(abs(float(yaw)), abs(float(pitch))))

    def _reset_event(self) -> None:
        self.state = EyeMovementDetector._IDLE
        self.start_time = None
        self.last_seen_time = None
        self.gap_start_time = None
        self.max_intensity = 0.0
        self.start_intensity = None
        self.direction_accumulator = []
        self._conf_sum = 0.0
        self._conf_n = 0
        self._intensity_samples = []
        self._velocity_samples = []

    @staticmethod
    def _most_frequent(values: List[str]) -> str:
        if not values:
            return ""
        c = Counter(values)
        # deterministic tie-break: lexicographic
        return sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]

    @staticmethod
    def _velocity_label_from_intensity(max_intensity: float) -> str:
        mi = float(max_intensity or 0.0)
        if mi < 15.0:
            return "slow"
        if mi < 25.0:
            return "moderate"
        return "rapid"

    def _calculate_proper_intensity(self, duration: float) -> float:
        """
        Calculate intensity in degrees - returns the average gaze magnitude
        at which the eye movement crossed the threshold.

        Returns the actual degree measurement, not normalized.
        This represents at which degree the eye crossed the capture threshold.
        """
        if not self._intensity_samples:
            return 0.0

        # Return average of collected intensity samples in raw degrees
        avg_magnitude = sum(self._intensity_samples) / len(self._intensity_samples)

        # Return raw degrees, rounded to 2 decimal places
        return round(float(avg_magnitude), 2)

    def _emit_if_valid(self) -> None:
        if self.start_time is None or self.last_seen_time is None:
            self._reset_event()
            return

        end_time = float(self.last_seen_time)
        start_time = float(self.start_time)
        if end_time < start_time:
            end_time = start_time
        duration = end_time - start_time
        if duration + 1e-9 < float(self.min_duration_sec):
            self._reset_event()
            return

        final_direction = self._most_frequent(self.direction_accumulator)
        if not final_direction:
            self._reset_event()
            return

        conf_avg = float(self._conf_sum / max(1, int(self._conf_n)))
        velocity_label = self._velocity_label_from_intensity(self.max_intensity)

        # Calculate proper intensity using composite metric
        calculated_intensity = self._calculate_proper_intensity(duration)

        # Ensure monotonic stored timestamps (avoid duplicate DB rows downstream).
        ts_out = round(start_time, 2)
        if self._last_emitted_ts is not None and ts_out <= float(self._last_emitted_ts) + 1e-9:
            ts_out = round(float(self._last_emitted_ts) + 0.01, 2)
        self._last_emitted_ts = float(ts_out)

        self.events.append({
            "type": "eye_movement",
            "timestamp": ts_out,
            "duration": round(duration, 2),
            "direction": final_direction,
            # Intensity stored in degrees at which threshold was crossed
            "intensity": calculated_intensity,
            "confidence": round(conf_avg, 3),
            "velocity": velocity_label,
            "velocity_label": velocity_label,
            "velocity_deg_s": 0.0,
        })

        self._reset_event()

    def update(
            self,
            *,
            gaze_vector: Optional[Tuple[float, float, float]],
            timestamp: float,
            model_confidence: float,
    ) -> None:
        """
        Process one frame worth of gaze vector output.

        Must be called once per decoded frame (>= 20 FPS recommended) *after* gaze_vector exists.
        """
        ts = float(timestamp)
        if gaze_vector is None:
            # treat as "not active" observation for FSM gap handling
            self._tick_inactive(ts)
            return
        conf = float(model_confidence or 0.0)
        if conf + 1e-9 < float(self.min_confidence):
            # Low-confidence gaze estimates are noisy; treat as inactive for this frame.
            self._tick_inactive(ts)
            return

        try:
            gx, gy, gz = float(gaze_vector[0]), float(gaze_vector[1]), float(gaze_vector[2])
        except Exception:
            self._tick_inactive(ts)
            return

        # STEP 1: normalize gaze vector (Intel may return non-unit vectors)
        n = math.sqrt(gx * gx + gy * gy + gz * gz)
        if not (n > 1e-9) or not math.isfinite(n):
            self._tick_inactive(ts)
            return
        gx /= n
        gy /= n
        gz /= n

        # Keep gaze in the forward hemisphere; backward vectors yield ~180° via atan2.
        if gz < 0.0:
            gx, gy, gz = -gx, -gy, -gz

        # STEP 2: gaze vector -> angles (degrees) (non-negotiable formula)
        yaw = math.degrees(math.atan2(gx, gz))
        pitch = math.degrees(math.atan2(gy, gz))

        # STEP 3: Smooth angles (EMA)
        a = float(self.alpha)
        if self.prev_yaw is None or self.prev_pitch is None:
            smooth_yaw = float(yaw)
            smooth_pitch = float(pitch)
        else:
            smooth_yaw = a * float(yaw) + (1.0 - a) * float(self.prev_yaw)
            smooth_pitch = a * float(pitch) + (1.0 - a) * float(self.prev_pitch)
        self.prev_yaw = float(smooth_yaw)
        self.prev_pitch = float(smooth_pitch)

        # STEP 4: intensity + direction (track raw intensity for storage)
        raw_intensity = max(abs(float(smooth_yaw)), abs(float(smooth_pitch)))
        if abs(float(smooth_yaw)) > abs(float(smooth_pitch)):
            direction = "right" if float(smooth_yaw) > 0 else "left"
        else:
            direction = "down" if float(smooth_pitch) > 0 else "up"

        # STEP 5: Calculate velocity (degrees per second)
        # Only validate velocity when we have at least 2 measurements
        if self.prev_raw_intensity is not None and self.state == EyeMovementDetector._ACTIVE:
            dt = float(ts) - float(self.last_seen_time) if self.last_seen_time is not None else 0.0
            if dt > 0.001:
                intensity_delta = abs(raw_intensity - float(self.prev_raw_intensity))
                velocity_deg_s = intensity_delta / dt
            else:
                velocity_deg_s = 0.0
        else:
            # For initial detection, velocity check is bypassed (first frame has no history)
            velocity_deg_s = float(self.min_velocity_deg_per_sec)

        # Store this frame's intensity for next frame's velocity calculation
        self.prev_raw_intensity = float(raw_intensity)

        # STEP 6: Apply head compensation (effective_eye = gaze - head×factor)
        # Get current head magnitude from the frame_result if available
        head_magnitude = getattr(self, '_current_head_magnitude', 0.0)
        effective_eye = float(raw_intensity) - (float(head_magnitude) * float(self.head_compensation_factor))
        effective_eye = max(effective_eye, 0.0)  # Clamp to 0

        # STEP 7: Thresholding with START condition
        # For initial detection: IF effective_eye ≥ THRESHOLD AND confidence ≥ MIN_CONFIDENCE
        # Velocity check only applied when event is already active (consecutive frames)
        velocity_ok = float(velocity_deg_s) >= float(
            self.min_velocity_deg_per_sec) or self.state == EyeMovementDetector._IDLE
        is_active = (
                float(effective_eye) >= float(self.eye_threshold_deg)
                and float(conf) >= float(self.min_confidence)
        )
        # For active events, also validate velocity
        if self.state == EyeMovementDetector._ACTIVE:
            is_active = is_active and velocity_ok

        if is_active:
            self._tick_active(
                ts=ts,
                intensity=float(effective_eye),
                direction=str(direction),
                confidence=conf,
                velocity=float(velocity_deg_s),
            )
        else:
            self._tick_inactive(ts)

    def _tick_active(self, *, ts: float, intensity: float, direction: str, confidence: float,
                     velocity: float = 0.0) -> None:
        if self.state == EyeMovementDetector._IDLE:
            self.state = EyeMovementDetector._ACTIVE
            self.start_time = float(ts)
            self.last_seen_time = float(ts)
            self.gap_start_time = None
            self.max_intensity = float(intensity)
            self.start_intensity = float(intensity)
            self.direction_accumulator = [str(direction)]
            self._conf_sum = float(confidence)
            self._conf_n = 1
            self._intensity_samples = [float(intensity)]
            self._velocity_samples = [float(velocity)]
            return

        if self.state == EyeMovementDetector._ACTIVE:
            self.max_intensity = max(float(self.max_intensity), float(intensity))
            self.direction_accumulator.append(str(direction))
            self.last_seen_time = float(ts)
            self._conf_sum += float(confidence)
            self._conf_n += 1
            self._intensity_samples.append(float(intensity))
            self._velocity_samples.append(float(velocity))
            return

        # GAP -> ACTIVE (gap-bridging)
        if self.state == EyeMovementDetector._GAP:
            self.state = EyeMovementDetector._ACTIVE
            self.max_intensity = max(float(self.max_intensity), float(intensity))
            self.direction_accumulator.append(str(direction))
            self.last_seen_time = float(ts)
            self._conf_sum += float(confidence)
            self._conf_n += 1
            self._intensity_samples.append(float(intensity))
            self._velocity_samples.append(float(velocity))
            self.gap_start_time = None

    def _tick_inactive(self, ts: float) -> None:
        if self.state == EyeMovementDetector._IDLE:
            return
        if self.state == EyeMovementDetector._ACTIVE:
            self.state = EyeMovementDetector._GAP
            self.gap_start_time = float(ts)
            return
        if self.state == EyeMovementDetector._GAP:
            if self.gap_start_time is None:
                self.gap_start_time = float(ts)
                return
            if float(ts) - float(self.gap_start_time) > float(self.gap_tolerance_sec):
                # STEP 5: close event (FSM emits only on closure)
                self._emit_if_valid()

    def finalize(self) -> None:
        """STEP 6: End-of-video flush."""
        if self.state in (EyeMovementDetector._ACTIVE, EyeMovementDetector._GAP):
            self._emit_if_valid()


# ======================================================================
# ViolationTracker
# ======================================================================

class ViolationTracker:
    """
    Duration-based tracker with hysteresis and safe-look suppression.

    Head pose uses one unified timeline (yaw vs pitch resolves to a single cardinal
    direction per frame); ``head_*`` spans do not overlap in time.

    When ``HEAD_GATED_GAZE_ENABLED`` (default True), head motion (**STABLE** / **ACTIVE** /
    **EXTREME**) scales ``gaze_confidence`` toward events (typically 1.0 / 0.7 / 0.4);
    gaze directions after ``GAZE_DEVIATION_DEADZONE_DEG`` are still evaluated whenever the
    face FSM permits (only ``suppress_pose`` hard-blocks pose/gaze accumulation).
    EXTREME also emits ``head_violation`` (debounced).

    Priority (non-negotiable):

    1. Rolling SSD ``face_detector_confidence`` (+ EMA): multi-face gated by confidence
       plus ``MULTI_FACE_ACTIVATION_MIN_SEC``, absent-face ``FACE_MISSING``, unstable
       below ``FACE_DETECTOR_PRESENT_THRESHOLD``.
    2. **Face missing (active or smoothed < ARM absent signal)** → discard head & eye spans (no log).
       **Zone 2** ``[FACE_MISSING_ARM_THRESHOLD, STRONG_PRESENT)``: present for missing logic;
       **SSD low but head/gaze fallback** ⇒ still treated as present. **Unstable vs strong_present**
       → keep head; **discard eye only** when unstable.
    3. **Stable tracking** ``≥ FACE_DETECTOR_PRESENT_THRESHOLD``: unified head pose, then eye.
       With gaze gating off, gaze on an axis is suppressed only when the **unified** head direction
       matches that gaze (left/right vs yaw, up/down vs pitch) and head intensity exceeds gaze ×
       ``HEAD_EYE_SUPPRESS_RATIO`` — not merely because the other axis is active.

    Face-missing spans **end** on immediate recovery (smoothed ≥
    ``FACE_MISSING_IMMEDIATE_EXIT_SMOOTH_CONF``, raw SSD/head/gaze fallbacks) or
    after sustained recovery (``FACE_MISSING_RECOVERY_THRESHOLD`` / SSD presence)
    for ``RECOVERY_STABLE_SECONDS``. Active spans are capped by
    ``FACE_MISSING_TRACKER_MAX_ACTIVE_SEC``.

    Older fixes retained:
      - Velocity uses paired (timestamp, angle) deques so samples stay time-aligned.
      - Adaptive ``_effective_gap_tolerance`` scales bridging by angular velocity.
      - _is_safe_down_look uses SAFE_DOWN_MAX_DURATION_SEC from config.
      - ``VIOLATION_HYSTERESIS_FRAMES`` gates how many frames a direction must persist
        before an axis state begins (1 = use thresholds immediately after one frame).
    """

    def __init__(self, config) -> None:
        self.config = config
        self._hysteresis_frames: int = max(
            1, int(getattr(config, "VIOLATION_HYSTERESIS_FRAMES", 1)),
        )
        self.counts: Dict[str, int] = {
            "gaze_left": 0, "gaze_right": 0, "gaze_up": 0, "gaze_down": 0,
            "head_left": 0, "head_right": 0, "head_up": 0, "head_down": 0,
            "head_violation": 0,
            "face_missing": 0,
            "multiple_faces": 0,
        }
        self.timestamps: Dict[str, List[float]] = {k: [] for k in self.counts}
        self.max_intensities: Dict[str, float] = {k: 0.0 for k in self.counts}
        self.violation_events: List[Dict] = []

        self.gap_tolerance = float(config.EVENT_GAP_TOLERANCE)
        self._target_fps = float(config.TARGET_FPS)
        self._last_active_yaw_time: float = -999.0
        self._face_smooth_conf: Optional[float] = None
        self._face_prev_ts_for_conf: Optional[float] = None

        self._hysteresis: Dict[str, int] = {
            "head": 0, "eye": 0, "head_exc": 0,
        }
        self._hysteresis_dir: Dict[str, str] = {
            "head": "", "eye": "", "head_exc": "",
        }

        _blank: Dict = {
            "active": False, "start_time": 0.0, "last_update_time": 0.0,
            "direction": "", "max_intensity": 0.0, "confidence": 0.0,
            "velocity": 0.0, "confidence_samples": [], "velocity_samples": [],
            "last_intensity": 0.0,
        }
        # Single concurrent head violation (combines yaw + pitch so down/right cannot overlap).
        self.current_head_state = dict(_blank)
        self.current_head_violation_state = dict(_blank)
        # Single concurrent eye movement (unifies horizontal + vertical gaze so events never overlap).
        self.current_eye_state = dict(_blank)

        self.current_face_missing_state: Dict = {
            "active": False,
            # FSM state for time-based missing with gap tolerance.
            # PRESENT: face is present (or uncertain-but-not-missing)
            # GAP: temporarily absent/present transition window (tolerates brief drops/recoveries)
            # MISSING: real missing event (will be recorded on closure)
            "fsm_state": "PRESENT",
            "gap_start_time": None,
            "start_time": 0.0,
            "last_absent_sample_ts": 0.0,
            "missing_frames": 0,
            "recovery_since": None,
            "pending_low_since": None,
            "low_conf_frames": 0,
            "max_absence_intensity": 0.0,
            "max_conf_velocity": 0.0,
            "absent_smoothed_conf_sum": 0.0,
            "absent_smoothed_conf_n": 0,
        }
        self.current_multi_face_state: Dict = {
            "active": False, "start_time": 0.0, "last_update_time": 0.0,
        }
        self._multi_face_pending_since: Optional[float] = None
        self._safe_down_suppressed_ends: deque = deque(maxlen=64)
        self.active_violations: Dict[str, Dict] = {}

    def reset_face_conf_tracking(self) -> None:
        """Clear rolling SSD confidence filter between video sessions."""
        self._face_smooth_conf = None
        self._face_prev_ts_for_conf = None

    # ------------------------------------------------------------------
    # Gap tolerance
    # ------------------------------------------------------------------

    def _effective_gap_tolerance(self, velocity_deg_per_s: float = 0.0) -> float:
        """Inter-event gap bridging: shorter when motion is fast (do not over-merge)."""
        frame_gap = 1.0 / max(float(self._target_fps), 1.0)
        base = max(float(self.gap_tolerance), frame_gap)
        fast_thr = float(getattr(
            self.config, "GAP_TOLERANCE_FAST_VELOCITY_DEG_PER_S",
            getattr(self.config, "SUSPICIOUS_VELOCITY_THRESHOLD", 25.0),
        ))
        mul = 0.5 if float(velocity_deg_per_s) > fast_thr else 1.5
        return max(frame_gap, base * mul)

    # ------------------------------------------------------------------
    # Velocity (paired timestamp + angle deques)
    # ------------------------------------------------------------------

    def _calculate_velocity(self, paired_history: deque) -> float:
        if len(paired_history) < 2:
            return 0.0
        try:
            vals = list(paired_history)
            n = len(vals)
            velocities: List[float] = []
            for i in range(n - 1, max(n - 10, 0), -1):
                t1, a1 = vals[i]
                t0, a0 = vals[i - 1]
                da = abs(float(a1) - float(a0))
                if da > 180:
                    da = 360 - da
                dt = float(t1) - float(t0)
                if dt > 0:
                    velocities.append(da / dt)
            return sum(velocities) / len(velocities) if velocities else 0.0
        except (IndexError, ZeroDivisionError, TypeError):
            return 0.0

    def _suppress_short_down_due_to_safe_reading(
            self,
            end_time: float,
            duration_compare: float,
            velocity: float,
            safe_max_dur: float,
            safe_max_vel: float,
    ) -> bool:
        """
        Return True if this short slow down-motion should be suppressed.
        After SAFE_DOWN_REPEAT_SUPPRESS_THRESHOLD similar suppressions inside
        SAFE_DOWN_FREQUENCY_WINDOW_SEC, returns False (record the event).
        """
        if duration_compare >= safe_max_dur or velocity >= safe_max_vel:
            return False
        window = float(getattr(self.config, "SAFE_DOWN_FREQUENCY_WINDOW_SEC", 45.0))
        cap = int(getattr(self.config, "SAFE_DOWN_REPEAT_SUPPRESS_THRESHOLD", 4))
        t_ref = float(end_time)
        recent = sum(
            1 for ts in self._safe_down_suppressed_ends
            if t_ref - float(ts) <= window
        )
        if recent >= cap:
            self._safe_down_suppressed_ends.clear()
            return False
        self._safe_down_suppressed_ends.append(t_ref)
        return True

    # ------------------------------------------------------------------
    # Safe down-look suppression  (v2.4 fix: uses config value 2.5 s)
    # ------------------------------------------------------------------

    def _is_safe_down_look(
            self,
            direction: str,
            duration_sec: float,
            velocity_deg_per_s: float,
            max_pitch_deg: float,
    ) -> bool:
        if direction != "down":
            return False
        max_vel = float(self.config.SAFE_DOWN_MAX_VELOCITY_DEG_PER_S)
        max_dur = float(self.config.SAFE_DOWN_MAX_DURATION_SEC)
        return velocity_deg_per_s < max_vel and duration_sec < max_dur

    # ------------------------------------------------------------------
    # Direction helpers
    # ------------------------------------------------------------------

    def _get_yaw_direction(
            self, yaw: Optional[float], thresholds: Dict
    ) -> Tuple[str, float]:
        if yaw is None or abs(yaw) <= thresholds["yaw"]:
            return "", 0.0
        return ("right" if yaw > 0 else "left"), abs(yaw)

    def _get_pitch_direction(
            self, pitch: Optional[float], thresholds: Dict
    ) -> Tuple[str, float]:
        if pitch is None:
            return "", 0.0
        abs_pitch = abs(pitch)
        thresh = float(thresholds["pitch"])
        margin = float(thresholds["pitch_release_margin_deg"])
        release_thresh = max(thresh - margin, 0.0)

        if abs_pitch > thresh:
            return ("up" if pitch > 0 else "down"), abs_pitch
        if abs_pitch > release_thresh and self.current_head_state["active"]:
            hd = self.current_head_state["direction"]
            if hd in ("up", "down"):
                return hd, abs_pitch
        return "", 0.0

    def _get_eye_h_direction(
            self, gaze_h: Optional[float], thresholds: Dict
    ) -> Tuple[str, float]:
        if gaze_h is None or abs(gaze_h) <= thresholds["eye_horizontal"]:
            return "", 0.0
        return ("right" if gaze_h > 0 else "left"), abs(gaze_h)

    def _get_eye_v_direction(
            self, gaze_v: Optional[float], thresholds: Dict
    ) -> Tuple[str, float]:
        if gaze_v is None or abs(gaze_v) <= thresholds["eye_vertical"]:
            return "", 0.0
        return ("down" if gaze_v > 0 else "up"), abs(gaze_v)

    # ------------------------------------------------------------------
    # Hysteresis
    # ------------------------------------------------------------------

    def _advance_hysteresis(self, axis: str, direction: str) -> bool:
        if direction != self._hysteresis_dir[axis]:
            self._hysteresis[axis] = 0
            self._hysteresis_dir[axis] = direction
        self._hysteresis[axis] += 1
        return self._hysteresis[axis] >= self._hysteresis_frames

    def _reset_hysteresis(self, axis: str) -> None:
        self._hysteresis[axis] = 0
        self._hysteresis_dir[axis] = ""

    # ------------------------------------------------------------------
    # Event recording
    # ------------------------------------------------------------------

    def _record_event_with_proper_state(
            self,
            event_kind: Literal["head", "gaze"],
            start_time: float,
            end_time: float,
            direction: str,
            max_intensity: float,
            confidence: float,
            velocity: float = 0.0,
    ) -> None:
        """
        One path for gap-compensated duration, min-duration / confidence gates,
        and velocity labels so head vs gaze stays consistent.
        """
        gap_compensation = self._effective_gap_tolerance(velocity) * 0.5
        corrected_end = end_time + gap_compensation
        duration = corrected_end - start_time
        raw_duration = end_time - start_time
        dc = self.config.get_detection_config()

        if event_kind == "gaze":
            # Eye movement spec defaults: MIN_DURATION=0.4s, GAP_TOLERANCE handled in the FSM.
            # If config provides a dedicated value, prefer it.
            min_dur = float(getattr(self.config, "EYE_MOVEMENT_MIN_DURATION_SEC", self.config.EYE_MIN_EVENT_DURATION))
            min_conf = float(dc.EYE_MIN_CONFIDENCE_THRESHOLD)
            if duration < min_dur or not direction or confidence < min_conf:
                return
            if direction == "down":
                safe_max_dur = float(self.config.SAFE_DOWN_MAX_DURATION_SEC)
                safe_max_vel = float(self.config.SAFE_DOWN_MAX_VELOCITY_DEG_PER_S)
                if duration < safe_max_dur and velocity < safe_max_vel:
                    if self._suppress_short_down_due_to_safe_reading(
                            corrected_end, duration, velocity,
                            safe_max_dur, safe_max_vel,
                    ):
                        return
            vtype = f"gaze_{direction}"
        else:
            min_dur = float(self.config.MIN_EVENT_DURATION)
            min_conf = float(dc.MIN_CONFIDENCE_THRESHOLD)
            if duration < min_dur or not direction or confidence < min_conf:
                return
            if self._is_safe_down_look(direction, raw_duration, velocity, max_intensity):
                safe_max_dur = float(self.config.SAFE_DOWN_MAX_DURATION_SEC)
                safe_max_vel = float(self.config.SAFE_DOWN_MAX_VELOCITY_DEG_PER_S)
                if self._suppress_short_down_due_to_safe_reading(
                        corrected_end, raw_duration, velocity,
                        safe_max_dur, safe_max_vel,
                ):
                    return
            vtype = f"head_{direction}"

        ts = round(start_time, 2)
        self.counts[vtype] = self.counts.get(vtype, 0) + 1
        self.timestamps[vtype].append(ts)
        slow_max = float(dc.VELOCITY_SLOW_MAX)
        moderate_max = float(dc.VELOCITY_MODERATE_MAX)
        v_label = classify_velocity(
            velocity, slow_max=slow_max, moderate_max=moderate_max,
        )
        self.violation_events.append({
            "type": vtype,
            "timestamp": ts,
            "duration": round(duration, 1),
            "direction": str(direction),
            "intensity": max_intensity,
            "confidence": round(confidence, 2),
            "velocity": v_label,
            "velocity_deg_s": round(float(velocity), 2),
            "velocity_label": v_label,
        })
        if max_intensity > self.max_intensities.get(vtype, 0.0):
            self.max_intensities[vtype] = max_intensity

    def _record_head_event(
            self,
            start_time: float,
            end_time: float,
            direction: str,
            max_intensity: float,
            confidence: float,
            velocity: float,
    ) -> None:
        self._record_event_with_proper_state(
            "head",
            start_time,
            end_time,
            direction,
            max_intensity,
            confidence,
            velocity,
        )

    def _record_eye_event(
            self,
            start_time: float,
            end_time: float,
            direction: str,
            max_intensity: float,
            confidence: float,
            velocity: float,
    ) -> None:
        self._record_event_with_proper_state(
            "gaze",
            start_time,
            end_time,
            direction,
            max_intensity,
            confidence,
            velocity,
        )

    def _check_burst_pattern(self, timestamp: float) -> None:
        """
        Flag when >= BURST_MIN_EVENTS gaze direction events happen within
        BURST_WINDOW_SEC. Indicates rapid repeated attention switching.
        """
        window = float(self.config.BURST_WINDOW_SEC)
        min_ev = int(self.config.BURST_MIN_EVENTS)

        recent_ts: List[float] = []
        for k in ("gaze_left", "gaze_right", "gaze_up", "gaze_down"):
            recent_ts.extend(
                t for t in self.timestamps.get(k, [])
                if t >= (timestamp - window)
            )

        if len(recent_ts) < min_ev:
            return

        self.violation_events.append({
            "type": "burst_gaze_switching",
            "timestamp": round(timestamp - window, 2),
            "duration": round(window, 1),
            "count": len(recent_ts),
            "intensity": float(len(recent_ts)),
            "confidence": 0.85,
            "velocity": "rapid",
            "velocity_deg_s": 0.0,
            "velocity_label": "rapid",
        })

    def _record_face_missing_event(
            self,
            start_time: float,
            end_time: float,
            missing_frames: int,
            max_absence_intensity: float,
            max_conf_velocity: float,
            avg_smoothed_conf_during_absence: Optional[float],
    ) -> None:
        st = float(start_time)
        en = float(end_time)
        if en < st:
            en = st
        duration = max(0.0, en - st)
        cap_d = _face_missing_segment_cap_sec(self.config)
        if duration > cap_d:
            duration = cap_d
        min_dur = float(self.config.FACE_MISSING_MIN_DURATION)
        min_frm = max(1, int(getattr(self.config, "FACE_MISSING_MIN_FRAMES", 15)))
        if duration < min_dur or missing_frames < min_frm:
            return
        mi = float(np.clip(max_absence_intensity, 0.0, 1.0))
        mcv = max(0.0, float(max_conf_velocity))
        hi = float(self.config.FACE_MISSING_INTENSITY_HIGH)
        vh = float(self.config.FACE_MISSING_CONF_VELOCITY_HIGH)
        if mi > hi and mcv > vh:
            severity = "high"
        elif mi > hi:
            severity = "medium"
        else:
            severity = "low"
        v_label = "rapid" if mcv > vh else "slow"
        ts = round(st, 2)
        avg_c = avg_smoothed_conf_during_absence
        if avg_c is not None:
            avg_c = float(np.clip(avg_c, 0.0, 1.0))
        self.counts["face_missing"] += 1
        self.timestamps["face_missing"].append(ts)
        self.violation_events.append({
            "type": "face_missing",
            "direction": "none",
            "timestamp": ts,
            "duration": round(duration, 1),
            "intensity": round(mi, 2),
            "confidence": round(1.0 - mi, 2),
            "avg_detector_confidence": (
                round(avg_c, 3) if avg_c is not None else round(1.0 - mi, 2)
            ),
            "velocity": v_label,
            "velocity_deg_s": round(mcv, 3),
            "velocity_label": v_label,
            "missing_frames": int(missing_frames),
            "face_missing_severity": severity,
            "detector_conf_velocity": round(mcv, 3),
        })
        mf_key = "face_missing"
        if mi > float(self.max_intensities.get(mf_key, 0.0)):
            self.max_intensities[mf_key] = mi

    def _smooth_face_detector_conf(
            self,
            timestamp: float,
            fd_raw: float,
    ) -> Tuple[float, float, float]:
        """
        Returns ``(smooth_conf, |d(conf)/dt|, signed d(conf)/dt)`` using the EMA state.
        """
        alpha = float(getattr(self.config, "FACE_CONF_SMOOTH_ALPHA", 0.3))
        x = float(np.clip(fd_raw, 0.0, 1.0))
        if self._face_smooth_conf is None:
            self._face_smooth_conf = x
            self._face_prev_ts_for_conf = float(timestamp)
            return float(self._face_smooth_conf), 0.0, 0.0
        prev_s = float(self._face_smooth_conf)
        prev_ts = float(self._face_prev_ts_for_conf or timestamp)
        dt = max(1e-6, float(timestamp) - prev_ts)
        new_s = (1.0 - alpha) * prev_s + alpha * x
        signed_slope = float((new_s - prev_s) / dt)
        v_conf_abs = abs(signed_slope)
        self._face_smooth_conf = float(new_s)
        self._face_prev_ts_for_conf = float(timestamp)
        return float(new_s), float(v_conf_abs), signed_slope

    def _reset_face_missing_accumulators(self, fm: Dict) -> None:
        fm.update({
            "active": False,
            "fsm_state": "PRESENT",
            "gap_start_time": None,
            "start_time": 0.0,
            "last_absent_sample_ts": 0.0,
            "missing_frames": 0,
            "recovery_since": None,
            "pending_low_since": None,
            "low_conf_frames": 0,
            "max_absence_intensity": 0.0,
            "max_conf_velocity": 0.0,
            "absent_smoothed_conf_sum": 0.0,
            "absent_smoothed_conf_n": 0,
        })

    def _head_gaze_fallback_present(
            self,
            frame_result: Dict[str, Any],
    ) -> bool:
        """Angles imply a tracked face; if Intel dropped pose/gaze, SSD box center still counts."""
        if int(frame_result.get("num_faces", 0) or 0) < 1:
            return False
        yaw = frame_result.get("yaw")
        pitch = frame_result.get("pitch")
        gh = frame_result.get("gaze_h")
        gv = frame_result.get("gaze_v")
        if (yaw is not None or pitch is not None) or (
                gh is not None and gv is not None):
            return True
        bbox = frame_result.get("bbox_center")
        return bool(bbox is not None)

    def _ssd_face_presence_fallback(self, num_faces: int, raw_fd_conf: float) -> bool:
        if int(num_faces) < 1:
            return False
        thr = float(getattr(self.config, "FACE_MISSING_SSD_PRESENCE_MIN_CONF", 0.45))
        return float(raw_fd_conf) >= thr

    def _update_face_missing_fsm(
            self,
            timestamp: float,
            s_conf: float,
            v_conf_mag: float,
            signed_slope: float,
            *,
            pose_gaze_fallback: bool,
            presence_fallback: bool,
            raw_face_conf: float,
            num_faces: int,
    ) -> None:
        # Time-based FSM with explicit GAP tolerance (prevents fragmentation and fake rows).
        cfg = self.config
        fm = self.current_face_missing_state
        tsf = float(timestamp)

        arm = float(getattr(cfg, "FACE_MISSING_ARM_THRESHOLD", 0.20))
        # Gap tolerance: temporary loss ≠ missing (default 0.5s).
        gap_tol = float(getattr(cfg, "FACE_MISSING_GAP_TOLERANCE", 0.5) or 0.5)
        # Minimum duration to persist a missing span (default 2s).
        min_store_sec = float(getattr(cfg, "FACE_MISSING_MIN_DURATION", 2.0) or 2.0)
        max_active = _face_missing_segment_cap_sec(cfg)

        # Presence observation (do NOT treat low confidence as missing by itself).
        # - Any pose/gaze fallback implies a tracked face → present.
        # - presence_fallback includes SSD presence and bbox/angles; treat as present.
        # - Otherwise require smoothed confidence >= ARM and at least one face candidate.
        present_obs = bool(pose_gaze_fallback) or bool(presence_fallback) or (
                int(num_faces) >= 1 and float(s_conf) + 1e-9 >= arm
        )
        absent_obs = not bool(present_obs)

        fsm_dbg = (os.getenv("PROCTORING_DEBUG_FACE_FSM") or "").strip().lower() in (
            "1", "true", "yes", "on",
        )

        def _acc_absent_sample() -> None:
            fm["missing_frames"] = int(fm.get("missing_frames", 0)) + 1
            fm["last_absent_sample_ts"] = tsf
            fm["absent_smoothed_conf_sum"] = float(fm.get("absent_smoothed_conf_sum", 0.0)) + float(s_conf)
            fm["absent_smoothed_conf_n"] = int(fm.get("absent_smoothed_conf_n", 0)) + 1
            ins = max(0.0, 1.0 - float(s_conf))
            fm["max_absence_intensity"] = max(float(fm.get("max_absence_intensity", 0.0)), ins)
            fm["max_conf_velocity"] = max(float(fm.get("max_conf_velocity", 0.0)), float(v_conf_mag))

        def _close_missing(end_time: float) -> None:
            n_raw = int(fm.get("absent_smoothed_conf_n", 0))
            n_eff = max(1, n_raw)
            avg_missing = (
                float(fm.get("absent_smoothed_conf_sum", 0.0)) / float(n_eff)
                if n_raw > 0
                else None
            )
            # Enforce minimum duration at close-time (filters noise).
            st = float(fm.get("start_time", 0.0) or 0.0)
            et = max(st, float(end_time))
            if et - st + 1e-9 >= min_store_sec:
                self._record_face_missing_event(
                    st,
                    et,
                    int(fm.get("missing_frames", 0)),
                    float(fm.get("max_absence_intensity", 0.0)),
                    float(fm.get("max_conf_velocity", 0.0)),
                    avg_missing,
                )
            self._reset_face_missing_accumulators(fm)

        st_name = str(fm.get("fsm_state") or ("MISSING" if fm.get("active") else "PRESENT"))
        if st_name not in ("PRESENT", "GAP", "MISSING"):
            st_name = "PRESENT"
        fm["fsm_state"] = st_name

        if fsm_dbg:
            debug_logger.debug(
                "face_fsm2 ts=%.3f state=%s present=%s absent=%s s_conf=%.3f raw=%.3f nf=%s gap_start=%s start=%.3f",
                tsf,
                str(fm["fsm_state"]),
                bool(present_obs),
                bool(absent_obs),
                float(s_conf),
                float(raw_face_conf),
                int(num_faces),
                fm.get("gap_start_time"),
                float(fm.get("start_time", 0.0) or 0.0),
            )

        # PRESENT ---------------------------------------------------------
        if fm["fsm_state"] == "PRESENT":
            if absent_obs:
                fm["fsm_state"] = "GAP"
                fm["gap_start_time"] = tsf
            return

        # GAP -------------------------------------------------------------
        if fm["fsm_state"] == "GAP":
            gs = fm.get("gap_start_time")
            if gs is None:
                fm["gap_start_time"] = tsf
                gs = tsf
            gap_d = tsf - float(gs)

            # GAP + (coming from PRESENT) and we recovered quickly => ignore dropout.
            if present_obs and not fm.get("active"):
                if gap_d <= gap_tol + 1e-9:
                    fm["fsm_state"] = "PRESENT"
                    fm["gap_start_time"] = None
                    return
                # sustained recovery while not active → just return to PRESENT
                fm["fsm_state"] = "PRESENT"
                fm["gap_start_time"] = None
                return

            # GAP + (coming from MISSING): close only after recovery is stable for gap_tol
            if present_obs and fm.get("active"):
                if gap_d <= gap_tol + 1e-9:
                    return
                # Close at the start of the recovery gap (gap_start_time)
                _close_missing(float(gs))
                return

            # Still absent: if we weren't missing yet, promote to MISSING after tolerance.
            if absent_obs and not fm.get("active"):
                if gap_d > gap_tol + 1e-9:
                    fm["fsm_state"] = "MISSING"
                    fm["active"] = True
                    fm["start_time"] = float(gs)
                    fm["gap_start_time"] = None
                    fm["missing_frames"] = 0
                    fm["last_absent_sample_ts"] = tsf
                    fm["max_absence_intensity"] = max(0.0, 1.0 - float(s_conf))
                    fm["max_conf_velocity"] = float(v_conf_mag)
                    fm["absent_smoothed_conf_sum"] = float(s_conf)
                    fm["absent_smoothed_conf_n"] = 1
                return

            # Still absent while active missing: treat GAP as transition; revert to MISSING.
            if absent_obs and fm.get("active"):
                fm["fsm_state"] = "MISSING"
                fm["gap_start_time"] = None
                _acc_absent_sample()
                return

            return

        # MISSING ---------------------------------------------------------
        if fm["fsm_state"] == "MISSING":
            fm["active"] = True

            # Kill-switch: force-close so we never carry a broken missing span indefinitely.
            if tsf - float(fm.get("start_time", tsf)) >= max_active:
                _close_missing(float(fm.get("last_absent_sample_ts", tsf) or tsf))
                return

            if absent_obs:
                _acc_absent_sample()
                return

            # present_obs: go to GAP (start recovery window)
            fm["fsm_state"] = "GAP"
            fm["gap_start_time"] = tsf
            return

    def _discard_open_head_and_eye_without_record(self) -> None:
        for state, axis_key in (
                (self.current_head_state, "head"),
                (self.current_head_violation_state, "head_exc"),
                (self.current_eye_state, "eye"),
        ):
            if state["active"]:
                state["active"] = False
            self._reset_hysteresis(axis_key)

    def _discard_open_eye_without_record(self) -> None:
        st = self.current_eye_state
        if st["active"]:
            st["active"] = False
        self._reset_hysteresis("eye")

    def _record_multiple_faces_event(self, start_time: float, end_time: float) -> None:
        duration = max(0.0, float(end_time) - float(start_time))
        min_dur = float(getattr(self.config, "MULTIPLE_FACE_MIN_DURATION", 0.5))
        if duration < min_dur:
            return
        ts = round(start_time, 2)
        self.counts["multiple_faces"] += 1
        self.timestamps["multiple_faces"].append(ts)
        self.violation_events.append({
            "type": "multiple_faces",
            "direction": "none",
            "timestamp": ts,
            "duration": round(duration, 1),
            "intensity": 2.0,
            "confidence": 0.9,
            "velocity": "slow",
            "velocity_deg_s": 0.0,
            "velocity_label": "slow",
        })
        mi_key = "multiple_faces"
        if 2.0 > float(self.max_intensities.get(mi_key, 0.0)):
            self.max_intensities[mi_key] = 2.0

    def _flush_open_head_and_eye_states(self, timestamp: float) -> None:
        """Close in-progress pose/gaze spans when superseded (e.g. multi-face)."""
        _ = timestamp
        head_st = self.current_head_state
        if head_st["active"]:
            self._emit_head_time_range(
                head_st,
                float(head_st["start_time"]),
                float(head_st["last_update_time"]),
            )
            head_st["active"] = False
        self._reset_hysteresis("head")
        hv = self.current_head_violation_state
        if hv["active"]:
            self._emit_head_violation_time_range(
                hv,
                float(hv["start_time"]),
                float(hv["last_update_time"]),
            )
            hv["active"] = False
        self._reset_hysteresis("head_exc")
        st = self.current_eye_state
        if st["active"]:
            self._record_eye_event(
                st["start_time"], st["last_update_time"],
                st["direction"], st["max_intensity"],
                self._aggregate_event_confidence(st),
                self._aggregate_event_velocity(st),
            )
            st["active"] = False
        self._reset_hysteresis("eye")

    def _multi_face_finalize_if_needed(self, timestamp: float) -> None:
        """Closing multi-person span once ``num_faces`` drops to ≤1."""
        st = self.current_multi_face_state
        if not st["active"]:
            return
        self._record_multiple_faces_event(
            float(st["start_time"]), float(st["last_update_time"]),
        )
        st["active"] = False

    def _touch_multi_face_segment(self, timestamp: float) -> None:
        st = self.current_multi_face_state
        if st["active"]:
            st["last_update_time"] = float(timestamp)
        else:
            st.update({
                "active": True,
                "start_time": float(timestamp),
                "last_update_time": float(timestamp),
            })

    # ------------------------------------------------------------------
    # Head-turn gap bridge
    # ------------------------------------------------------------------

    def _close_eye_event_if_open(self, state: Dict, axis_key: str, timestamp: float) -> None:
        """Immediately flush an in-progress eye event (e.g. head took priority)."""
        _ = timestamp
        if state["active"]:
            self._record_eye_event(
                state["start_time"], state["last_update_time"],
                state["direction"], state["max_intensity"],
                self._aggregate_event_confidence(state),
                self._aggregate_event_velocity(state),
            )
            state["active"] = False
        self._reset_hysteresis(axis_key)

    def _close_unified_eye_if_expired(self, timestamp: float) -> None:
        """
        Close unified eye span when gaze is CENTER and a gap elapsed.

        This enforces a single active eye event and prevents tiny CENTER flicker
        from splitting the same movement into multiple events.
        """
        self._reset_hysteresis("eye")
        state = self.current_eye_state
        if not state.get("active"):
            return
        v_agg = self._aggregate_event_velocity(state)
        eff_gap = self._effective_gap_tolerance(v_agg)
        # Eye movement spec default GAP_TOLERANCE=0.25s (keep configurable).
        min_gap = float(getattr(self.config, "EYE_MOVEMENT_GAP_TOLERANCE_SEC",
                                getattr(self.config, "EYE_MIN_CENTER_GAP_SEC", 0.25)))
        gap = max(float(min_gap), float(eff_gap))
        if float(timestamp) - float(state["last_update_time"]) > gap:
            self._record_eye_event(
                float(state["start_time"]), float(state["last_update_time"]),
                str(state["direction"]), float(state["max_intensity"]),
                self._aggregate_event_confidence(state),
                self._aggregate_event_velocity(state),
            )
            state["active"] = False

    def _emit_head_time_range(self, state: Dict, t0: float, t1: float) -> None:
        """Emit [t0, t1] as one or more head_* events (cap length via config)."""
        if t1 <= t0 or not state.get("direction"):
            return
        max_seg = float(
            getattr(self.config, "HEAD_MOVEMENT_MAX_SEGMENT_SEC", 0.0) or 0.0,
        )
        direction = str(state["direction"])
        mi = float(state["max_intensity"])
        conf_agg = self._aggregate_event_confidence(state)
        vel_agg = self._aggregate_event_velocity(state)
        if max_seg <= 0:
            self._record_head_event(t0, t1, direction, mi, conf_agg, vel_agg)
            return
        t = float(t0)
        end = float(t1)
        while end - t >= max_seg - 1e-9:
            self._record_head_event(t, t + max_seg, direction, mi, conf_agg, vel_agg)
            t += max_seg
        if end - t > 1e-6:
            self._record_head_event(t, end, direction, mi, conf_agg, vel_agg)

    def _close_unified_head_if_expired(self, timestamp: float) -> None:
        """When head pose is inactive, close the unified head span after gap tolerance."""
        self._reset_hysteresis("head")
        state = self.current_head_state
        if state["active"]:
            v_agg = self._aggregate_event_velocity(state)
            if timestamp - state["last_update_time"] > self._effective_gap_tolerance(v_agg):
                self._emit_head_time_range(
                    state,
                    float(state["start_time"]),
                    float(state["last_update_time"]),
                )
                state["active"] = False

    def _discard_directional_head_no_record(self) -> None:
        st = self.current_head_state
        if st["active"]:
            st["active"] = False
        self._reset_hysteresis("head")

    def _discard_head_violation_no_record(self) -> None:
        st = self.current_head_violation_state
        if st["active"]:
            st["active"] = False
        self._reset_hysteresis("head_exc")

    def _close_head_violation_if_expired(self, timestamp: float) -> None:
        """Close ``head_violation`` span when pose leaves EXTREME and gap elapsed."""
        self._reset_hysteresis("head_exc")
        state = self.current_head_violation_state
        if state["active"]:
            v_agg = self._aggregate_event_velocity(state)
            if float(timestamp) - float(state["last_update_time"]) > self._effective_gap_tolerance(v_agg):
                self._emit_head_violation_time_range(
                    state,
                    float(state["start_time"]),
                    float(state["last_update_time"]),
                )
                state["active"] = False

    def _record_head_violation_event(
            self,
            start_time: float,
            end_time: float,
            max_intensity: float,
            confidence: float,
            velocity: float,
            direction: str = "",
    ) -> None:
        dc = self.config.get_detection_config()
        gap_compensation = self._effective_gap_tolerance(velocity) * 0.5
        corrected_end = end_time + gap_compensation
        duration = corrected_end - start_time
        min_dur = float(
            getattr(self.config, "HEAD_VIOLATION_MIN_DURATION_SEC", 1.0),
        )
        min_conf = float(dc.MIN_CONFIDENCE_THRESHOLD)
        if duration < min_dur or confidence < min_conf:
            return
        vtype = "head_violation"
        ts = round(start_time, 2)
        self.counts[vtype] = self.counts.get(vtype, 0) + 1
        self.timestamps[vtype].append(ts)
        slow_max = float(dc.VELOCITY_SLOW_MAX)
        moderate_max = float(dc.VELOCITY_MODERATE_MAX)
        v_label = classify_velocity(
            velocity, slow_max=slow_max, moderate_max=moderate_max,
        )
        self.violation_events.append({
            "type": vtype,
            "timestamp": ts,
            "duration": round(duration, 1),
            "direction": direction,
            "intensity": max_intensity,
            "confidence": round(confidence, 2),
            "velocity": v_label,
            "velocity_deg_s": round(float(velocity), 2),
            "velocity_label": v_label,
        })
        mi_key = vtype
        if max_intensity > self.max_intensities.get(mi_key, 0.0):
            self.max_intensities[mi_key] = max_intensity

    def _emit_head_violation_time_range(
            self, state: Dict, t0: float, t1: float,
    ) -> None:
        if t1 <= t0 or not state.get("direction"):
            return
        mi = float(state["max_intensity"])
        conf_agg = self._aggregate_event_confidence(state)
        vel_agg = self._aggregate_event_velocity(state)
        direction = str(state.get("direction", ""))
        self._record_head_violation_event(t0, t1, mi, conf_agg, vel_agg, direction)

    def _update_head_violation_state(
            self,
            timestamp: float,
            yaw: Optional[float],
            pitch: Optional[float],
            confidence: float,
            velocity: float,
    ) -> None:
        state = self.current_head_violation_state
        axis_key = "head_exc"
        # Determine direction based on yaw and pitch (same logic as eye movement)
        abs_y = abs(float(yaw or 0.0))
        abs_p = abs(float(pitch or 0.0))
        if abs_y > abs_p:
            direction = "right" if float(yaw or 0.0) > 0 else "left"
        else:
            direction = "down" if float(pitch or 0.0) > 0 else "up"
        intensity = max(abs_y, abs_p)
        ready = self._advance_hysteresis(axis_key, direction)
        if not state["active"]:
            if ready:
                state.update({
                    "active": True,
                    "start_time": float(timestamp),
                    "last_update_time": float(timestamp),
                    "direction": direction,
                    "max_intensity": float(intensity),
                    "confidence": float(confidence),
                    "velocity": float(velocity),
                    "confidence_samples": [float(confidence)],
                    "velocity_samples": [],
                    "last_intensity": float(intensity),
                })
            return
        dt = float(timestamp - state["last_update_time"])
        if dt > 0:
            inst_v = abs(
                float(intensity) - float(state.get("last_intensity", intensity)),
            ) / dt
            if np.isfinite(inst_v):
                vs = state.get("velocity_samples") or []
                if len(vs) < 300:
                    vs.append(float(inst_v))
                state["velocity_samples"] = vs
        cs = state.get("confidence_samples") or []
        if len(cs) < 300:
            cs.append(float(confidence))
        state["confidence_samples"] = cs
        state["max_intensity"] = max(float(state["max_intensity"]), float(intensity))
        state["last_update_time"] = float(timestamp)
        state["confidence"] = max(float(state.get("confidence", 0.0)), float(confidence))
        state["velocity"] = max(float(state.get("velocity", 0.0)), float(velocity))
        state["last_intensity"] = float(intensity)

    # ------------------------------------------------------------------
    # Per-frame update  (priority: face_missing > head > eye)
    # ------------------------------------------------------------------

    def update(
            self,
            timestamp: float,
            frame_result: Dict[str, Any],
            thresholds: Dict[str, float],
            yaw_history: Optional[deque] = None,
            pitch_history: Optional[deque] = None,
            eye_angle_history: Optional[deque] = None,
    ) -> None:
        num_faces = int(frame_result.get("num_faces", 0) or 0)
        fd_raw = frame_result.get("face_detector_confidence")
        if fd_raw is None:
            fd_raw_f = _infer_face_detector_confidence(frame_result)
        else:
            fd_raw_f = float(fd_raw)
        s_conf, conf_vel, signed_slope = self._smooth_face_detector_conf(
            float(timestamp), fd_raw_f,
        )

        pose_gaze_fb = self._head_gaze_fallback_present(frame_result)
        presence_fb = pose_gaze_fb or self._ssd_face_presence_fallback(
            num_faces, fd_raw_f,
        )
        self._update_face_missing_fsm(
            timestamp,
            s_conf,
            conf_vel,
            signed_slope,
            pose_gaze_fallback=pose_gaze_fb,
            presence_fallback=presence_fb,
            raw_face_conf=fd_raw_f,
            num_faces=num_faces,
        )

        fm = self.current_face_missing_state
        arm = float(getattr(self.config, "FACE_MISSING_ARM_THRESHOLD", 0.20))
        pres = float(self.config.FACE_DETECTOR_PRESENT_THRESHOLD)

        yaw = frame_result.get("yaw")
        pitch = frame_result.get("pitch")
        gaze_h = frame_result.get("gaze_h")
        gaze_v = frame_result.get("gaze_v")
        head_conf = float(frame_result.get("head_confidence", 0.0) or 0.0)
        gaze_conf = float(frame_result.get("gaze_confidence", 0.0) or 0.0)

        head_yaw_v = (
            float(self._calculate_velocity(yaw_history))
            if yaw_history else 0.0
        )
        head_pitch_v = (
            float(self._calculate_velocity(pitch_history))
            if pitch_history else 0.0
        )
        head_velocity = float(max(head_yaw_v, head_pitch_v))

        eye_velocity = (
            float(self._calculate_velocity(eye_angle_history))
            if eye_angle_history else 0.0
        )

        yaw_dir, yaw_int = self._get_yaw_direction(yaw, thresholds)
        pitch_dir, pitch_int = self._get_pitch_direction(pitch, thresholds)

        head_conf_clip = float(np.clip(head_conf, 0.0, 1.0))
        gaze_conf_clip = float(np.clip(gaze_conf, 0.0, 1.0))

        if num_faces > 1:
            multi_thr = float(getattr(self.config, "FACE_MULTI_CONF_THRESHOLD", 0.55))
            min_act = float(getattr(self.config, "MULTI_FACE_ACTIVATION_MIN_SEC", 0.3))
            if self._multi_face_pending_since is None:
                self._multi_face_pending_since = float(timestamp)
            sustained = (
                    float(timestamp) - float(self._multi_face_pending_since) >= min_act
            )
            if s_conf > multi_thr or sustained:
                self._touch_multi_face_segment(timestamp)
                self._flush_open_head_and_eye_states(timestamp)
                self._check_burst_pattern(timestamp)
                return
        else:
            self._multi_face_pending_since = None

        if num_faces <= 1 and self.current_multi_face_state["active"]:
            self._multi_face_finalize_if_needed(timestamp)

        suppress_pose = bool(fm["active"]) or (
                s_conf < arm and not presence_fb
        )
        unstable_buffer = (not suppress_pose) and s_conf < pres

        if suppress_pose:
            self._discard_open_head_and_eye_without_record()
            self._check_burst_pattern(timestamp)
            return

        unstable_conf_scale = (
            float(getattr(self.config, "UNSTABLE_BUFFER_GAZE_CONF_SCALE", 0.55))
            if unstable_buffer
            else 1.0
        )

        head_active_this_frame = bool(yaw_dir or pitch_dir)
        ratio = float(getattr(self.config, "HEAD_EYE_SUPPRESS_RATIO", 1.2))
        head_gated = bool(getattr(self.config, "HEAD_GATED_GAZE_ENABLED", True))

        motion_ctx: Literal["STABLE", "ACTIVE", "EXTREME"] = "STABLE"
        head_conf_scale = 1.0
        if head_gated:
            abs_y = abs(float(yaw if yaw is not None else 0.0))
            abs_p = abs(float(pitch if pitch is not None else 0.0))
            stable_y = float(thresholds["yaw"])
            stable_p = float(thresholds["pitch"])
            act_y = float(getattr(self.config, "HEAD_STATE_ACTIVE_MAX_ABS_YAW", 35.0))
            act_p = float(getattr(self.config, "HEAD_STATE_ACTIVE_MAX_ABS_PITCH", 25.0))
            motion_ctx = _head_motion_context(
                abs_y, abs_p, stable_y, stable_p, act_y, act_p,
            )
            if motion_ctx == "ACTIVE":
                head_conf_scale = float(
                    getattr(self.config, "HEAD_GAZE_CONF_SCALE_ACTIVE", 0.7),
                )
            elif motion_ctx == "EXTREME":
                head_conf_scale = float(
                    getattr(self.config, "HEAD_GAZE_CONF_SCALE_EXTREME", 0.4),
                )

        gaze_conf_effective = float(
            np.clip(
                gaze_conf_clip * head_conf_scale * unstable_conf_scale,
                0.0, 1.0,
            ),
        )

        eye_h_dir, eye_h_int = "", 0.0
        eye_v_dir, eye_v_int = "", 0.0
        if gaze_h is not None and gaze_v is not None:
            dead_deg = float(
                getattr(self.config, "GAZE_DEVIATION_DEADZONE_DEG", 8.0),
            )
            dev = max(abs(float(gaze_h)), abs(float(gaze_v)))
            if dev + 1e-9 >= dead_deg:
                eye_h_dir, eye_h_int = self._get_eye_h_direction(gaze_h, thresholds)
                eye_v_dir, eye_v_int = self._get_eye_v_direction(gaze_v, thresholds)

        if head_gated:
            if motion_ctx == "EXTREME":
                self._discard_directional_head_no_record()
                self._update_head_violation_state(
                    timestamp, yaw, pitch, head_conf_clip, head_velocity,
                )
            else:
                self._close_head_violation_if_expired(timestamp)
                if head_active_this_frame:
                    h_dir_resolved, h_int_resolved = self._resolve_exclusive_head_direction(
                        yaw_dir, yaw_int, pitch_dir, pitch_int,
                    )
                    if h_dir_resolved:
                        self._update_unified_head_state(
                            timestamp, h_dir_resolved, float(h_int_resolved),
                            head_conf_clip, head_velocity,
                        )
                else:
                    self._close_unified_head_if_expired(timestamp)

        # Strict head/eye conflict resolution (never update both as active in same frame).
        # Resolve single head candidate + single eye candidate for this frame.
        h_dir_resolved, h_int_resolved = self._resolve_exclusive_head_direction(
            yaw_dir, yaw_int, pitch_dir, pitch_int,
        )
        head_active = bool(h_dir_resolved)
        head_intensity = float(h_int_resolved or 0.0)

        eye_dir, eye_intensity = self._resolve_exclusive_eye_sample(
            thresholds,
            eye_h_dir, eye_h_int,
            eye_v_dir, eye_v_int,
        )
        eye_active = bool(eye_dir)
        eye_intensity = float(eye_intensity or 0.0)

        # Within "pose present", EXTREME head pose has priority and suppresses eye updates.
        if head_gated and motion_ctx == "EXTREME":
            self._discard_directional_head_no_record()
            self._update_head_violation_state(
                timestamp, yaw, pitch, head_conf_clip, head_velocity,
            )
            self._close_unified_eye_if_expired(timestamp)
            self._check_burst_pattern(timestamp)
            return

        # Both active: resolve by intensity, but suppress only when clearly stronger.
        if head_active and eye_active:
            ratio = float(getattr(self.config, "HEAD_EYE_SUPPRESS_RATIO", 1.25) or 1.25)
            # If neither dominates by ratio, bias toward eye to avoid over-suppression.
            head_dominates = head_intensity >= max(1e-6, eye_intensity) * ratio
            eye_dominates = eye_intensity >= max(1e-6, head_intensity) * ratio

            if head_dominates:
                self._update_unified_head_state(
                    timestamp, h_dir_resolved, head_intensity,
                    head_conf_clip, head_velocity,
                )
                # Eye suppressed this frame (not updated).
                self._close_unified_eye_if_expired(timestamp)
            elif eye_dominates or not head_dominates:
                self._update_unified_eye_state(
                    timestamp, eye_dir, eye_intensity,
                    gaze_conf_effective, eye_velocity,
                )
                # Head suppressed this frame (not updated).
                self._close_unified_head_if_expired(timestamp)
            self._check_burst_pattern(timestamp)
            return

        # Head only: do not update eye; let it expire naturally.
        if head_active and not eye_active:
            self._update_unified_head_state(
                timestamp, h_dir_resolved, head_intensity,
                head_conf_clip, head_velocity,
            )
            self._close_unified_eye_if_expired(timestamp)
            self._check_burst_pattern(timestamp)
            return

        # Eye only: update eye; do not update head; let it expire naturally.
        if eye_active and not head_active:
            self._update_unified_eye_state(
                timestamp, eye_dir, eye_intensity,
                gaze_conf_effective, eye_velocity,
            )
            self._close_unified_head_if_expired(timestamp)
            self._check_burst_pattern(timestamp)
            return

        # Neither active: allow both FSMs to close on their own gap rules.
        self._close_unified_head_if_expired(timestamp)
        self._close_unified_eye_if_expired(timestamp)
        self._check_burst_pattern(timestamp)

    # ------------------------------------------------------------------
    # Axis state machines
    # ------------------------------------------------------------------

    def _resolve_exclusive_head_direction(
            self,
            yaw_dir: str,
            yaw_int: float,
            pitch_dir: str,
            pitch_int: float,
    ) -> Tuple[str, float]:
        y_ok = bool(yaw_dir)
        p_ok = bool(pitch_dir)
        if y_ok and not p_ok:
            return yaw_dir, float(yaw_int)
        if p_ok and not y_ok:
            return pitch_dir, float(pitch_int)
        if not y_ok and not p_ok:
            return "", 0.0
        if float(yaw_int) >= float(pitch_int):
            return yaw_dir, float(yaw_int)
        return pitch_dir, float(pitch_int)

    def _resolve_exclusive_eye_direction(
            self,
            eye_h_dir: str,
            eye_h_int: float,
            eye_v_dir: str,
            eye_v_int: float,
    ) -> Tuple[str, float]:
        """
        Unify horizontal + vertical gaze into a single direction per frame.

        This prevents overlapping ``gaze_*`` spans caused by independent axis state machines.
        """
        h_ok = bool(eye_h_dir)
        v_ok = bool(eye_v_dir)
        if h_ok and not v_ok:
            return str(eye_h_dir), float(eye_h_int)
        if v_ok and not h_ok:
            return str(eye_v_dir), float(eye_v_int)
        if not h_ok and not v_ok:
            return "", 0.0
        if float(eye_h_int) >= float(eye_v_int):
            return str(eye_h_dir), float(eye_h_int)
        return str(eye_v_dir), float(eye_v_int)

    def _resolve_exclusive_eye_sample(
            self,
            thresholds: Dict[str, float],
            eye_h_dir: str,
            eye_h_int_deg: float,
            eye_v_dir: str,
            eye_v_int_deg: float,
    ) -> Tuple[str, float]:
        """
        Decide a single gaze direction per frame and return both:
        - raw degrees (for suppression / internal comparisons)
        - raw degrees (stored as event intensity; downstream risk uses degrees)
        """
        direction, raw_deg = self._resolve_exclusive_eye_direction(
            eye_h_dir, eye_h_int_deg,
            eye_v_dir, eye_v_int_deg,
        )
        if not direction:
            return "", 0.0
        # Return threshold-crossing degrees, but clamp to a physical envelope for storage.
        phys = float(getattr(self.config, "EYE_MOVEMENT_PHYS_MAX_DEG", 45.0) or 45.0)
        return direction, float(min(float(raw_deg), phys))

    def _update_unified_eye_state(
            self,
            timestamp: float,
            direction: str,
            intensity_deg: float,
            confidence: float,
            velocity: float,
    ) -> None:
        """
        Single-active eye event rule.

        - Start/extend while direction != CENTER ("").
        - Do not create a new event while one is active; always extend it.
        - Close only after gaze returns to CENTER and the center gap exceeds tolerance.
        """
        state = self.current_eye_state
        axis_key = "eye"
        eye_max = float(getattr(self.config, "EYE_MAX_EVENT_DURATION", 0.0) or 0.0)

        if direction:
            ready = self._advance_hysteresis(axis_key, direction)
            if not state["active"]:
                if ready:
                    state.update({
                        "active": True,
                        "start_time": float(timestamp),
                        "last_update_time": float(timestamp),
                        "direction": str(direction),
                        "max_intensity": float(intensity_deg),
                        "confidence": float(confidence),
                        "velocity": float(velocity),
                        "confidence_samples": [float(confidence)],
                        "velocity_samples": [],
                        "last_intensity": float(intensity_deg),
                    })
                return

            # Direction switch => close current and (optionally) start a new one.
            if str(direction) != str(state.get("direction") or ""):
                self._record_eye_event(
                    float(state["start_time"]), float(state["last_update_time"]),
                    str(state["direction"]), float(state["max_intensity"]),
                    self._aggregate_event_confidence(state),
                    self._aggregate_event_velocity(state),
                )
                state["active"] = False
                self._reset_hysteresis(axis_key)
                ready = self._advance_hysteresis(axis_key, direction)
                if ready:
                    state.update({
                        "active": True,
                        "start_time": float(timestamp),
                        "last_update_time": float(timestamp),
                        "direction": str(direction),
                        "max_intensity": float(intensity_deg),
                        "confidence": float(confidence),
                        "velocity": float(velocity),
                        "confidence_samples": [float(confidence)],
                        "velocity_samples": [],
                        "last_intensity": float(intensity_deg),
                    })
                return

            # Max duration cap: split long continuous deviations into non-overlapping chunks.
            if eye_max > 0.0:
                while float(timestamp) > float(state["start_time"]) + eye_max - 1e-9:
                    seg_end = float(state["start_time"]) + eye_max
                    self._record_eye_event(
                        float(state["start_time"]), seg_end,
                        str(state["direction"]), float(state["max_intensity"]),
                        self._aggregate_event_confidence(state),
                        self._aggregate_event_velocity(state),
                    )
                    # Roll forward while keeping continuity (single active event at a time).
                    state["start_time"] = float(seg_end)
                    state["last_update_time"] = float(seg_end)
                    state["confidence_samples"] = [float(confidence)]
                    state["velocity_samples"] = []
                    state["max_intensity"] = float(intensity_deg)
                    state["last_intensity"] = float(intensity_deg)
                    state["confidence"] = float(confidence)
                    state["velocity"] = float(velocity)

            # Continue existing event (never overlaps, never restarts).
            dt = float(timestamp - state["last_update_time"])
            if dt > 0:
                inst_v = abs(
                    float(intensity_deg) - float(state.get("last_intensity", intensity_deg)),
                ) / dt
                if np.isfinite(inst_v):
                    vs = state.get("velocity_samples") or []
                    if len(vs) < 300:
                        vs.append(float(inst_v))
                    state["velocity_samples"] = vs
            cs = state.get("confidence_samples") or []
            if len(cs) < 300:
                cs.append(float(confidence))
            state["confidence_samples"] = cs
            state["max_intensity"] = max(float(state["max_intensity"]), float(intensity_deg))
            state["last_update_time"] = float(timestamp)
            state["confidence"] = max(float(state.get("confidence", 0.0)), float(confidence))
            state["velocity"] = max(float(state.get("velocity", 0.0)), float(velocity))
            state["last_intensity"] = float(intensity_deg)
            return

        # CENTER: do not immediately close; allow micro gaps without splitting.
        self._reset_hysteresis(axis_key)
        if state["active"]:
            self._close_unified_eye_if_expired(float(timestamp))

    def _update_unified_head_state(
            self,
            timestamp: float,
            direction: str,
            intensity: float,
            confidence: float,
            velocity: float,
    ) -> None:
        state = self.current_head_state
        axis_key = "head"
        max_seg = float(
            getattr(self.config, "HEAD_MOVEMENT_MAX_SEGMENT_SEC", 0.0) or 0.0,
        )

        if direction in ("left", "right"):
            self._last_active_yaw_time = float(timestamp)

        ready = self._advance_hysteresis(axis_key, direction)

        if not state["active"]:
            if ready:
                state.update({
                    "active": True,
                    "start_time": float(timestamp),
                    "last_update_time": float(timestamp),
                    "direction": direction,
                    "max_intensity": float(intensity),
                    "confidence": float(confidence),
                    "velocity": float(velocity),
                    "confidence_samples": [float(confidence)],
                    "velocity_samples": [],
                    "last_intensity": float(intensity),
                })
            return

        if direction != state["direction"]:
            self._emit_head_time_range(
                state,
                float(state["start_time"]),
                float(state["last_update_time"]),
            )
            self._reset_hysteresis(axis_key)
            ready = self._advance_hysteresis(axis_key, direction)
            if ready:
                state.update({
                    "active": True,
                    "start_time": float(timestamp),
                    "last_update_time": float(timestamp),
                    "direction": direction,
                    "max_intensity": float(intensity),
                    "confidence": float(confidence),
                    "velocity": float(velocity),
                    "confidence_samples": [float(confidence)],
                    "velocity_samples": [],
                    "last_intensity": float(intensity),
                })
            else:
                state["active"] = False
            return

        if max_seg > 0:
            while float(timestamp) > float(state["start_time"]) + max_seg - 1e-9:
                seg_limit = float(state["start_time"]) + max_seg
                self._record_head_event(
                    float(state["start_time"]),
                    seg_limit,
                    str(state["direction"]),
                    float(state["max_intensity"]),
                    self._aggregate_event_confidence(state),
                    self._aggregate_event_velocity(state),
                )
                state["start_time"] = seg_limit
                state["confidence_samples"] = [float(confidence)]
                state["velocity_samples"] = []
                state["max_intensity"] = float(intensity)
                state["last_intensity"] = float(intensity)
                state["confidence"] = float(confidence)
                state["velocity"] = float(velocity)

        dt = float(timestamp - state["last_update_time"])
        if dt > 0:
            inst_v = abs(
                float(intensity) - float(state.get("last_intensity", intensity)),
            ) / dt
            if np.isfinite(inst_v):
                vs = state.get("velocity_samples") or []
                if len(vs) < 300:
                    vs.append(float(inst_v))
                state["velocity_samples"] = vs
        cs = state.get("confidence_samples") or []
        if len(cs) < 300:
            cs.append(float(confidence))
        state["confidence_samples"] = cs
        state["max_intensity"] = max(float(state["max_intensity"]), float(intensity))
        state["last_update_time"] = float(timestamp)
        state["confidence"] = max(float(state.get("confidence", 0.0)), float(confidence))
        state["velocity"] = max(float(state.get("velocity", 0.0)), float(velocity))
        state["last_intensity"] = float(intensity)

    def _update_eye_axis_state(
            self,
            state: Dict,
            axis_key: str,
            timestamp: float,
            direction: str,
            intensity: float,
            confidence: float,
            velocity: float,
    ) -> None:
        eff_gap = self._effective_gap_tolerance(float(velocity))
        eye_max = float(getattr(self.config, "EYE_MAX_EVENT_DURATION", 0.0) or 0.0)

        if direction:
            if (
                    eye_max > 0.0 and state.get("active")
                    and direction == state.get("direction")
            ):
                if float(timestamp) - float(state["start_time"]) >= eye_max - 1e-9:
                    cap_end = float(state["start_time"]) + eye_max
                    self._record_eye_event(
                        float(state["start_time"]), cap_end,
                        str(state["direction"]), float(state["max_intensity"]),
                        self._aggregate_event_confidence(state),
                        self._aggregate_event_velocity(state),
                    )
                    self._reset_hysteresis(axis_key)
                    state["active"] = False
            ready = self._advance_hysteresis(axis_key, direction)
            if not state["active"]:
                if ready:
                    state.update({
                        "active": True, "start_time": timestamp,
                        "last_update_time": timestamp, "direction": direction,
                        "max_intensity": intensity, "confidence": confidence,
                        "velocity": velocity,
                        "confidence_samples": [float(confidence)],
                        "velocity_samples": [], "last_intensity": float(intensity),
                    })
            else:
                if direction != state["direction"]:
                    end_rec = float(state["last_update_time"])
                    if eye_max > 0.0:
                        end_rec = min(
                            end_rec, float(state["start_time"]) + eye_max,
                        )
                    self._record_eye_event(
                        state["start_time"], end_rec,
                        state["direction"], state["max_intensity"],
                        self._aggregate_event_confidence(state),
                        self._aggregate_event_velocity(state),
                    )
                    self._reset_hysteresis(axis_key)
                    ready = self._advance_hysteresis(axis_key, direction)
                    if ready:
                        state.update({
                            "active": True, "start_time": timestamp,
                            "last_update_time": timestamp, "direction": direction,
                            "max_intensity": intensity, "confidence": confidence,
                            "velocity": velocity,
                            "confidence_samples": [float(confidence)],
                            "velocity_samples": [], "last_intensity": float(intensity),
                        })
                    else:
                        state["active"] = False
                else:
                    dt = float(timestamp - state["last_update_time"])
                    if dt > 0:
                        inst_v = abs(float(intensity) - float(state.get("last_intensity", intensity))) / dt
                        if np.isfinite(inst_v):
                            vs = state.get("velocity_samples") or []
                            if len(vs) < 300:
                                vs.append(float(inst_v))
                            state["velocity_samples"] = vs
                    cs = state.get("confidence_samples") or []
                    if len(cs) < 300:
                        cs.append(float(confidence))
                    state["confidence_samples"] = cs
                    state["max_intensity"] = max(state["max_intensity"], intensity)
                    state["last_update_time"] = timestamp
                    state["confidence"] = max(state["confidence"], confidence)
                    state["velocity"] = max(float(state.get("velocity", 0.0)), float(velocity))
                    state["last_intensity"] = float(intensity)
        else:
            self._reset_hysteresis(axis_key)
            if state["active"]:
                start_t = float(state["start_time"])
                capped_end = (
                    start_t + eye_max
                    if eye_max > 0.0 and float(timestamp) - start_t >= eye_max - 1e-9
                    else None
                )
                gap_expire = float(timestamp) - float(state["last_update_time"]) > eff_gap
                if capped_end is not None:
                    self._record_eye_event(
                        start_t, capped_end,
                        state["direction"], state["max_intensity"],
                        self._aggregate_event_confidence(state),
                        self._aggregate_event_velocity(state),
                    )
                    state["active"] = False
                elif gap_expire:
                    self._record_eye_event(
                        state["start_time"], state["last_update_time"],
                        state["direction"], state["max_intensity"],
                        self._aggregate_event_confidence(state),
                        self._aggregate_event_velocity(state),
                    )
                    state["active"] = False

    # ------------------------------------------------------------------
    # Aggregation helpers
    # ------------------------------------------------------------------

    def _aggregate_event_confidence(self, state: Dict) -> float:
        samples = state.get("confidence_samples") or []
        if not samples:
            return float(state.get("confidence", 0.0) or 0.0)
        arr = np.array(samples, dtype=np.float64)
        return float(np.clip(np.percentile(arr, 75), 0.0, 1.0))

    def _aggregate_event_velocity(self, state: Dict) -> float:
        samples = state.get("velocity_samples") or []
        if not samples:
            return float(state.get("velocity", 0.0) or 0.0)
        arr = np.array(samples, dtype=np.float64)
        v = float(np.percentile(arr, 90))
        return max(0.0, v) if np.isfinite(v) else float(state.get("velocity", 0.0) or 0.0)

    # ------------------------------------------------------------------
    # Accessors
    # ------------------------------------------------------------------

    def get_counts(self) -> Dict[str, int]:
        return self.counts.copy()

    def get_timestamps(self, violation_type: str) -> List[float]:
        return self.timestamps.get(violation_type, [])

    def get_all_events(self) -> List[Dict]:
        return sorted(self.violation_events, key=lambda x: x["timestamp"])

    # ------------------------------------------------------------------
    # Finalize — flush all open states at end of video
    # ------------------------------------------------------------------

    def finalize(self, timeline_end_sec: Optional[float] = None) -> None:
        """
        Flush every active state at end-of-stream.
        Passes last_update_time directly so _record_* methods apply
        their own single gap_compensation — no double-adding.
        """
        head_st = self.current_head_state
        if head_st["active"]:
            self._emit_head_time_range(
                head_st,
                float(head_st["start_time"]),
                float(head_st["last_update_time"]),
            )
            head_st["active"] = False

        hv = self.current_head_violation_state
        if hv["active"]:
            self._emit_head_violation_time_range(
                hv,
                float(hv["start_time"]),
                float(hv["last_update_time"]),
            )
            hv["active"] = False
        self._reset_hysteresis("head_exc")

        eye_max = float(getattr(self.config, "EYE_MAX_EVENT_DURATION", 0.0) or 0.0)
        stt = self.current_eye_state
        if stt["active"]:
            st = float(stt["start_time"])
            lu = float(stt["last_update_time"])
            if eye_max > 0.0:
                lu = min(lu, st + eye_max)
            self._record_eye_event(
                st, lu,
                stt["direction"], stt["max_intensity"],
                self._aggregate_event_confidence(stt),
                self._aggregate_event_velocity(stt),
            )
            stt["active"] = False

        fm = self.current_face_missing_state
        if fm.get("active"):
            n_raw = int(fm.get("absent_smoothed_conf_n", 0))
            n_eff = max(1, n_raw)
            avg_c = (
                float(fm.get("absent_smoothed_conf_sum", 0.0)) / float(n_eff)
                if n_raw > 0
                else None
            )
            st = float(fm["start_time"])
            bound = _face_missing_segment_cap_sec(self.config)
            la = float(fm["last_absent_sample_ts"])
            end_snap = max(st, la)
            end_snap = min(end_snap, st + bound)
            if timeline_end_sec is not None and float(timeline_end_sec) > 0.0:
                end_snap = min(end_snap, float(timeline_end_sec))
            self._record_face_missing_event(
                st,
                end_snap,
                int(fm.get("missing_frames", 0)),
                float(fm.get("max_absence_intensity", 0.0)),
                float(fm.get("max_conf_velocity", 0.0)),
                avg_c,
            )
            self._reset_face_missing_accumulators(fm)

        mf = self.current_multi_face_state
        if mf.get("active"):
            self._record_multiple_faces_event(
                float(mf["start_time"]), float(mf["last_update_time"]),
            )
            mf["active"] = False

        self._multi_face_pending_since = None
        self._safe_down_suppressed_ends.clear()
