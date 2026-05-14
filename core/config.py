from pathlib import Path
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Union
from datetime import date
from dotenv import load_dotenv
import os

load_dotenv()

ROOT_DIR = Path(__file__).resolve().parents[2]
# Pretrained weights/models root.
PRETRAINED_MODEL_DIR: Path = ROOT_DIR / "pretrained_model"


def _env_bool(name: str, default: bool = False) -> bool:
    raw = (os.getenv(name) or "").strip().lower()
    if not raw:
        return default
    return raw in ("1", "true", "yes", "y", "on")


@dataclass
class CORSConfig:
    ALLOW_ORIGINS: list = None
    ALLOW_CREDENTIALS: bool = True
    ALLOW_METHODS: list = None
    ALLOW_HEADERS: list = None

    def __post_init__(self):
        if self.ALLOW_ORIGINS is None:
            self.ALLOW_ORIGINS = ["*"]
        if self.ALLOW_METHODS is None:
            self.ALLOW_METHODS = ["*"]
        if self.ALLOW_HEADERS is None:
            self.ALLOW_HEADERS = ["*"]


@dataclass
class RateLimitConfig:
    REQUESTS_PER_MINUTE: int = 62
    WINDOW_SIZE_SECONDS: int = 60
    ENABLED: bool = True


@dataclass
class PathConfig:
    # `LOG_DIR` follows `LOG_FILE` when set.
    ROOT_DIR: str = ROOT_DIR

    @property
    def LOG_DIR(self) -> str:
        lf = (os.getenv("LOG_FILE") or "").strip()
        if lf:
            p = Path(lf)
            if not p.is_absolute():
                p = Path(str(self.ROOT_DIR)) / p
            return str(p.resolve().parent)
        return str((Path(str(self.ROOT_DIR)) / "debug_logs").resolve())

    @property
    def debug_logs_dir(self) -> str:
        return self.LOG_DIR

    @property
    def debug_logs_file(self) -> str:
        return str(Path(self.LOG_DIR) / "debug_logs_{}.log")


class ProctoringDatabaseConfig:
    @property
    def HOST(self) -> str:
        return os.getenv("MYSQL_HOST", "localhost")

    @property
    def PORT(self) -> int:
        return int(os.getenv("MYSQL_PORT", "3306") or "3306")

    @property
    def USER(self) -> str:
        return os.getenv("MYSQL_USER", "root")

    @property
    def PASSWORD(self) -> str:
        return os.getenv("MYSQL_PASSWORD", "").strip()

    @property
    def DATABASE(self) -> str:
        return os.getenv("MYSQL_DATABASE", "proctoring")

    @property
    def connection_url(self) -> str:
        return (
            f"mysql+pymysql://{self.USER}:{self.PASSWORD}"
            f"@{self.HOST}:{self.PORT}/{self.DATABASE}"
        )

    def as_dict(self) -> dict:
        return {
            "host": self.HOST,
            "port": self.PORT,
            "user": self.USER,
            "password": self.PASSWORD,
            "database": self.DATABASE,
        }


class S3Config:
    @property
    def BUCKET_NAME(self) -> str:
        return (
                os.getenv("S3_BUCKET_NAME")
                or os.getenv("AWS_STORAGE_BUCKET_NAME")
                or ""
        ).strip()

    @property
    def REGION_NAME(self) -> str:
        return (os.getenv("AWS_REGION") or "").strip()

    @property
    def ACCESS_KEY_ID(self) -> str:
        return (os.getenv("AWS_ACCESS_KEY_ID") or "").strip()

    @property
    def SECRET_ACCESS_KEY(self) -> str:
        return (os.getenv("AWS_SECRET_ACCESS_KEY") or "").strip()

    @property
    def SESSION_TOKEN(self) -> str:
        return (os.getenv("AWS_SESSION_TOKEN") or "").strip()

    @property
    def PREFIX_ROOT(self) -> str:
        default_prefix = "data/recording-assets/ai/beam"
        return (
                os.getenv("S3_PREFIX_ROOT")
                or os.getenv("AWS_STORAGE_PATH")
                or default_prefix
        ).strip().strip("/")


class BasicAuthConfig:
    @property
    def USERNAME(self) -> str:
        return (
            os.getenv("AUTH_USERNAME")
            or os.getenv("BASIC_AUTH_USERNAME")
            or "admin"
        ).strip()

    @property
    def PASSWORD(self) -> str:
        return (
            os.getenv("AUTH_PASSWORD")
            or os.getenv("BASIC_AUTH_PASSWORD")
            or "admin"
        ).strip()


@dataclass
class MediaPipeDetectionConfig:
    MIN_DETECTION_CONFIDENCE: float = 0.70
    MIN_TRACKING_CONFIDENCE: float = 0.70

    FACE_MESH_LEFT_EYE_INDICES: Tuple[int, ...] = (
        33, 133, 160, 159, 158, 144, 145, 153,
    )
    FACE_MESH_RIGHT_EYE_INDICES: Tuple[int, ...] = (
        362, 263, 387, 386, 385, 373, 374, 380,
    )
    FACE_MESH_LEFT_IRIS_INDICES: Tuple[int, ...] = (474, 475, 476, 477)
    FACE_MESH_RIGHT_IRIS_INDICES: Tuple[int, ...] = (469, 470, 471, 472)
    FACE_MESH_LEFT_EYE_CORNER_INDICES: Tuple[int, ...] = (33, 133)
    FACE_MESH_RIGHT_EYE_CORNER_INDICES: Tuple[int, ...] = (362, 263)
    HEAD_POSE_LANDMARK_INDICES: Tuple[int, ...] = (1, 152, 33, 263, 61, 291)
    HEAD_POSE_MODEL_POINTS_MM: Tuple[Tuple[float, float, float], ...] = (
        (0.0, 0.0, 0.0),
        (0.0, -330.0, -65.0),
        (-225.0, 170.0, -135.0),
        (225.0, 170.0, -135.0),
        (-150.0, -150.0, -125.0),
        (150.0, -150.0, -125.0),
    )

    GAZE_HORIZONTAL_THRESHOLD: float = 10.0
    GAZE_VERTICAL_THRESHOLD: float = 6.0
    HEAD_YAW_THRESHOLD: float = 20.0
    HEAD_PITCH_THRESHOLD: float = 13.0
    HEAD_ROLL_THRESHOLD: float = 18.0

    EYE_ASPECT_RATIO_THRESHOLD: float = 0.18
    MIN_IRIS_VISIBILITY: float = 0.45
    BLINK_EAR_THRESHOLD: float = 0.14

    GAZE_CONFIDENCE_MULTIPLIER: float = 1.0
    POSE_CONFIDENCE_MULTIPLIER: float = 1.0

    MIN_CONFIDENCE_THRESHOLD: float = 0.60
    EYE_MIN_CONFIDENCE_THRESHOLD: float = 0.60

    # Same velocity bands as Intel; used by velocity labelling in `detection_service`.
    VELOCITY_SLOW_MAX: float = 8.0
    VELOCITY_MODERATE_MAX: float = 25.0


@dataclass
class IntelDetectionConfig:
    INTEL_DEVICE: str    = field(
        default_factory=lambda: (os.getenv("INTEL_DEVICE") or "CPU").strip()
    )
    INTEL_PRECISION: str = field(
        default_factory=lambda: (os.getenv("INTEL_PRECISION") or "FP16-INT8").strip()
    )
    INTEL_EYE_STATE_PRECISION: str = field(
        default_factory=lambda: (os.getenv("INTEL_EYE_STATE_PRECISION") or "FP16").strip()
    )
    INTEL_MODELS_DIR: str = field(
        default_factory=lambda: str(PRETRAINED_MODEL_DIR.resolve())
    )

    MIN_DETECTION_CONFIDENCE: float  = 0.72
    MIN_TRACKING_CONFIDENCE: float   = 0.65

    FACE_DETECTOR_CONFIDENCE_THRESHOLD: float = 0.6
    FACE_DETECTOR_RAW_MIN_CONFIDENCE: float = 0.15
    EYE_OPEN_PROB_THRESHOLD: float = 0.55

    GAZE_HORIZONTAL_THRESHOLD: float = 20.0
    # Set to -1.0 if left/right appears reversed due to camera mirroring.
    GAZE_HORIZONTAL_SIGN: float = field(
        default_factory=lambda: float((os.getenv("GAZE_HORIZONTAL_SIGN") or "-1.0").strip())
    )

    GAZE_VERTICAL_THRESHOLD: float   = 20.0
    # Set to -1.0 if up/down appears reversed on this camera feed.
    GAZE_VERTICAL_SIGN: float = field(
        default_factory=lambda: float((os.getenv("GAZE_VERTICAL_SIGN") or "-1.0").strip())
    )

    HEAD_YAW_THRESHOLD: float   = 22.0
    # Set to -1.0 if head left/right appears reversed.
    HEAD_YAW_SIGN: float = field(
        default_factory=lambda: float((os.getenv("HEAD_YAW_SIGN") or "-1.0").strip())
    )
    HEAD_PITCH_THRESHOLD: float = 22.0
    # Set to -1.0 if head up/down appears reversed.
    HEAD_PITCH_SIGN: float = field(
        default_factory=lambda: float((os.getenv("HEAD_PITCH_SIGN") or "-1.0").strip())
    )
    HEAD_ROLL_THRESHOLD: float  = 15.0

    EYE_ASPECT_RATIO_THRESHOLD: float = 0.18
    MIN_IRIS_VISIBILITY: float        = 0.42
    BLINK_EAR_THRESHOLD: float        = 0.13

    BLINK_RATE_LOW_THRESHOLD: float  = 3.0    # blinks/min — too focused
    BLINK_RATE_HIGH_THRESHOLD: float = 35.0   # blinks/min — stress/anxiety

    GAZE_CONFIDENCE_MULTIPLIER: float = 1.0
    POSE_CONFIDENCE_MULTIPLIER: float = 1.0

    MIN_CONFIDENCE_THRESHOLD: float    = 0.60
    EYE_MIN_CONFIDENCE_THRESHOLD: float = 0.45

    MIN_FACE_PIXEL_SIZE: int = 35

    LANDMARK_MIN_INTER_EYE_NORM: float = field(
        default_factory=lambda: float(
            (os.getenv("INTEL_LANDMARK_MIN_INTER_EYE_NORM") or "0.06").strip()
        )
    )
    LANDMARK_MAX_INTER_EYE_NORM: float = field(
        default_factory=lambda: float(
            (os.getenv("INTEL_LANDMARK_MAX_INTER_EYE_NORM") or "0.52").strip()
        )
    )
    LANDMARK_MAX_EYE_Y_DELTA_NORM: float = field(
        default_factory=lambda: float(
            (os.getenv("INTEL_LANDMARK_MAX_EYE_Y_DELTA_NORM") or "0.14").strip()
        )
    )

    # When |head| exceeds these (degrees), drop gaze-only output; head pose stays primary signal.
    INTEL_GAZE_HEAD_SUPPRESS_ABS_YAW: float = field(
        default_factory=lambda: float(
            (os.getenv("INTEL_GAZE_HEAD_SUPPRESS_ABS_YAW") or "25.0").strip()
        )
    )
    INTEL_GAZE_HEAD_SUPPRESS_ABS_PITCH: float = field(
        default_factory=lambda: float(
            (os.getenv("INTEL_GAZE_HEAD_SUPPRESS_ABS_PITCH") or "18.0").strip()
        )
    )
    INTEL_GAZE_EXTREME_CONF_SCALE: float = field(
        default_factory=lambda: float(
            (os.getenv("INTEL_GAZE_EXTREME_CONF_SCALE") or "0.55").strip()
        )
    )
    INTEL_ATTENUATE_GAZE_CONF_ON_LARGE_HEAD_POSE: bool = field(
        default_factory=lambda: _env_bool(
            "INTEL_ATTENUATE_GAZE_CONF_ON_LARGE_HEAD_POSE", False,
        ),
    )
    INTEL_GAZE_ANGLE_LEGACY_OMZ_FORMULA: bool = field(
        default_factory=lambda: _env_bool(
            "INTEL_GAZE_ANGLE_LEGACY_OMZ_FORMULA", False,
        ),
    )

    GAZE_EMA_ALPHA: float = 0.30  # smoothed = (1-alpha)*prev + alpha*current

    VELOCITY_SLOW_MAX: float     = 8.0
    VELOCITY_MODERATE_MAX: float = 25.0

    ENABLE_INTEL_EYE_OPEN_GAZE_GATE: bool = field(
        default_factory=lambda: (
            (os.getenv("INTEL_ENABLE_EYE_OPEN_GAZE_GATE") or "").strip().lower()
            in ("1", "true", "yes")
        ),
    )

    INTEL_SKIP_GAZE_ON_EYES_CLOSED: bool = field(
        default_factory=lambda: (
            (os.getenv("INTEL_SKIP_GAZE_ON_EYES_CLOSED") or "").strip().lower()
            in ("1", "true", "yes")
        ),
    )

    INTEL_FRAME_SKIP_INTERVAL: int = field(
        default_factory=lambda: max(
            1, int(os.getenv("INTEL_FRAME_SKIP_INTERVAL") or "1"),
        ),
    )

    INTEL_MODELS_LOADED: bool = False
    INTEL_MODELS_LOAD_TIME_MS: float = 0.0


@dataclass
class ObjectDetectionConfig:
    YOLO_MODEL_PATH: str = str(
        (PRETRAINED_MODEL_DIR / "YOLO" / "yolo26s_int8_openvino_model").resolve()
    )
    # Must host: yolo26s.xml, yolo26s.bin, metadata.yaml.
    YOLO_MODEL_BASE_URL: str = "https://drive.google.com/uc?export=download&id=1BGqmGnMf2mn3QDtpV2T2KVHsj8nBXh8-"
    YOLO_MODEL_CONF: float = 0.15
    YOLO_MODEL_IOU: float = 0.45
    YOLO_IMGSZ: int = 640
    YOLO_FRAME_STRIDE: int = 3

    YOLO_TARGET_CLASSES: Dict[int, str] = field(default_factory=lambda: {
        0: "person",
        63: "laptop",
        67: "cell phone",
        73: "book",
    })
    YOLO_MIN_CONF_BY_LABEL: Dict[str, float] = field(default_factory=lambda: {
        "cell phone": 0.22,
        "person": 0.55,
        "laptop": 0.30,
        "book": 0.45,
    })
    YOLO_MIN_CONF_LABEL_FALLBACK: float = 0.25

    YOLO_INIT_DURATION_SEC: float = 20.0
    YOLO_GRID_SIZE: int = 100
    YOLO_MOVE_THRESH: float = 80.0
    YOLO_PIXEL_TOL: float = 60.0
    YOLO_MISS_TOLERANCE_SEC: float = 2.0
    YOLO_STATIC_BACKGROUND_SUPPRESSION: bool = True

    YOLO_FLAG_THRESHOLDS: Dict[str, int] = field(default_factory=lambda: {
        "multi_person": 20,
        "cell_phone": 3,
        "laptop": 2,
        "book": 5,
    })

    YOLO_FACE_HEIGHT_RATIO: float = 0.28
    YOLO_FACE_TOP_OFFSET: float = 0.20
    YOLO_FACE_HALF_W_RATIO: float = 0.25
    YOLO_FACE_IOU_THRESH: float = 0.0
    YOLO_FACE_SENSITIVE_LABELS: Tuple[str, ...] = ("cell phone", "book")


@dataclass
class ProctoringConfig:
    MAX_FRAME_DIMENSION: int   = 1280
    TARGET_FPS: int            = 18
    WARMUP_SECONDS: float      = 3.0

    DETECTION_CLIENT: str = os.getenv("DETECTION_CLIENT", "mediapipe").strip().lower()

    # Auto-selected based on `DETECTION_CLIENT`.
    _detection_config: Optional[Union[MediaPipeDetectionConfig, IntelDetectionConfig]] = None

    BLINK_MIN_DURATION: float = 0.05
    BLINK_MAX_DURATION: float = 0.35
    NORMAL_BLINK_RATE_MIN: int = 5
    NORMAL_BLINK_RATE_MAX: int = 30
    ABNORMAL_BLINK_WINDOW: float = 60.0

    MIN_EVENT_DURATION: float = 0.5  # HEAD_MOVEMENT MIN_DURATION spec: 0.5s
    EYE_MIN_EVENT_DURATION: float = 0.4  # EYE_MOVEMENT MIN_DURATION spec: 0.4s

    # Scales gaze confidence based on head state (stable/active/extreme).
    HEAD_GATED_GAZE_ENABLED: bool = field(
        default_factory=lambda: _env_bool("HEAD_GATED_GAZE_ENABLED", True),
    )
    GAZE_DEVIATION_DEADZONE_DEG: float = 8.0
    HEAD_GAZE_CONF_SCALE_ACTIVE: float = 0.7
    HEAD_GAZE_CONF_SCALE_EXTREME: float = 0.4
    UNSTABLE_BUFFER_GAZE_CONF_SCALE: float = 0.55
    HEAD_STATE_ACTIVE_MAX_ABS_YAW: float = 35.0
    HEAD_STATE_ACTIVE_MAX_ABS_PITCH: float = 25.0
    HEAD_VIOLATION_MIN_DURATION_SEC: float = 1.0
    # Hard ceiling on a single stored gaze_* span (spec: 5s MAX_DURATION cap).
    EYE_MAX_EVENT_DURATION: float = 5.0
    # ── Intel gaze-vector eye movement detector (robust continuous events) ─────────
    # ── Final Intel Gaze Thresholds (Industry Standard) ──────────────────
    # START threshold: 10° (Intel OpenVINO standard for subtle eye movement detection)
    EYE_MOVEMENT_THRESHOLD_DEG: float = 10.0
    # END threshold: 6° (tighter hysteresis for clean start/end per Intel spec)
    EYE_MOVEMENT_END_THRESHOLD_DEG: float = 6.0
    # Minimum event duration: 0.3s (captures real behavior, filters accidental spikes)
    EYE_MOVEMENT_MIN_DURATION_SEC: float = 0.3
    # Minimum velocity: 12°/s (Intel standard to detect natural eye movement)
    EYE_MOVEMENT_MIN_VELOCITY_DEG_PER_SEC: float = 12.0
    # Head compensation: 0.5 (effective_eye = gaze - head×0.5, prevents false positives)
    EYE_HEAD_COMPENSATION_FACTOR: float = 0.5
    # Confidence minimum: 0.6 (Intel models unreliable below this, critical for stability)
    EYE_MOVEMENT_MIN_CONFIDENCE: float = 0.6
    # Cooldown between events: 0.2s (stops rapid splitting, stabilizes logs)
    EYE_MOVEMENT_COOLDOWN_SEC: float = 0.2
    # Smoothing window: 5 frames (removes jitter, keeps latency low)
    EYE_MOVEMENT_SMOOTHING_FRAMES: int = 5
    # EMA: smooth = alpha*current + (1-alpha)*prev (alpha is new sample weight).
    EYE_MOVEMENT_EMA_ALPHA: float = 0.6
    # FSM: tolerate temporary drop below threshold without fragmenting (gap handling).
    EYE_MOVEMENT_GAP_TOLERANCE_SEC: float = 0.2
    # Post-merge: merge consecutive same-direction events within this gap.
    EYE_MOVEMENT_MERGE_GAP_SEC: float = 0.2
    # Safety cap: split continuous events longer than this (5s MAX_DURATION).
    EYE_MOVEMENT_MAX_DURATION_SEC: float = 5.0
    # Physical plausibility cap for *stored* eye movement intensity (degrees).
    # Prevents pathological atan2 outputs (~90°) from being persisted.
    EYE_MOVEMENT_PHYS_MAX_DEG: float = 45.0
    # After merge: do not persist head/eye (gaze_) rows shorter than this (noise / micro-fragments).
    POST_MERGE_STORE_MIN_HEAD_EYE_SEC: float = 1.2
    # Merged head + eye gaze: normal below this, suspicious up to HEAD_EYE_RISK_HIGH_MIN_SEC, then high_risk.
    HEAD_EYE_RISK_SUSPICIOUS_MIN_SEC: float = 2.0
    HEAD_EYE_RISK_HIGH_MIN_SEC: float = 5.0
    # Tier bump (velocity / eye–head overlap) only when span is long enough to matter.
    HEAD_EYE_VELOCITY_OVERLAP_BUMP_MIN_SEC: float = 1.5
    # Spans shorter than this are never labelled high_risk (duration / bump cap).
    HEAD_EYE_MAX_HIGH_RISK_DURATION_SEC: float = 2.0
    # Merged face_missing: minimum span to persist post-merge (`classifier` narrows tiers).
    FACE_MISSING_STORE_MIN_SEC: float = 2.0
    # Classifier tiers (merged span): < NORMAL_MAX → normal; … → suspicious; else high_risk.
    FACE_MISSING_CLASSIFY_IGNORE_SEC: float = 2.0
    FACE_MISSING_CLASSIFY_NORMAL_MAX_SEC: float = 5.0
    FACE_MISSING_CLASSIFY_SUSPICIOUS_MAX_SEC: float = 15.0
    # Kept for backward-compat; classifier uses CLASSIFY_* above.
    FACE_MISSING_HIGH_MIN_SEC: float = 15.0
    # Burst of face-missing fragments in this window ⇒ escalate tier.
    FACE_MISSING_FREQUENCY_WINDOW_SEC: float = 20.0
    FACE_MISSING_FREQUENCY_BOOST_MIN_EVENTS: int = 3
    # Merged fragments: discard spans shorter than this after merge/cap split.
    FACE_MISSING_MICRO_FRAGMENT_DROP_SEC: float = 1.5
    # Hard cap per stored face_missing row (tracker may emit longer raw runs).
    FACE_MISSING_MERGED_MAX_SEGMENT_SEC: float = 60.0
    # Frames the same direction must persist before ViolationTracker starts an event (1 = off).
    VIOLATION_HYSTERESIS_FRAMES: int = 1
    EVENT_GAP_TOLERANCE: float = 0.20
    # Adjacent-event merge ceiling (violations pipeline); aligned with FM merger spec.
    EVENT_MERGE_MAX_GAP_SEC: float = 0.9
    # Hysteresis: pitch direction stays latched until |pitch| drops this far below threshold.
    PITCH_DIRECTION_RELEASE_MARGIN_DEG: float = 2.0
    # Single head timeline: raw head_* segments longer than this are split per spec (8s MAX_DURATION).
    HEAD_MOVEMENT_MAX_SEGMENT_SEC: float = 8.0

    FRAME_VALIDATION_MIN_MEAN_GRAY: float = 1.0
    FRAME_VALIDATION_MIN_STD_GRAY: float = 1.0

    MIN_VELOCITY_THRESHOLD: float = 5.0
    SUSPICIOUS_VELOCITY_THRESHOLD: float = 25.0
    HIGH_RISK_VELOCITY_THRESHOLD: float = 50.0
    VELOCITY_HISTORY_SIZE: int = 10

    FACE_OCCLUSION_THRESHOLD: float = 0.35
    MIN_MULTIPLE_FACE_DURATION: float = 0.2

    # Face-missing FSM thresholds (Spec v1.0).
    FACE_DETECTOR_PRESENT_THRESHOLD: float = 0.60
    FACE_DETECTOR_LOW_THRESHOLD: float = 0.45
    FACE_DETECTOR_CANDIDATE_THRESHOLD: float = 0.20
    FACE_MISSING_ARM_THRESHOLD: float = 0.20
    FACE_CONF_SMOOTH_ALPHA: float = 0.40              # smooth = (1-α)·prev + α·raw
    FACE_MISSING_ENTER_DELAY_SEC: float = 0.60        # Spec: START ≥ 0.6s (face missing threshold)
    RECOVERY_STABLE_SECONDS: float = 0.30             # Spec: END ≥ 0.3s (face recovery threshold)
    FACE_MISSING_MIN_DURATION: float = 0.6  # Spec: START ≥ 0.6s
    FACE_MISSING_GAP_TOLERANCE: float = 0.3  # Spec: gap handling 0.3s
    FACE_MISSING_MIN_FRAMES: int = 12
    FACE_MISSING_MIN_CONSECUTIVE_FRAMES: int = 3
    FACE_MISSING_IGNORE_BELOW_SEC: float = 0.6        # Spec minimum gap/threshold
    FACE_MISSING_RECOVERY_THRESHOLD: float = 0.50
    FACE_MISSING_SSD_PRESENCE_MIN_CONF: float = 0.20
    FACE_MISSING_IMMEDIATE_EXIT_SMOOTH_CONF: float = 0.30
    FACE_MISSING_IMMEDIATE_EXIT_RAW_CONF: float = 0.50
    FACE_MISSING_TRACKER_MAX_ACTIVE_SEC: float = 15.0
    FACE_MISSING_FALLBACK_SEGMENT_BOUND_SEC: float = 15.0  # Aligned with spec hard cap
    FACE_MISSING_MERGED_MAX_SEGMENT_SEC: float = 15.0
    FACE_MISSING_FALLBACK_HEAD_MIN_CONF: float = 0.20
    FACE_MISSING_FALLBACK_GAZE_MIN_CONF: float = 0.20
    FACE_MISSING_SUDDEN_DROP_PER_SEC: float = 0.45
    FACE_MISSING_CONF_VELOCITY_HIGH: float = 0.80      # event severity velocity label
    FACE_MISSING_INTENSITY_HIGH: float = 0.70        # severity uses max(1 - smooth_conf)
    FACE_MISSING_AVG_CONF_DOWNGRADE_CEILING: float = 0.20
    MULTIPLE_FACE_MIN_DURATION: float = 0.5
    # Eye + head intervals overlapping by this many seconds bumps eye event risk tier.
    HYBRID_EYE_HEAD_MIN_OVERLAP_SEC: float = 0.25
    # When head turn and gaze disagree on axis/direction, gaze is still tracked. When they
    # match, suppress gaze on that axis if head intensity exceeds gaze × this ratio.
    HEAD_EYE_SUPPRESS_RATIO: float = 1.2

    REPORT_ONLY_HIGH_RISK: bool = False
    MIN_HEAD_INTENSITY_HIGH_RISK: float = 28.0
    MIN_EYE_INTENSITY_HIGH_RISK: float = 8.0
    MIN_HEAD_DURATION_HIGH_RISK: float = 0.8

    STORE_EVIDENCE_FRAMES: bool = True
    MAX_EVIDENCE_FRAMES_PER_ALERT: int = 3

    ENABLE_ASYNC_PROCESSING: bool  = True
    MAX_VIDEO_SIZE_MB: int         = 500
    ALLOWED_VIDEO_FORMATS: list    = None

    ENABLE_YOLO_OBJECT_DETECTION: bool = False
    OBJECT_DETECTION_CONFIG: ObjectDetectionConfig = field(
        default_factory=ObjectDetectionConfig
    )

    # ── Context-aware Proctoring ──────────────────────────────────────────
    SAFE_DOWN_MAX_VELOCITY_DEG_PER_S: float = 4.0
    SAFE_DOWN_MAX_DURATION_SEC: float = 2.5
    SAFE_DOWN_MAX_PITCH_DEG: float = 14.0
    MIN_HEAD_INTENSITY_HIGH_RISK_PITCH: float = 22.0

    # ── Parallel Video Processing ─────────────────────────────────────────
    ENABLE_PARALLEL_PROCESSING: bool = False

    # ── Burst Detection ───────────────────────────────────────────────────
    BURST_WINDOW_SEC: float = 20.0
    BURST_MIN_EVENTS: int = 4

    # ── Cheating Likeliness Scoring Weights ───────────────────────────────
    WEIGHT_HRD: float = 0.30
    WEIGHT_ERD: float = 0.40
    WEIGHT_RTR: float = 0.20
    WEIGHT_BF: float = 0.10
    HIGH_RISK_EVENT_MULTIPLIER: float = 2.0

    # ── Legacy Scoring ────────��───────────────────────────────────────────
    SCORE_LINEAR_SCALE: float = 3.6
    SCORE_LINEAR_OFFSET: float = 1.0
    FACE_RATIO_PENALTY_THRESHOLD: float = 0.04
    FACE_RATIO_PENALTY_MULTIPLIER: float = 20.0

    # ── Risk Levels ───────────────────────────────────────────────��───────
    RISK_LOW_MAX: int = 30
    RISK_MODERATE_MAX: int = 60
    RISK_SUSPICIOUS_MAX: int = 80

    WEIGHT_GAZE: float = 0.35
    WEIGHT_HEAD: float = 0.40
    WEIGHT_FACE: float = 0.25

    COUNT_WEIGHT_EYE_GAZE: float = 1.1
    COUNT_WEIGHT_MILD_HEAD: float = 0.6
    COUNT_WEIGHT_MAJOR_HEAD: float = 1.3
    COUNT_WEIGHT_FACE_MISSING: float = 4.0
    COUNT_WEIGHT_MULTIPLE_FACES: float = 6.0

    DURATION_WEIGHT_MILD: float = 0.2
    DURATION_WEIGHT_SUSPICIOUS: float = 0.5
    DURATION_WEIGHT_HIGH_RISK: float = 1.0

    INTENSITY_WEIGHT_SLIGHT: float = 0.3
    INTENSITY_WEIGHT_MODERATE: float = 0.7
    INTENSITY_WEIGHT_EXTREME: float = 1.4

    def __post_init__(self):
        if self.ALLOWED_VIDEO_FORMATS is None:
            self.ALLOWED_VIDEO_FORMATS = ['.mp4', '.avi', '.mov', '.webm', '.mkv']

        self._init_detection_config()

    def _init_detection_config(self) -> None:
        if self.DETECTION_CLIENT == "intel":
            self._detection_config = IntelDetectionConfig()
        else:
            self._detection_config = MediaPipeDetectionConfig()

    def get_detection_config(
        self,
    ) -> Union[MediaPipeDetectionConfig, IntelDetectionConfig]:
        if self._detection_config is None:
            self._init_detection_config()
        return self._detection_config

    def get_default_thresholds(self) -> Dict[str, float]:
        cfg = self.get_detection_config()
        return {
            'eye_horizontal': cfg.GAZE_HORIZONTAL_THRESHOLD,
            'eye_vertical': cfg.GAZE_VERTICAL_THRESHOLD,
            'yaw': cfg.HEAD_YAW_THRESHOLD,
            'pitch': cfg.HEAD_PITCH_THRESHOLD,
            'roll': cfg.HEAD_ROLL_THRESHOLD,
            'min_event_duration': self.MIN_EVENT_DURATION,
            'pitch_release_margin_deg': self.PITCH_DIRECTION_RELEASE_MARGIN_DEG,
        }

    def get_object_detection_config(self) -> ObjectDetectionConfig:
        return self.OBJECT_DETECTION_CONFIG

    def __getattr__(self, name: str):
        if name.startswith("YOLO_"):
            obj_cfg = object.__getattribute__(self, "OBJECT_DETECTION_CONFIG")
            if hasattr(obj_cfg, name):
                return getattr(obj_cfg, name)
        raise AttributeError(f"{self.__class__.__name__!s} has no attribute {name!r}")


class SchedulerConfig:
    MAX_RETRIES: int = 3

    @property
    def MIN_INTERVIEW_CREATED_DATE(self) -> Optional[str]:
        # Optional cutoff date (YYYY-MM-DD) used by the scheduler eligibility query.
        raw = (os.getenv("SCHEDULER_MIN_INTERVIEW_CREATED_DATE") or "").strip()
        if not raw:
            return None
        # Validate format early so we fail fast on misconfiguration.
        date.fromisoformat(raw)  # raises ValueError if invalid
        return raw

    @property
    def INTERVAL_SECONDS(self) -> int:
        raw = os.getenv("SCHEDULER_INTERVAL_SECONDS", "3600") or "3600"
        return max(1, int(raw))

    @property
    def TIMEZONE(self) -> str:
        return (os.getenv("SCHEDULER_TIMEZONE", "UTC") or "UTC").strip()

    @property
    def JOB_COALESCE(self) -> bool:
        v = (os.getenv("SCHEDULER_JOB_COALESCE", "true") or "true").strip().lower()
        return v in ("1", "true", "yes", "y")

    @property
    def JOB_MAX_INSTANCES(self) -> int:
        raw = os.getenv("SCHEDULER_JOB_MAX_INSTANCES", "1") or "1"
        return max(1, int(raw))


# ── Singleton Instances ───────────────────────────────────────────────────────

PATH_CONFIG = PathConfig()
CORS_CONFIG = CORSConfig()
RATE_LIMIT_CONFIG = RateLimitConfig()
PROCTORING_CONFIG = ProctoringConfig()
S3_CONFIG = S3Config()
BASIC_AUTH_CONFIG = BasicAuthConfig()
PROCTORING_DB_CONFIG = ProctoringDatabaseConfig()
SCHEDULER_CONFIG     = SchedulerConfig()
