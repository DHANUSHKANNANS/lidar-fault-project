"""
config.py — Single source of truth for every tunable parameter in EGVC.

Keeping every constant here (instead of scattered across modules) is what
makes an ablation study possible: to test "hold counter = 6 vs 8 vs 10",
you only ever edit this file, never the algorithm code. Log the run_tag
alongside results (evaluate.py uses it to compare configs).
"""

from dataclasses import dataclass, field


@dataclass
class CameraConfig:
    width: int = 1280
    height: int = 720
    fps_target: int = 30
    device_index: int = 0
    mirror: bool = True
    # Image-quality gating thresholds (Sec. IV-A of the paper)
    brightness_min: float = 45.0
    sharpness_min: float = 35.0


@dataclass
class LandmarkConfig:
    # MediaPipe FaceMesh landmark indices (Table I in the paper)
    left_outer: int = 33
    left_inner: int = 133
    left_iris: int = 468
    left_upper: int = 159
    left_lower: int = 145
    left_ear_set: tuple = (33, 160, 158, 133, 153, 144)

    right_outer: int = 263
    right_inner: int = 362
    right_iris: int = 473
    right_upper: int = 386
    right_lower: int = 374
    right_ear_set: tuple = (362, 385, 387, 263, 373, 380)

    min_detection_confidence: float = 0.55
    min_tracking_confidence: float = 0.55
    max_num_faces: int = 1
    refine_landmarks: bool = True


@dataclass
class CalibrationConfig:
    num_frames: int = 75
    ear_valid_min: float = 0.05
    ear_valid_max: float = 0.60
    # threshold = clip(percentile_scale * median(top half), lo, hi)
    percentile_cutoff: float = 50.0     # P50 — "top half" split point
    percentile_scale: float = 0.72
    threshold_clip_lo: float = 0.14
    threshold_clip_hi: float = 0.30
    # gaze bias estimated on frames with EAR >= P40
    bias_percentile_cutoff: float = 40.0
    trimmed_mean_lo: float = 15.0
    trimmed_mean_hi: float = 85.0


@dataclass
class GazeConfig:
    smoothing_window: int = 7
    theta_x: float = 0.35
    theta_y: float = 0.42
    hold_frames: int = 8
    action_cooldown_s: float = 0.85


@dataclass
class BlinkConfig:
    min_blink_duration_s: float = 0.04
    double_blink_max_gap_s: float = 0.42
    long_blink_threshold_s: float = 1.0
    wink_min_duration_s: float = 0.22
    wink_max_duration_s: float = 0.70
    wink_open_eye_margin: float = 1.18   # other eye EAR must exceed threshold * this
    wink_suppress_after_blink_s: float = 0.25
    blink_onset_debounce_frames: int = 2  # consecutive below-threshold frames required before counting as a real closure (rejects EAR chattering noise)


@dataclass
class EGVCConfig:
    camera: CameraConfig = field(default_factory=CameraConfig)
    landmarks: LandmarkConfig = field(default_factory=LandmarkConfig)
    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)
    gaze: GazeConfig = field(default_factory=GazeConfig)
    blink: BlinkConfig = field(default_factory=BlinkConfig)
    profile: str = "youtube"   # "youtube" | "generic"
    run_tag: str = "default"   # label written into every log row, for ablation comparisons
