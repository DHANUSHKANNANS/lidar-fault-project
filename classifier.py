"""
classifier.py — Gesture classification logic.

Three independent classifiers, matching the paper's Algorithm 1 and
Algorithm 2:
  1. GazeDebouncer   — hold-counter + cooldown over directional gaze scores
  2. BlinkClassifier — bilateral closure duration -> noise/double/long blink
  3. WinkClassifier  — unilateral closure with contralateral open-eye check

All three are pure state machines: call `.update(...)` once per frame with
fresh measurements and read back an emitted action (or None).
"""

import time
from enum import Enum


class GazeAction(Enum):
    NONE = "none"
    REWIND = "rewind"
    FORWARD = "forward"
    VOLUME_UP = "volume_up"
    VOLUME_DOWN = "volume_down"


class BlinkAction(Enum):
    NONE = "none"
    PLAY_PAUSE = "play_pause"
    MUTE_UNMUTE = "mute_unmute"


class WinkAction(Enum):
    NONE = "none"
    LEFT_WINK = "left_wink"     # -> volume down
    RIGHT_WINK = "right_wink"   # -> volume up


def classify_gaze_direction(gx, gy, theta_x, theta_y):
    """Pure function version of the paper's direction rule — used both live
    and offline (evaluate.py) so ablation studies don't duplicate logic."""
    sx = abs(gx) / theta_x if theta_x > 0 else 0.0
    sy = abs(gy) / theta_y if theta_y > 0 else 0.0
    if sx < 1.0 and sy < 1.0:
        return GazeAction.NONE
    if sx >= sy:
        return GazeAction.REWIND if gx <= -theta_x else GazeAction.FORWARD
    else:
        return GazeAction.VOLUME_UP if gy <= -theta_y else GazeAction.VOLUME_DOWN


class GazeDebouncer:
    """Algorithm 1: hold-counter + per-action cooldown."""

    def __init__(self, gaze_cfg):
        self.cfg = gaze_cfg
        self.hold = {a: 0 for a in GazeAction if a != GazeAction.NONE}
        self.last_dispatch = {a: float("-inf") for a in GazeAction if a != GazeAction.NONE}

    def update(self, gx, gy, now=None) -> GazeAction:
        now = now if now is not None else time.time()
        direction = classify_gaze_direction(gx, gy, self.cfg.theta_x, self.cfg.theta_y)

        for action in self.hold:
            if action == direction:
                self.hold[action] += 1
            else:
                self.hold[action] = 0

        if direction == GazeAction.NONE:
            return GazeAction.NONE
        if self.hold[direction] < self.cfg.hold_frames:
            return GazeAction.NONE
        if (now - self.last_dispatch[direction]) < self.cfg.action_cooldown_s:
            return GazeAction.NONE

        self.last_dispatch[direction] = now
        return direction


class BlinkClassifier:
    """Algorithm 2: bilateral closure duration classifier, with a small
    frame-count debounce on closure onset to reject single-frame EAR noise
    (tracking jitter chattering across the threshold is not a real blink)."""

    def __init__(self, blink_cfg, onset_debounce_frames=None):
        self.cfg = blink_cfg
        self.onset_debounce_frames = (
            onset_debounce_frames if onset_debounce_frames is not None
            else getattr(blink_cfg, "blink_onset_debounce_frames", 2)
        )
        self._below_streak = 0
        self._closed = False
        self._t_start = None
        self._t_last_short_blink = float("-inf")

    def update(self, ear_mean, threshold, now=None) -> BlinkAction:
        now = now if now is not None else time.time()
        action = BlinkAction.NONE

        if ear_mean < threshold:
            self._below_streak += 1
            if not self._closed and self._below_streak >= self.onset_debounce_frames:
                self._closed = True
                self._t_start = now
            return action  # still closed (or not yet confirmed), wait for release

        self._below_streak = 0
        if self._closed:
            self._closed = False
            duration = (now - self._t_start) if self._t_start is not None else 0.0

            if duration >= self.cfg.long_blink_threshold_s:
                action = BlinkAction.MUTE_UNMUTE
                self._t_last_short_blink = float("-inf")
            elif duration >= self.cfg.min_blink_duration_s:
                if (now - self._t_last_short_blink) <= self.cfg.double_blink_max_gap_s:
                    action = BlinkAction.PLAY_PAUSE
                    self._t_last_short_blink = float("-inf")
                else:
                    self._t_last_short_blink = now
            # else: too short, treated as noise

        return action

    @property
    def last_release_time(self):
        return self._t_last_short_blink


class WinkClassifier:
    """
    Unilateral closure with contralateral open-eye validation, suppressed
    for a short window after any bilateral blink to avoid misclassifying
    the tail of a normal blink as a wink.
    """

    def __init__(self, blink_cfg):
        self.cfg = blink_cfg
        self._closed_eye = None       # "left" | "right" | None
        self._t_start = None
        self._t_last_bilateral_blink = float("-inf")

    def notify_bilateral_blink(self, now=None):
        self._t_last_bilateral_blink = now if now is not None else time.time()

    def update(self, left_ear, right_ear, left_threshold, right_threshold, now=None) -> WinkAction:
        now = now if now is not None else time.time()

        if (now - self._t_last_bilateral_blink) < self.cfg.wink_suppress_after_blink_s:
            self._closed_eye = None
            return WinkAction.NONE

        left_closed = left_ear < left_threshold
        right_closed = right_ear < right_threshold
        left_open_confirmed = left_ear > left_threshold * self.cfg.wink_open_eye_margin
        right_open_confirmed = right_ear > right_threshold * self.cfg.wink_open_eye_margin

        candidate = None
        if left_closed and right_open_confirmed:
            candidate = "left"
        elif right_closed and left_open_confirmed:
            candidate = "right"

        if candidate is None:
            if self._closed_eye is not None:
                # eye just reopened — check duration
                duration = (now - self._t_start) if self._t_start is not None else 0.0
                which = self._closed_eye
                self._closed_eye = None
                if self.cfg.wink_min_duration_s <= duration <= self.cfg.wink_max_duration_s:
                    return WinkAction.LEFT_WINK if which == "left" else WinkAction.RIGHT_WINK
            return WinkAction.NONE

        if self._closed_eye != candidate:
            self._closed_eye = candidate
            self._t_start = now

        return WinkAction.NONE
