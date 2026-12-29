"""
main.py — EGVC real-time loop.

Live demo:
    python main.py --profile youtube

Evaluation session (ground-truth labeled, for the paper's confusion matrix):
    python trial_runner.py --subject p01 --run-tag baseline
    python main.py --eval trials/p01_baseline_script.csv --subject p01 --run-tag baseline

Dry run (no real key presses — safe for testing without disturbing other apps):
    python main.py --dry-run
"""

import argparse
import csv
import time
import cv2

from config import EGVCConfig
from capture import FrameGrabber
from landmarks import LandmarkDetector
from ear import eye_aspect_ratio, mean_ear, Calibrator
from gaze import bilateral_gaze, GazeSmoother
from classifier import GazeDebouncer, BlinkClassifier, WinkClassifier, GazeAction, BlinkAction, WinkAction
from dispatch import Dispatcher
from logger import EventLogger


def load_eval_script(path):
    rows = []
    with open(path) as f:
        for r in csv.DictReader(f):
            rows.append({"t_start": float(r["t_start"]), "t_end": float(r["t_end"]), "label": r["label"]})
    return rows


def label_at(eval_script, elapsed_s):
    if eval_script is None:
        return ""
    for row in eval_script:
        if row["t_start"] <= elapsed_s < row["t_end"]:
            return row["label"]
    return "neutral"


def draw_overlay(frame, cfg, calibrator, gaze_xy, fps, last_action, quality_warning, gt_label=None):
    y = 24
    lines = [
        f"Profile: {cfg.profile}   FPS: {fps:.1f}",
        f"EAR thr L/R: {calibrator.left_threshold}/{calibrator.right_threshold}"
        if calibrator.done else f"Calibrating... {calibrator.progress}/{cfg.calibration.num_frames}",
        f"Gaze x,y: {gaze_xy[0]:.2f}, {gaze_xy[1]:.2f}" if gaze_xy else "Gaze: --",
        f"Last action: {last_action or '--'}",
    ]
    if quality_warning:
        lines.append(f"WARNING: {quality_warning}")
    if gt_label is not None:
        lines.append(f"[EVAL] Prompt: {gt_label}")

    for line in lines:
        cv2.putText(frame, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        y += 26
    return frame


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="youtube", choices=["youtube", "generic"])
    ap.add_argument("--dry-run", action="store_true", help="Don't actually send keystrokes")
    ap.add_argument("--eval", default=None, help="Path to a trial_runner.py script CSV")
    ap.add_argument("--subject", default="anon")
    ap.add_argument("--run-tag", default="default")
    ap.add_argument("--no-window", action="store_true", help="Headless mode (still logs, no cv2.imshow)")
    args = ap.parse_args()

    cfg = EGVCConfig()
    cfg.profile = args.profile
    cfg.run_tag = args.run_tag

    eval_script = load_eval_script(args.eval) if args.eval else None
    session_start = time.time()   # used for log filename only
    eval_clock_start = None       # set once calibration completes; eval timing is relative to this

    grabber = FrameGrabber(cfg.camera)
    detector = LandmarkDetector(cfg.landmarks)
    calibrator = Calibrator(cfg.calibration)
    smoother = GazeSmoother(cfg.gaze)
    gaze_debouncer = GazeDebouncer(cfg.gaze)
    blink_clf = BlinkClassifier(cfg.blink)
    wink_clf = WinkClassifier(cfg.blink)
    dispatcher = Dispatcher(profile_name=cfg.profile, dry_run=args.dry_run)

    log_path = f"logs/{args.subject}_{cfg.run_tag}_{int(session_start)}.csv"
    logger = EventLogger(log_path, run_tag=cfg.run_tag)

    prev_t = time.time()
    fps = 0.0
    last_action_desc = None

    try:
        while True:
            fr = grabber.read()
            frame_rgb = cv2.cvtColor(fr.frame_bgr, cv2.COLOR_BGR2RGB)
            face = detector.process(frame_rgb, fr.frame_bgr.shape[1], fr.frame_bgr.shape[0])

            now = time.time()
            fps = 0.9 * fps + 0.1 * (1.0 / max(1e-6, now - prev_t))
            prev_t = now

            gaze_xy = None
            predicted_action_name = ""
            dispatched = False

            if face.found:
                left_ear = eye_aspect_ratio(face.left.ear_points)
                right_ear = eye_aspect_ratio(face.right.ear_points)
                raw_gx, raw_gy = bilateral_gaze(face.left, face.right)

                if not calibrator.done:
                    calibrator.add_frame(left_ear, right_ear, raw_gx, raw_gy)
                    if calibrator.done:
                        smoother.set_bias(calibrator.bias_x, calibrator.bias_y)
                        if eval_script is not None:
                            eval_clock_start = now
                            print(f"Calibration complete — eval prompt timer starting now.")
                else:
                    ear_mean_val = mean_ear(left_ear, right_ear)
                    thr_mean = (calibrator.left_threshold + calibrator.right_threshold) / 2.0
                    eye_currently_closed = ear_mean_val < thr_mean

                    gaze_action = GazeAction.NONE
                    if not eye_currently_closed:
                        # Only feed gaze estimation with frames where the eye is open —
                        # iris landmarks are unreliable mid-blink and cause spurious
                        # gaze spikes that cross-trigger direction gestures.
                        gx, gy = smoother.update(raw_gx, raw_gy)
                        gaze_xy = (gx, gy)
                        gaze_action = gaze_debouncer.update(gx, gy, now=now)

                    blink_action = blink_clf.update(ear_mean_val, thr_mean, now=now)
                    if blink_action != BlinkAction.NONE:
                        wink_clf.notify_bilateral_blink(now=now)
                    wink_action = wink_clf.update(
                        left_ear, right_ear,
                        calibrator.left_threshold, calibrator.right_threshold, now=now,
                    )

                    action = None
                    if gaze_action != GazeAction.NONE:
                        action = gaze_action
                    elif blink_action != BlinkAction.NONE:
                        action = blink_action
                    elif wink_action != WinkAction.NONE:
                        action = wink_action

                    if action is not None:
                        desc = dispatcher.dispatch(action)
                        if desc:
                            last_action_desc = desc
                            predicted_action_name = action.value
                            dispatched = True
                            print(f"[{now:.3f}] Sent action: {action.value} ({desc})")

                thr_l = calibrator.left_threshold
                thr_r = calibrator.right_threshold
            else:
                left_ear = right_ear = 0.0
                thr_l = thr_r = None

            gt_label = None
            if eval_script is not None and eval_clock_start is not None:
                gt_label = label_at(eval_script, now - eval_clock_start)

            logger.log(
                frame_index=fr.frame_index,
                ear_left=left_ear, ear_right=right_ear,
                thr_left=thr_l, thr_right=thr_r,
                gaze_x=gaze_xy[0] if gaze_xy else 0.0,
                gaze_y=gaze_xy[1] if gaze_xy else 0.0,
                brightness=fr.brightness, sharpness=fr.sharpness,
                quality_warning=fr.quality_warning,
                predicted_action=predicted_action_name,
                dispatched=dispatched,
                ground_truth_label=gt_label or "",
            )

            if not args.no_window:
                frame = draw_overlay(fr.frame_bgr, cfg, calibrator, gaze_xy, fps,
                                      last_action_desc, fr.quality_warning, gt_label)
                cv2.imshow("EGVC", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            if (eval_script is not None and eval_clock_start is not None
                    and (now - eval_clock_start) > eval_script[-1]["t_end"]):
                print("Evaluation script complete.")
                break

    finally:
        logger.close()
        grabber.release()
        detector.close()
        cv2.destroyAllWindows()
        print(f"Log written to {log_path}")


if __name__ == "__main__":
    main()
