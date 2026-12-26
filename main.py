from time import time
import cv2

from exercise_analyzer import LateralRaiseAnalyzer
from hud_renderer import HUDRenderer
from pose_detector import PoseDetector


def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Could not open webcam (camera index 0). Please check your camera connection.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    detector = PoseDetector()
    analyzer = LateralRaiseAnalyzer()
    renderer = HUDRenderer(mirrored=True)

    last_print_time = time()
    prev_frame_time = time()
    fps = 0.0
    last_rep_count = 0
    last_frame = None

    try:
        while cap.isOpened():
            current_time = time()
            dt = current_time - prev_frame_time
            prev_frame_time = current_time
            if dt > 0:
                inst_fps = 1.0 / dt
                fps = inst_fps if fps == 0.0 else (0.85 * fps + 0.15 * inst_fps)

            ret, frame = cap.read()
            if not ret:
                print("[WARNING] Failed to read frame from webcam. Exiting.")
                break

            frame = cv2.flip(frame, 1)
            last_frame = frame.copy()

            results = detector.detect(frame)
            keypoints = detector.extract_keypoints(results)
            status = analyzer.update(keypoints)

            rep_changed = status["rep_count"] != last_rep_count
            if rep_changed or (current_time - last_print_time >= 0.5):
                if not keypoints:
                    print("No person detected.")
                else:
                    sym_text = (
                        f"{status['symmetry']:.1f}%"
                        if status["symmetry"] is not None
                        else "None"
                    )
                    feedback_text = ", ".join(status["feedback"]) if status["feedback"] else "-"
                    print(
                        f"Reps: {status['rep_count']} | "
                        f"Stage: {status['stage']} | "
                        f"Symmetry: {sym_text} | "
                        f"Feedback: {feedback_text}"
                    )
                last_rep_count = status["rep_count"]
                last_print_time = current_time

            rendered_frame = renderer.render(frame, keypoints, status, fps=fps)
            cv2.imshow("Lateral Raise Coach", rendered_frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("r"):
                analyzer.reset()
                last_rep_count = 0
                print("[INFO] Session reset.")
            elif key == ord("d"):
                arm_keys = (
                    "left_shoulder",
                    "right_shoulder",
                    "left_elbow",
                    "right_elbow",
                    "left_wrist",
                    "right_wrist",
                )
                coords_debug = {k: keypoints.get(k) for k in arm_keys if k in keypoints}
                angles_debug = {
                    k: f"{v:.1f}" if v is not None else "None"
                    for k, v in status["angles"].items()
                }
                print(f"[DEBUG] Coords: {coords_debug} | Angles: {angles_debug}")

        summary = analyzer.get_summary()
        print("\n=== Workout Summary ===")
        print(f"Total Reps: {summary['total_reps']}")
        print(f"Good Reps: {summary['good_reps']}")
        print(f"Form Accuracy: {summary['form_accuracy']:.1f}%")
        print(f"Avg Tempo: {summary['avg_tempo']:.2f}s / rep")
        print(f"Avg Symmetry: {summary['avg_symmetry']:.1f}%")
        print(f"Most Common Error: {summary['most_common_error'] or 'None'}")

        if last_frame is not None:
            summary_frame = renderer.render_summary_card(last_frame, summary)
            cv2.imshow("Lateral Raise Coach", summary_frame)
            cv2.waitKey(0)
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
