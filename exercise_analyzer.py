import time
from collections import Counter, deque
import numpy as np


class LateralRaiseAnalyzer:
    def __init__(self, mirrored=True, alpha=0.4):
        self.mirrored = mirrored
        self.alpha = alpha

        # Counting thresholds (Hysteresis)
        self.down_threshold = 30.0
        self.up_threshold = 75.0

        # Form correction thresholds
        self.over_raise_threshold = 105.0
        self.min_elbow_angle = 135.0
        self.max_asymmetry = 15.0

        # State variables
        self.stage = "DOWN"
        self.rep_count = 0
        self.smoothed_angles = {}

        # Per-rep tracking
        self.rep_start_time = None
        self.current_rep_errors = set()
        self.current_rep_symmetries = []
        self.rep_history = []
        self.error_debounce_frames = 5
        self.error_frame_counts = {
            "Over-raising": 0,
            "Bent Elbows": 0,
            "Asymmetry": 0,
        }

        # Live chart buffers
        self.left_history = deque(maxlen=100)
        self.right_history = deque(maxlen=100)

    @staticmethod
    def calculate_angle(a, b, c):
        a = np.array(a, dtype=float)
        b = np.array(b, dtype=float)
        c = np.array(c, dtype=float)

        radians = np.arctan2(c[1] - b[1], c[0] - b[0]) - np.arctan2(a[1] - b[1], a[0] - b[0])
        angle = abs(np.degrees(radians))

        if angle > 180.0:
            angle = 360.0 - angle

        return float(angle)

    def _compute_arm_angles(self, keypoints, side):
        shoulder = keypoints.get(f"{side}_shoulder")
        elbow = keypoints.get(f"{side}_elbow")
        wrist = keypoints.get(f"{side}_wrist")
        hip = keypoints.get(f"{side}_hip")

        if shoulder is None or elbow is None:
            raise_angle = None
        else:
            if hip is None:
                hip = (shoulder[0], shoulder[1] + 100)
            raise_angle = self.calculate_angle(hip, shoulder, elbow)

        if shoulder is None or elbow is None or wrist is None:
            elbow_angle = None
        else:
            elbow_angle = self.calculate_angle(shoulder, elbow, wrist)

        return raise_angle, elbow_angle

    def extract_angles(self, keypoints):
        yolo_left_raise, yolo_left_elbow = self._compute_arm_angles(keypoints, "left")
        yolo_right_raise, yolo_right_elbow = self._compute_arm_angles(keypoints, "right")

        if self.mirrored:
            return {
                "left_raise": yolo_right_raise,
                "right_raise": yolo_left_raise,
                "left_elbow": yolo_right_elbow,
                "right_elbow": yolo_left_elbow,
            }

        return {
            "left_raise": yolo_left_raise,
            "right_raise": yolo_right_raise,
            "left_elbow": yolo_left_elbow,
            "right_elbow": yolo_right_elbow,
        }

    def _smooth_angles(self, raw_angles):
        for key, new_value in raw_angles.items():
            if new_value is None:
                self.smoothed_angles[key] = None
            else:
                prev_value = self.smoothed_angles.get(key)
                if prev_value is None:
                    self.smoothed_angles[key] = float(new_value)
                else:
                    self.smoothed_angles[key] = (
                        self.alpha * new_value + (1.0 - self.alpha) * prev_value
                    )
        return dict(self.smoothed_angles)

    def _reset_current_rep(self):
        self.rep_start_time = None
        self.current_rep_errors.clear()
        self.current_rep_symmetries.clear()
        for err_name in self.error_frame_counts:
            self.error_frame_counts[err_name] = 0

    def _check_form(self, angles):
        left_raise = angles.get("left_raise")
        right_raise = angles.get("right_raise")
        left_elbow = angles.get("left_elbow")
        right_elbow = angles.get("right_elbow")

        feedback = []
        if left_raise is None or right_raise is None:
            return feedback, None

        diff = abs(left_raise - right_raise)
        symmetry = max(0.0, 100.0 - diff * 2.5)
        frame_errors = set()

        if left_raise > 35.0 or right_raise > 35.0:
            if left_raise > self.over_raise_threshold or right_raise > self.over_raise_threshold:
                feedback.append("Lower arms slightly")
                frame_errors.add("Over-raising")

            if (left_elbow is not None and left_elbow < self.min_elbow_angle) or (
                right_elbow is not None and right_elbow < self.min_elbow_angle
            ):
                feedback.append("Keep elbows straighter")
                frame_errors.add("Bent Elbows")

            if diff > self.max_asymmetry:
                if left_raise < right_raise:
                    feedback.append("Raise LEFT arm higher")
                else:
                    feedback.append("Raise RIGHT arm higher")
                frame_errors.add("Asymmetry")

            if not feedback:
                feedback.append("Good Form!")

        # Debounce errors so a single noisy frame doesn't fail the whole rep
        for err_name in self.error_frame_counts:
            if err_name in frame_errors:
                self.error_frame_counts[err_name] += 1
                if self.error_frame_counts[err_name] >= self.error_debounce_frames:
                    self.current_rep_errors.add(err_name)
            else:
                self.error_frame_counts[err_name] = 0

        return feedback, symmetry

    def update(self, keypoints):
        raw_angles = self.extract_angles(keypoints)
        smoothed = self._smooth_angles(raw_angles)

        left_raise = smoothed.get("left_raise")
        right_raise = smoothed.get("right_raise")

        progress = 0.0
        symmetry = None
        feedback = []

        if left_raise is not None and right_raise is not None:
            self.left_history.append(left_raise)
            self.right_history.append(right_raise)

            avg_raise = (left_raise + right_raise) / 2.0
            progress = float(
                np.interp(avg_raise, [self.down_threshold, self.up_threshold], [0, 100])
            )

            # Start tracking a new rep, or reset on false start back to DOWN
            if self.stage == "DOWN":
                if avg_raise > self.down_threshold:
                    if self.rep_start_time is None:
                        self._reset_current_rep()
                        self.rep_start_time = time.time()
                else:
                    self._reset_current_rep()

            feedback, symmetry = self._check_form(smoothed)

            if self.rep_start_time is not None and symmetry is not None:
                self.current_rep_symmetries.append(symmetry)

            # State machine: DOWN -> UP -> DOWN
            if (
                self.stage == "DOWN"
                and left_raise >= self.up_threshold
                and right_raise >= self.up_threshold
            ):
                self.stage = "UP"
            elif (
                self.stage == "UP"
                and left_raise <= self.down_threshold
                and right_raise <= self.down_threshold
            ):
                self.rep_count += 1
                duration = (
                    time.time() - self.rep_start_time
                    if self.rep_start_time is not None
                    else 0.0
                )
                if duration < 1.0:
                    self.current_rep_errors.add("Too Fast")

                avg_symmetry = (
                    float(np.mean(self.current_rep_symmetries))
                    if self.current_rep_symmetries
                    else symmetry
                )
                self.rep_history.append(
                    {
                        "rep": self.rep_count,
                        "duration": duration,
                        "is_good": len(self.current_rep_errors) == 0,
                        "avg_symmetry": avg_symmetry,
                        "errors": sorted(self.current_rep_errors),
                    }
                )

                self.stage = "DOWN"
                self._reset_current_rep()

        return {
            "angles": smoothed,
            "rep_count": self.rep_count,
            "stage": self.stage,
            "progress": progress,
            "symmetry": symmetry,
            "feedback": feedback,
            "history": {
                "left": self.left_history,
                "right": self.right_history,
            },
        }

    def reset(self):
        self.stage = "DOWN"
        self.rep_count = 0
        self.smoothed_angles.clear()
        self.rep_history.clear()
        self.left_history.clear()
        self.right_history.clear()
        self._reset_current_rep()

    def get_summary(self):
        if not self.rep_history:
            return {
                "total_reps": 0,
                "good_reps": 0,
                "form_accuracy": 0.0,
                "avg_tempo": 0.0,
                "avg_symmetry": 0.0,
                "most_common_error": None,
            }

        total_reps = len(self.rep_history)
        good_reps = sum(1 for rep in self.rep_history if rep["is_good"])
        form_accuracy = (good_reps / total_reps) * 100.0
        avg_tempo = float(np.mean([rep["duration"] for rep in self.rep_history]))

        sym_values = [
            rep["avg_symmetry"]
            for rep in self.rep_history
            if rep["avg_symmetry"] is not None
        ]
        avg_symmetry = float(np.mean(sym_values)) if sym_values else 0.0

        error_counter = Counter(
            err for rep in self.rep_history for err in rep["errors"]
        )
        most_common_error = error_counter.most_common(1)[0][0] if error_counter else None

        return {
            "total_reps": total_reps,
            "good_reps": good_reps,
            "form_accuracy": form_accuracy,
            "avg_tempo": avg_tempo,
            "avg_symmetry": avg_symmetry,
            "most_common_error": most_common_error,
        }
