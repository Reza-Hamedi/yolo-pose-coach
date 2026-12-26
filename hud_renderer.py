import cv2
import numpy as np


class HUDRenderer:
    # BGR Color Palette
    BG_COLOR = (28, 28, 34)
    BORDER_COLOR = (75, 75, 88)
    TEXT_PRIMARY = (245, 245, 245)
    TEXT_SECONDARY = (175, 175, 185)
    GOOD_COLOR = (120, 230, 80)
    ERROR_COLOR = (75, 85, 245)
    LEFT_COLOR = (235, 200, 50)
    RIGHT_COLOR = (60, 190, 255)

    UPPER_BODY_JOINTS = (
        "left_shoulder",
        "right_shoulder",
        "left_elbow",
        "right_elbow",
        "left_wrist",
        "right_wrist",
        "left_hip",
        "right_hip",
    )

    TORSO_EDGES = (
        ("left_shoulder", "right_shoulder"),
        ("left_shoulder", "left_hip"),
        ("right_shoulder", "right_hip"),
        ("left_hip", "right_hip"),
    )

    def __init__(self, mirrored=True):
        self.mirrored = mirrored
        self.font = cv2.FONT_HERSHEY_SIMPLEX

    def _draw_glass_panel(self, frame, x1, y1, x2, y2, alpha=0.72, border_color=None):
        h, w = frame.shape[:2]
        x1, y1 = max(0, int(x1)), max(0, int(y1))
        x2, y2 = min(w, int(x2)), min(h, int(y2))
        if x2 <= x1 or y2 <= y1:
            return

        roi = frame[y1:y2, x1:x2]
        overlay = roi.copy()
        cv2.rectangle(overlay, (0, 0), (x2 - x1, y2 - y1), self.BG_COLOR, -1)
        cv2.addWeighted(overlay, alpha, roi, 1.0 - alpha, 0, dst=roi)

        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            border_color if border_color is not None else self.BORDER_COLOR,
            1,
            cv2.LINE_AA,
        )

    def _get_feedback_state(self, feedback):
        if not feedback:
            return "idle", None
        has_error = any(msg != "Good Form!" for msg in feedback)
        if has_error:
            return "error", self.ERROR_COLOR
        return "good", self.GOOD_COLOR

    def _side_color(self, yolo_side):
        real_side = ("right" if yolo_side == "left" else "left") if self.mirrored else yolo_side
        return self.LEFT_COLOR if real_side == "left" else self.RIGHT_COLOR

    def _draw_skeleton(self, frame, keypoints, feedback):
        if not keypoints:
            return

        _, state_color = self._get_feedback_state(feedback)

        # Torso lines
        for j1, j2 in self.TORSO_EDGES:
            p1 = keypoints.get(j1)
            p2 = keypoints.get(j2)
            if p1 is not None and p2 is not None:
                cv2.line(frame, p1, p2, self.BORDER_COLOR, 2, cv2.LINE_AA)

        # Arm lines (smart color based on form feedback)
        for yolo_side in ("left", "right"):
            arm_color = state_color if state_color is not None else self._side_color(yolo_side)
            arm_edges = (
                (f"{yolo_side}_shoulder", f"{yolo_side}_elbow"),
                (f"{yolo_side}_elbow", f"{yolo_side}_wrist"),
            )
            for j1, j2 in arm_edges:
                p1 = keypoints.get(j1)
                p2 = keypoints.get(j2)
                if p1 is not None and p2 is not None:
                    cv2.line(frame, p1, p2, arm_color, 3, cv2.LINE_AA)

        # Upper-body joints (nested circles, no face points)
        for joint in self.UPPER_BODY_JOINTS:
            pt = keypoints.get(joint)
            if pt is None:
                continue
            if joint.startswith("left_"):
                joint_color = state_color if state_color is not None else self._side_color("left")
            else:
                joint_color = state_color if state_color is not None else self._side_color("right")
            cv2.circle(frame, pt, 6, joint_color, -1, cv2.LINE_AA)
            cv2.circle(frame, pt, 3, self.TEXT_PRIMARY, -1, cv2.LINE_AA)

    def _draw_angle_arcs(self, frame, keypoints, angles):
        if not keypoints or not angles:
            return

        arcs = []
        for yolo_side in ("left", "right"):
            shoulder = keypoints.get(f"{yolo_side}_shoulder")
            elbow = keypoints.get(f"{yolo_side}_elbow")
            if shoulder is None or elbow is None:
                continue

            hip = keypoints.get(f"{yolo_side}_hip")
            if hip is None:
                hip = (shoulder[0], shoulder[1] + 100)

            real_side = ("right" if yolo_side == "left" else "left") if self.mirrored else yolo_side
            angle_val = angles.get(f"{real_side}_raise")
            color = self._side_color(yolo_side)

            hip_deg = np.degrees(np.arctan2(hip[1] - shoulder[1], hip[0] - shoulder[0])) % 360
            elbow_deg = np.degrees(np.arctan2(elbow[1] - shoulder[1], elbow[0] - shoulder[0])) % 360
            diff = (elbow_deg - hip_deg) % 360

            if diff <= 180:
                start_deg = hip_deg
                end_deg = hip_deg + diff
                mid_deg = (hip_deg + diff / 2.0) % 360
            else:
                start_deg = elbow_deg
                end_deg = elbow_deg + (360 - diff)
                mid_deg = (elbow_deg + (360 - diff) / 2.0) % 360

            arcs.append((shoulder, start_deg, end_deg, mid_deg, color, angle_val))

        if not arcs:
            return

        overlay = frame.copy()
        for shoulder, start_deg, end_deg, _, color, _ in arcs:
            cv2.ellipse(
                overlay, shoulder, (32, 32), 0, start_deg, end_deg, color, -1, cv2.LINE_AA
            )
        cv2.addWeighted(overlay, 0.22, frame, 0.78, 0, dst=frame)

        # Draw crisp arc outline and angle number with a hollow degree circle
        for shoulder, start_deg, end_deg, mid_deg, color, angle_val in arcs:
            cv2.ellipse(
                frame, shoulder, (32, 32), 0, start_deg, end_deg, color, 2, cv2.LINE_AA
            )

            if angle_val is not None:
                label = str(int(round(angle_val)))
                mid_rad = np.radians(mid_deg)
                text_x = int(shoulder[0] + 46 * np.cos(mid_rad)) - 10
                text_y = int(shoulder[1] + 46 * np.sin(mid_rad)) + 5

                cv2.putText(
                    frame,
                    label,
                    (text_x, text_y),
                    self.font,
                    0.48,
                    self.TEXT_PRIMARY,
                    1,
                    cv2.LINE_AA,
                )
                (tw, th), _ = cv2.getTextSize(label, self.font, 0.48, 1)
                cv2.circle(
                    frame,
                    (text_x + tw + 3, text_y - th + 1),
                    2,
                    self.TEXT_PRIMARY,
                    1,
                    cv2.LINE_AA,
                )

    def _draw_stats_panel(self, frame, status):
        self._draw_glass_panel(frame, 12, 12, 215, 138)

        rep_count = status.get("rep_count", 0)
        stage = status.get("stage", "DOWN")
        symmetry = status.get("symmetry")
        progress = float(np.clip(status.get("progress", 0.0), 0.0, 100.0))

        # REPS counter
        cv2.putText(
            frame, "REPS", (24, 34), self.font, 0.45, self.TEXT_SECONDARY, 1, cv2.LINE_AA
        )
        cv2.putText(
            frame,
            str(rep_count),
            (24, 72),
            self.font,
            1.25,
            self.TEXT_PRIMARY,
            2,
            cv2.LINE_AA,
        )

        # STAGE
        stage_color = self.GOOD_COLOR if stage == "UP" else self.TEXT_PRIMARY
        cv2.putText(
            frame, "STAGE", (118, 34), self.font, 0.45, self.TEXT_SECONDARY, 1, cv2.LINE_AA
        )
        cv2.putText(
            frame, stage, (118, 60), self.font, 0.65, stage_color, 2, cv2.LINE_AA
        )

        # SYMMETRY
        if symmetry is None:
            sym_text = "--"
            sym_color = self.TEXT_SECONDARY
        else:
            sym_text = f"{int(round(symmetry))}%"
            if symmetry >= 80:
                sym_color = self.GOOD_COLOR
            elif symmetry < 60:
                sym_color = self.ERROR_COLOR
            else:
                sym_color = self.RIGHT_COLOR

        cv2.putText(
            frame, "SYMMETRY", (24, 98), self.font, 0.45, self.TEXT_SECONDARY, 1, cv2.LINE_AA
        )
        cv2.putText(
            frame, sym_text, (118, 98), self.font, 0.52, sym_color, 1, cv2.LINE_AA
        )

        # Progress bar
        bar_x1, bar_y1, bar_x2, bar_y2 = 24, 114, 203, 126
        cv2.rectangle(frame, (bar_x1, bar_y1), (bar_x2, bar_y2), self.BORDER_COLOR, -1)
        fill_w = int((bar_x2 - bar_x1) * (progress / 100.0))
        if fill_w > 0:
            bar_color = self.GOOD_COLOR if progress >= 95 else self.LEFT_COLOR
            cv2.rectangle(
                frame, (bar_x1, bar_y1), (bar_x1 + fill_w, bar_y2), bar_color, -1
            )
        cv2.rectangle(
            frame, (bar_x1, bar_y1), (bar_x2, bar_y2), self.TEXT_SECONDARY, 1, cv2.LINE_AA
        )

    def _draw_feedback_panel(self, frame, feedback):
        _, w = frame.shape[:2]
        x1, y1, x2, y2 = w - 245, 12, w - 12, 92
        state, state_color = self._get_feedback_state(feedback)
        accent = state_color if state_color is not None else self.BORDER_COLOR

        self._draw_glass_panel(frame, x1, y1, x2, y2)
        cv2.rectangle(frame, (x1, y1), (x1 + 6, y2), accent, -1)

        cv2.putText(
            frame,
            "COACH",
            (x1 + 16, y1 + 22),
            self.font,
            0.45,
            self.TEXT_SECONDARY,
            1,
            cv2.LINE_AA,
        )

        if state == "idle":
            cv2.putText(
                frame,
                "Ready",
                (x1 + 16, y1 + 50),
                self.font,
                0.6,
                self.TEXT_PRIMARY,
                1,
                cv2.LINE_AA,
            )
        else:
            for i, msg in enumerate(feedback[:2]):
                msg_color = self.GOOD_COLOR if msg == "Good Form!" else self.ERROR_COLOR
                y_pos = y1 + 46 + i * 20
                cv2.putText(
                    frame,
                    msg,
                    (x1 + 16, y_pos),
                    self.font,
                    0.5,
                    msg_color,
                    1,
                    cv2.LINE_AA,
                )

    def _draw_live_chart(self, frame, history):
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = w - 230, h - 120, w - 12, h - 12
        self._draw_glass_panel(frame, x1, y1, x2, y2)

        # Header and legend
        cv2.putText(
            frame,
            "ANGLE WAVE",
            (x1 + 10, y1 + 18),
            self.font,
            0.4,
            self.TEXT_SECONDARY,
            1,
            cv2.LINE_AA,
        )
        cv2.circle(frame, (x2 - 58, y1 + 14), 3, self.LEFT_COLOR, -1, cv2.LINE_AA)
        cv2.putText(
            frame, "L", (x2 - 51, y1 + 18), self.font, 0.38, self.LEFT_COLOR, 1, cv2.LINE_AA
        )
        cv2.circle(frame, (x2 - 28, y1 + 14), 3, self.RIGHT_COLOR, -1, cv2.LINE_AA)
        cv2.putText(
            frame, "R", (x2 - 21, y1 + 18), self.font, 0.38, self.RIGHT_COLOR, 1, cv2.LINE_AA
        )

        inner_x1, inner_y1 = x1 + 10, y1 + 26
        inner_x2, inner_y2 = x2 - 10, y2 - 10

        # Threshold reference lines: 30 deg (start) and 75 deg (target)
        for threshold, color in ((30.0, self.BORDER_COLOR), (75.0, self.GOOD_COLOR)):
            ty = int(np.interp(threshold, [0.0, 120.0], [inner_y2, inner_y1]))
            cv2.line(frame, (inner_x1, ty), (inner_x2, ty), color, 1, cv2.LINE_AA)

        if not history:
            return

        for key, color in (("left", self.LEFT_COLOR), ("right", self.RIGHT_COLOR)):
            series = history.get(key)
            if not series or len(series) < 2:
                continue

            max_len = series.maxlen if getattr(series, "maxlen", None) else len(series)
            denom = max(1, max_len - 1)
            pts = []
            for i, val in enumerate(series):
                px = np.interp(i, [0, denom], [inner_x1, inner_x2])
                py = np.interp(np.clip(val, 0.0, 120.0), [0.0, 120.0], [inner_y2, inner_y1])
                pts.append((px, py))

            pts_array = np.array(pts, dtype=np.int32)
            cv2.polylines(
                frame, [pts_array], isClosed=False, color=color, thickness=2, lineType=cv2.LINE_AA
            )

    def _draw_footer(self, frame, fps=None):
        h = frame.shape[0]
        fps_text = f"FPS: {int(round(fps))}" if fps is not None else "FPS: --"
        hint = f"{fps_text}  |  [R] Reset  [D] Debug  [Q] Finish"
        (tw, th), baseline = cv2.getTextSize(hint, self.font, 0.42, 1)
        pad_x, pad_y = 8, 5
        x1, y2 = 12, h - 12
        y1 = y2 - th - baseline - pad_y * 2
        x2 = x1 + tw + pad_x * 2
        self._draw_glass_panel(frame, x1, y1, x2, y2, alpha=0.78)
        cv2.putText(
            frame,
            hint,
            (x1 + pad_x, y2 - pad_y - baseline),
            self.font,
            0.42,
            self.TEXT_PRIMARY,
            1,
            cv2.LINE_AA,
        )

    def render(self, frame, keypoints, status, fps=None):
        canvas = frame.copy()
        self._draw_skeleton(canvas, keypoints, status.get("feedback", []))
        self._draw_angle_arcs(canvas, keypoints, status.get("angles", {}))
        self._draw_stats_panel(canvas, status)
        self._draw_feedback_panel(canvas, status.get("feedback", []))
        self._draw_live_chart(canvas, status.get("history", {}))
        self._draw_footer(canvas, fps=fps)
        return canvas

    def render_summary_card(self, frame, summary):
        h, w = frame.shape[:2]
        darkened = cv2.addWeighted(frame, 0.35, np.zeros_like(frame), 0.65, 0)

        card_w = min(420, w - 24)
        card_h = min(370, h - 24)
        x1 = (w - card_w) // 2
        y1 = (h - card_h) // 2
        x2 = x1 + card_w
        y2 = y1 + card_h
        accuracy = float(summary.get("form_accuracy", 0.0))
        if accuracy >= 80.0:
            accent = self.GOOD_COLOR
        elif accuracy >= 50.0:
            accent = self.RIGHT_COLOR
        else:
            accent = self.ERROR_COLOR

        self._draw_glass_panel(darkened, x1, y1, x2, y2, alpha=0.88)
        cv2.rectangle(darkened, (x1, y1), (x2, y1 + 6), accent, -1)

        # Title
        cv2.putText(
            darkened,
            "WORKOUT SUMMARY",
            (x1 + 28, y1 + 42),
            self.font,
            0.78,
            self.TEXT_PRIMARY,
            2,
            cv2.LINE_AA,
        )

        # Highlighted Form Accuracy
        cv2.putText(
            darkened,
            "FORM ACCURACY",
            (x1 + 28, y1 + 78),
            self.font,
            0.46,
            self.TEXT_SECONDARY,
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            darkened,
            f"{accuracy:.1f}%",
            (x1 + 28, y1 + 124),
            self.font,
            1.45,
            accent,
            3,
            cv2.LINE_AA,
        )

        # Divider
        cv2.line(
            darkened, (x1 + 28, y1 + 144), (x2 - 28, y1 + 144), self.BORDER_COLOR, 1, cv2.LINE_AA
        )

        rows = (
            ("Total Reps", str(summary.get("total_reps", 0))),
            ("Good Reps", str(summary.get("good_reps", 0))),
            ("Avg Tempo", f"{summary.get('avg_tempo', 0.0):.2f}s / rep"),
            ("Avg Symmetry", f"{summary.get('avg_symmetry', 0.0):.1f}%"),
            ("Top Issue", summary.get("most_common_error") or "None"),
        )

        for idx, (label, value) in enumerate(rows):
            row_y = y1 + 182 + idx * 34
            cv2.putText(
                darkened,
                label,
                (x1 + 28, row_y),
                self.font,
                0.55,
                self.TEXT_SECONDARY,
                1,
                cv2.LINE_AA,
            )
            (vw, _), _ = cv2.getTextSize(value, self.font, 0.58, 1)
            cv2.putText(
                darkened,
                value,
                (x2 - 28 - vw, row_y),
                self.font,
                0.58,
                self.TEXT_PRIMARY,
                1,
                cv2.LINE_AA,
            )

        hint = "Press any key to exit"
        (hw, _), _ = cv2.getTextSize(hint, self.font, 0.46, 1)
        cv2.putText(
            darkened,
            hint,
            ((x1 + x2 - hw) // 2, y2 - 18),
            self.font,
            0.46,
            self.TEXT_SECONDARY,
            1,
            cv2.LINE_AA,
        )

        return darkened
