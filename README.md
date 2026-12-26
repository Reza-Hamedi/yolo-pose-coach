# YOLO Pose Coach

Real-time computer vision fitness coach that counts lateral raises (bodyweight or dumbbells) and gives live form feedback from your webcam using YOLO Pose and OpenCV.

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![YOLO](https://img.shields.io/badge/YOLO-Pose%2026n-111F68)
![OpenCV](https://img.shields.io/badge/OpenCV-HUD%20%26%20Video-5C3EE8?logo=opencv&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green.svg)

**English** | [فارسی](README.fa.md)

---

## Key Features

- **2D Upper-Body Pose Detection:** Tracks 17 COCO keypoints using `yolo26n-pose.pt` (`max_det=1`, `imgsz=320`) and focuses on upper-body joints (shoulders, elbows, wrists, hips).
- **Hysteresis Rep Counter:** Uses a dual-threshold state machine (`DOWN` → `UP` → `DOWN`) so jitter near the threshold never double-counts a repetition.
- **Real-Time Form Coaching:** Detects and flags **Over-raising**, **Bent Elbows**, **Left/Right Asymmetry**, and **Too Fast** repetitions as you lift.
- **Glassmorphism HUD:** Renders semi-transparent status panels, color-coded skeleton lines, shoulder angle arcs, a rep progress bar, a live left/right **ANGLE WAVE** chart, and FPS readout.
- **Workout Summary Card:** Displays total reps, good reps, form accuracy, average tempo, average symmetry, and most common error when you finish.

---

## Architecture & Engineering Highlights

- **4-Module Separation of Concerns:** Clean split between `pose_detector.py` (inference & keypoint extraction), `exercise_analyzer.py` (biomechanics, state machine & metrics), `hud_renderer.py` (OpenCV glass HUD & charts), and `main.py` (webcam loop & CLI controls).
- **Virtual Hip Fallback:** If the hips move out of frame, the analyzer synthesizes a virtual hip directly below the shoulder (`y + 100px`) so raise-angle computation stays uninterrupted.
- **EMA Smoothing & 5-Frame Debouncing:** Applies Exponential Moving Average smoothing (`alpha=0.4`) to raw joint angles and requires form errors to persist for **5 consecutive frames** before penalizing a rep, eliminating single-frame noise.
- **Mirrored Frame Handling (`mirrored=True`):** Flips the webcam feed horizontally for a natural mirror view and swaps YOLO's anatomical left/right channels so feedback like _"Raise LEFT arm higher"_ always matches the user's real arm.

### Project Structure

```text
lateral-raise-ai-coach/
├── main.py                # Webcam loop, FPS counter, CLI logs, keyboard controls
├── pose_detector.py       # YOLO Pose inference & 2D COCO keypoint extraction
├── exercise_analyzer.py   # Angles, EMA smoothing, hysteresis & form debouncing
├── hud_renderer.py        # Glassmorphism HUD, angle arcs, wave chart & summary card
└── requirements.txt       # Python dependencies
```

---

## Quick Start

```bash
git clone https://github.com/reza-hamedi/yolo-pose-coach.git
cd lateral-raise-ai-coach

python -m venv .venv

# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
python main.py
```

> **Note:** The pose model weights (`yolo26n-pose.pt`) are downloaded automatically by `ultralytics` on the first run if not already present in the project directory.

---

## Controls & Thresholds

### Keyboard Controls

| Key | Action |
| :---: | :--- |
| `R` | Reset rep counter, history, and live chart buffers |
| `D` | Print current arm keypoint coordinates and smoothed angles to the terminal |
| `Q` | Finish workout and display the summary card |

### Angle & Form Thresholds

| Parameter | Value | Description |
| :--- | :---: | :--- |
| `down_threshold` | `30°` | Lower hysteresis threshold to reset/complete a rep (`DOWN`) |
| `up_threshold` | `75°` | Upper hysteresis threshold required to count peak elevation (`UP`) |
| `over_raise_threshold` | `105°` | Maximum shoulder raise angle before flagging **Over-raising** |
| `min_elbow_angle` | `135°` | Minimum elbow angle before flagging **Bent Elbows** |
| `max_asymmetry` | `15°` | Maximum left/right raise-angle difference before flagging **Asymmetry** |
| Min Rep Duration | `1.0s` | Reps completed faster than 1.0s are flagged as **Too Fast** |

---

## Future Improvements

- **Multi-Exercise Support:** Extend the analyzer architecture to support bicep curls, overhead shoulder presses, and front raises.
- **CPU Optimization (ONNX / OpenVINO):** Export `yolo26n-pose.pt` to ONNX or OpenVINO format to boost FPS on laptops without dedicated GPUs.
- **Workout History Export:** Save per-rep telemetry and session summaries to CSV for long-term progress tracking.

---

## License

This project is licensed under the **MIT License**. See the [LICENSE](LICENSE) file for details.
