from ultralytics import YOLO


class PoseDetector:
    COCO_KEYPOINTS = {
        0: "nose",
        1: "left_eye",
        2: "right_eye",
        3: "left_ear",
        4: "right_ear",
        5: "left_shoulder",
        6: "right_shoulder",
        7: "left_elbow",
        8: "right_elbow",
        9: "left_wrist",
        10: "right_wrist",
        11: "left_hip",
        12: "right_hip",
        13: "left_knee",
        14: "right_knee",
        15: "left_ankle",
        16: "right_ankle",
    }

    def __init__(self, model_path="yolo26n-pose.pt", conf=0.5, imgsz=320):
        self.model_path = model_path
        self.conf = conf
        self.imgsz = imgsz
        self.model = YOLO(model_path)

    def detect(self, frame):
        results = self.model(frame, verbose=False, conf=self.conf, imgsz=self.imgsz, max_det=1)
        return results[0]

    def extract_keypoints(self, result, kp_conf=0.5):
        if result.keypoints is None or result.keypoints.data.shape[0] == 0:
            return {}

        kp_data = result.keypoints.data[0].cpu().numpy()
        keypoints = {}

        for idx, (x, y, conf) in enumerate(kp_data):
            if conf >= kp_conf and not (x == 0 and y == 0):
                name = self.COCO_KEYPOINTS[idx]
                keypoints[name] = (int(x), int(y))

        return keypoints
