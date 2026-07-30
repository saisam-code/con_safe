"""
detector.py
Core detection engine for AI Construction Site Safety Monitor.

Responsibilities:
  1. Run YOLOv8 on each video frame to detect people + PPE (helmet/vest).
  2. Draw color-coded boxes (green = compliant, red = violation).
  3. Check if a person's centroid enters a restricted zone (polygon).
  4. Log every violation (type, timestamp) to a pandas DataFrame / CSV.

This module is imported by app.py (Streamlit dashboard) but can also be
run standalone for quick testing:
    python detector.py --source sample_videos/site1.mp4
"""

import cv2
import numpy as np
import pandas as pd
from datetime import datetime
from pathlib import Path
from ultralytics import YOLO

# ---------------------------------------------------------------------------
# CONFIG — tweak these for your dataset / demo video
# ---------------------------------------------------------------------------

# Path to your trained/pretrained model weights.
# Start with a general PPE model downloaded from Roboflow Universe
# (search "hardhat detection" or "PPE detection", export as YOLOv8 .pt),
# or fine-tune yolov8n.pt yourself on such a dataset (see README).
MODEL_PATH = "models/best.pt"          # <-- replace with your model file

# Class names as trained by your model. EDIT THIS to match your model's
# data.yaml class list exactly (order matters!). This is a common layout
# for public PPE datasets on Roboflow:
CLASS_NAMES = {
    0: "helmet",
    1: "no-helmet",
    2: "vest",
    3: "no-vest",
    4: "person",
}

# Classes that count as a VIOLATION
VIOLATION_CLASSES = {"no-helmet", "no-vest"}

# Restricted zone polygon, in pixel coordinates (x, y).
# Draw this over your demo video's resolution — edit points to match
# whichever area you want to mark "unauthorized" (e.g. crane zone).
RESTRICTED_ZONE = np.array([
    [400, 50],
    [640, 50],
    [640, 480],
    [400, 480],
], dtype=np.int32)

CONFIDENCE_THRESHOLD = 0.4

# ---------------------------------------------------------------------------


class SafetyMonitor:
    def __init__(self, model_path: str = MODEL_PATH):
        self.model = YOLO(model_path)
        self.violations = []  # list of dicts -> becomes DataFrame

    def _in_restricted_zone(self, cx: int, cy: int) -> bool:
        return cv2.pointPolygonTest(RESTRICTED_ZONE, (cx, cy), False) >= 0

    def _log_violation(self, v_type: str, frame_no: int):
        self.violations.append({
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "frame": frame_no,
            "violation_type": v_type,
        })

    def process_frame(self, frame: np.ndarray, frame_no: int = 0) -> np.ndarray:
        """Run detection on a single frame, draw overlays, return annotated frame."""
        results = self.model(frame, conf=CONFIDENCE_THRESHOLD, verbose=False)[0]

        # Draw restricted zone
        overlay = frame.copy()
        cv2.fillPoly(overlay, [RESTRICTED_ZONE], (0, 0, 255))
        frame = cv2.addWeighted(overlay, 0.15, frame, 0.85, 0)
        cv2.polylines(frame, [RESTRICTED_ZONE], True, (0, 0, 255), 2)
        cv2.putText(frame, "RESTRICTED ZONE", tuple(RESTRICTED_ZONE[0]),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

        for box in results.boxes:
            cls_id = int(box.cls[0])
            label = CLASS_NAMES.get(cls_id, str(cls_id))
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

            is_violation = label in VIOLATION_CLASSES
            color = (0, 0, 255) if is_violation else (0, 200, 0)

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, label, (x1, max(y1 - 8, 0)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

            if is_violation:
                self._log_violation(label, frame_no)

            # Zone check only makes sense for "person" boxes
            if label == "person" and self._in_restricted_zone(cx, cy):
                cv2.circle(frame, (cx, cy), 5, (0, 0, 255), -1)
                cv2.putText(frame, "UNAUTHORIZED ACCESS", (x1, y2 + 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                self._log_violation("unauthorized-zone-entry", frame_no)

        return frame

    def get_log(self) -> pd.DataFrame:
        return pd.DataFrame(self.violations)

    def export_report(self, path: str = "violation_report.csv"):
        df = self.get_log()
        df.to_csv(path, index=False)
        return path


def run_on_video(source: str, model_path: str = MODEL_PATH, display: bool = True):
    """Standalone CLI runner: process a video file frame-by-frame."""
    monitor = SafetyMonitor(model_path)
    cap = cv2.VideoCapture(source)
    frame_no = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        frame_no += 1
        annotated = monitor.process_frame(frame, frame_no)

        if display:
            cv2.imshow("Construction Safety Monitor", annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()

    report_path = monitor.export_report()
    print(f"Done. {len(monitor.violations)} violations logged -> {report_path}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, help="Path to video file or 0 for webcam")
    parser.add_argument("--model", default=MODEL_PATH, help="Path to YOLO .pt weights")
    args = parser.parse_args()

    src = int(args.source) if args.source == "0" else args.source
    run_on_video(src, args.model)
