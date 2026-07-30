"""
detector.py
Core detection engine for AI Construction Site Safety Monitor.
FULLY OFFLINE — single local model (Person class included), no API key.

Refactored so confidence threshold and restricted zone can be changed
live from the UI instead of being hardcoded constants.

Model: Hansung-Cho/yolov8-ppe-detection (Hugging Face)
Default classes (VERIFY with print(model.names) — see README):
    0: Hardhat
    1: Mask
    2: NO-Hardhat
    3: NO-Mask
    4: NO-Safety Vest
    5: Person
    6: Safety Vest
"""

import cv2
import numpy as np
import pandas as pd
from datetime import datetime
from ultralytics import YOLO

MODEL_PATH = "models/best.pt"

CLASS_NAMES = {
    0: "Hardhat",
    1: "Mask",
    2: "NO-Hardhat",
    3: "NO-Mask",
    4: "NO-Safety Vest",
    5: "Person",
    6: "Safety Vest",
}

VIOLATION_CLASSES = {"NO-Hardhat", "NO-Safety Vest"}
PERSON_CLASS = "Person"

DEFAULT_CONFIDENCE = 0.4


class SafetyMonitor:
    def __init__(self, model_path: str = MODEL_PATH,
                 confidence: float = DEFAULT_CONFIDENCE,
                 restricted_zone: np.ndarray | None = None,
                 imgsz: int = 384):
        """
        restricted_zone: Nx2 array of (x, y) pixel points defining a polygon,
                          or None to disable the zone check entirely.
        imgsz: inference resolution. Lower = faster but less accurate.
               320-384 is a good CPU speed/accuracy tradeoff for a demo.
        """
        self.model = YOLO(model_path)
        self.confidence = confidence
        self.restricted_zone = restricted_zone
        self.imgsz = imgsz
        self.violations = []

    def _in_restricted_zone(self, cx: int, cy: int) -> bool:
        if self.restricted_zone is None:
            return False
        return cv2.pointPolygonTest(self.restricted_zone, (cx, cy), False) >= 0

    def _log_violation(self, v_type: str, frame_no: int):
        self.violations.append({
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "frame": frame_no,
            "violation_type": v_type,
        })

    def process_frame(self, frame: np.ndarray, frame_no: int = 0) -> np.ndarray:
        results = self.model(frame, conf=self.confidence, imgsz=self.imgsz, verbose=False)[0]

        if self.restricted_zone is not None:
            overlay = frame.copy()
            cv2.fillPoly(overlay, [self.restricted_zone], (0, 0, 255))
            frame = cv2.addWeighted(overlay, 0.15, frame, 0.85, 0)
            cv2.polylines(frame, [self.restricted_zone], True, (0, 0, 255), 2)
            cv2.putText(frame, "RESTRICTED ZONE", tuple(self.restricted_zone[0]),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

        for box in results.boxes:
            cls_id = int(box.cls[0])
            label = CLASS_NAMES.get(cls_id, str(cls_id))
            conf = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

            is_violation = label in VIOLATION_CLASSES
            color = (0, 0, 255) if is_violation else (0, 200, 0)

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, f"{label} {conf:.2f}", (x1, max(y1 - 8, 0)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

            if is_violation:
                self._log_violation(label, frame_no)

            if label == PERSON_CLASS and self._in_restricted_zone(cx, cy):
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