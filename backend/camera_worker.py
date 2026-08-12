uvicorn main:app --host 127.0.0.1 --port 8000 --reload"""
Uses a stock, pretrained YOLOv8 model (trained on COCO, no custom training
needed) which already knows 80 everyday object classes - including
"cell phone" (class 67) and "person" (class 0).

Detection logic (a heuristic, not a learned "is distracted" classifier):
  1. Detect all people and all phones in the frame
  2. For each phone, check whether its center falls inside (or very near)
     a detected person's bounding box
  3. If so, flag it as a likely phone-usage event

This is a reasonable first pass and needs zero training data or GPU time
to get running today. It will have false positives/negatives a properly
fine-tuned model (trained on the State Farm distracted-driver dataset)
would avoid - see train_custom_model.py for that upgrade path.
"""

import cv2
import time
import threading
from pathlib import Path
from datetime import datetime

from database import insert_event

SNAPSHOT_DIR = Path(__file__).parent.parent / "snapshots"
SNAPSHOT_DIR.mkdir(exist_ok=True)

COCO_PERSON_CLASS = 0
COCO_PHONE_CLASS = 67


def boxes_overlap_or_near(phone_box, person_box, margin_ratio=0.15):
    """
    Returns True if the phone box's center lies within the person box,
    expanded by a small margin (so a phone held slightly outside the
    strict person box - e.g. an outstretched hand - still counts).
    """
    px1, py1, px2, py2 = person_box
    pw, ph = px2 - px1, py2 - py1
    mx, my = pw * margin_ratio, ph * margin_ratio
    ex1, ey1, ex2, ey2 = px1 - mx, py1 - my, px2 + mx, py2 + my

    phx = (phone_box[0] + phone_box[2]) / 2
    phy = (phone_box[1] + phone_box[3]) / 2

    return ex1 <= phx <= ex2 and ey1 <= phy <= ey2


class CameraWorker:
    def __init__(self, source, camera_id="driver_cam",
                 phone_confidence_threshold=0.4, person_confidence_threshold=0.5,
                 min_seconds_between_saves=5):
        self.source = source
        self.camera_id = camera_id
        self.phone_confidence_threshold = phone_confidence_threshold
        self.person_confidence_threshold = person_confidence_threshold
        self.min_seconds_between_saves = min_seconds_between_saves

        self.model = None
        self.cap = None

        self.latest_frame = None
        self.latest_annotated_frame = None
        self._frame_lock = threading.Lock()

        self.last_save_time = 0
        self.running = False
        self.status = "starting"

    def get_latest_jpeg(self):
        with self._frame_lock:
            frame = self.latest_annotated_frame if self.latest_annotated_frame is not None else self.latest_frame
            if frame is None:
                return None
            ok, buf = cv2.imencode(".jpg", frame)
            return buf.tobytes() if ok else None

    def start(self):
        thread = threading.Thread(target=self._run, daemon=True)
        thread.start()

    def _connect(self):
        self.cap = cv2.VideoCapture(self.source)
        if not self.cap.isOpened():
            self.status = "failed_to_connect"
            return False
        self.status = "connected"
        return True

    def _load_model(self):
        from ultralytics import YOLO
        self.status = "loading_model"
        # "yolov8n.pt" auto-downloads on first run, same as MegaDetector's weights did.
        # Swap this path for your fine-tuned weights once you've trained on
        # the State Farm dataset (see train_custom_model.py).
        self.model = YOLO("yolov8n.pt")
        self.status = "model_ready"

    def _run(self):
        self.running = True
        self._load_model()

        if not self._connect():
            return

        while self.running:
            ret, frame = self.cap.read()

            if not ret:
                self.status = "reconnecting"
                self.cap.release()
                time.sleep(2)
                self._connect()
                continue

            with self._frame_lock:
                self.latest_frame = frame
                self.latest_annotated_frame = None

            self._process_frame(frame)

        self.cap.release()

    def _process_frame(self, frame):
        results = self.model(frame, verbose=False)[0]

        people, phones = [], []
        for box in results.boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            xyxy = box.xyxy[0].tolist()

            if cls_id == COCO_PERSON_CLASS and conf > self.person_confidence_threshold:
                people.append((xyxy, conf))
            elif cls_id == COCO_PHONE_CLASS and conf > self.phone_confidence_threshold:
                phones.append((xyxy, conf))

        flagged_events = []
        for phone_box, phone_conf in phones:
            for person_box, person_conf in people:
                if boxes_overlap_or_near(phone_box, person_box):
                    flagged_events.append((phone_box, phone_conf, person_box, person_conf))
                    break  # one match is enough to flag this phone

        annotated = frame.copy()
        for person_box, conf in people:
            x1, y1, x2, y2 = [int(v) for v in person_box]
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (255, 180, 60), 1)

        for phone_box, phone_conf in phones:
            x1, y1, x2, y2 = [int(v) for v in phone_box]
            is_flagged = any(phone_box == f[0] for f in flagged_events)
            color = (0, 0, 255) if is_flagged else (0, 200, 255)
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            label = f"PHONE (in use) {phone_conf:.2f}" if is_flagged else f"phone {phone_conf:.2f}"
            cv2.putText(annotated, label, (x1, max(y1 - 8, 0)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

        with self._frame_lock:
            self.latest_annotated_frame = annotated

        if not flagged_events:
            return

        now = time.time()
        if now - self.last_save_time < self.min_seconds_between_saves:
            return
        self.last_save_time = now

        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        filename = f"{self.camera_id}_{timestamp}.jpg"
        filepath = SNAPSHOT_DIR / filename
        cv2.imwrite(str(filepath), annotated)

        best_phone_conf = max(f[1] for f in flagged_events)
        best_person_conf = max(f[3] for f in flagged_events)

        insert_event(
            timestamp=timestamp,
            camera_id=self.camera_id,
            filename=filename,
            phone_confidence=best_phone_conf,
            person_confidence=best_person_conf,
        )
