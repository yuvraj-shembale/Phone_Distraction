"""
Run with:
    uvicorn main:app --host 127.0.0.1 --port 8000 --reload

Then open http://127.0.0.1:8000

Set CAMERA_SOURCE to your dashcam/driver-facing camera RTSP URL, or leave
unset to use backend/sample_video.mp4 for testing.
"""

import os
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import StreamingResponse, JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware

from database import init_db, get_all_events
from camera_worker import CameraWorker, SNAPSHOT_DIR

BASE_DIR = Path(__file__).parent
FRONTEND_DIR = BASE_DIR.parent / "frontend"

CAMERA_SOURCE = os.environ.get("CAMERA_SOURCE", r"C:\Users\vaibh\Downloads\20237398-hd_1920_1080_60fps.mp4")
PHONE_CONFIDENCE_THRESHOLD = float(os.environ.get("PHONE_CONFIDENCE_THRESHOLD", 0.4))
PERSON_CONFIDENCE_THRESHOLD = float(os.environ.get("PERSON_CONFIDENCE_THRESHOLD", 0.5))

app = FastAPI(title="Driver Phone-Distraction Detection")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

init_db()

worker = CameraWorker(
    source=CAMERA_SOURCE,
    camera_id="driver_cam",
    phone_confidence_threshold=PHONE_CONFIDENCE_THRESHOLD,
    person_confidence_threshold=PERSON_CONFIDENCE_THRESHOLD,
)


@app.on_event("startup")
def startup():
    worker.start()


def _mjpeg_generator():
    import time
    while True:
        jpeg = worker.get_latest_jpeg()
        if jpeg is not None:
            yield (b"--frame\r\n"
                   b"Content-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n")
        time.sleep(0.1)


@app.get("/video_feed")
def video_feed():
    return StreamingResponse(
        _mjpeg_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@app.get("/api/status")
def status():
    return {"status": worker.status, "camera_id": worker.camera_id, "source": worker.source}


@app.get("/api/snapshots")
def list_events(limit: int = 100):
    events = get_all_events(limit=limit)
    # reshape to match the frontend's expected field names
    return JSONResponse([
        {
            "timestamp": e["timestamp"],
            "filename": e["filename"],
            "num_detections": 1,
            "max_confidence": e["phone_confidence"],
        }
        for e in events
    ])


@app.get("/snapshots/{filename}")
def get_snapshot(filename: str):
    filepath = SNAPSHOT_DIR / filename
    if not filepath.exists():
        return JSONResponse({"error": "not found"}, status_code=404)
    return FileResponse(filepath)


app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
