# Driver Watch — Phone Distraction Detection

Same architecture as the animal detection app, pointed at a different
problem: flagging when a driver appears to be holding/using a phone.

## How detection works right now (v1 — no training required)

This uses a stock **pretrained YOLOv8 model** (trained on COCO), which
already knows 80 everyday objects — including `person` and `cell phone`.
No custom training, no dataset download needed to get this running today.

**Logic:** detect all people and all phones in each frame → if a phone's
center falls inside (or just outside) a detected person's bounding box,
flag it as a likely phone-usage event → save a snapshot + log it.

**Be clear-eyed about what this is:** it's a *heuristic*, not a model that
was actually trained to recognize "driver texting" as a concept. It will:
- Sometimes flag a phone that's just sitting in a cupholder near the driver's hand
- Sometimes miss a phone that's mostly hidden below the dashboard/frame
- Not distinguish "briefly checking GPS" from "actively texting"

It's a genuinely useful first pass to validate the pipeline end-to-end,
not a production-accurate distraction detector.

## The accuracy upgrade path (v2 — needs training)

`backend/train_custom_model.py` walks through fine-tuning on the
**State Farm Distracted Driver Detection** dataset (free, on Kaggle) —
a purpose-built dataset of labeled driver photos, including
texting/talking-on-phone as explicit classes. This is what most published
research on this exact problem is built on. The script and comments
explain the steps and the classification-vs-detection tradeoff. This part
needs you to actually run a training job (GPU strongly recommended) — I
can't run that training for you in this environment, but the script is a
complete, working starting point.

## Setup — identical process to the animal detection app

```bash
cd backend
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

This one is actually a **lighter install** than the animal app — no
PytorchWildlife (and none of the bioacoustics dependency mess you hit
before), just `ultralytics` directly.

## Point it at a camera

Same pattern as before — drop a test video into `backend/sample_video.mp4`,
or set an environment variable once you have a real feed:

```bash
export CAMERA_SOURCE="rtsp://username:password@camera_ip:554/stream"
```

Good test footage for this: any dashcam / driver-facing video where a
person is visibly holding or reaching for a phone — search "distracted
driving dashcam footage" on Pexels/Pixabay/YouTube for free test clips.

## Run it

```bash
uvicorn main:app --host 127.0.0.1 --port 8000 --reload
```

Open **http://127.0.0.1:8000** — same dashboard layout as the animal app:
live feed on the left (orange boxes = detected people, yellow = phone
detected, red = phone flagged as "in use"), capture log on the right.

## Tuning

```bash
export PHONE_CONFIDENCE_THRESHOLD=0.4    # lower = more sensitive, more false positives
export PERSON_CONFIDENCE_THRESHOLD=0.5
```

Also worth tuning: `margin_ratio` inside `boxes_overlap_or_near()` in
`camera_worker.py` — controls how close a phone needs to be to a person's
bounding box to count as "in use." Increase it if real phones are being
missed because the driver's hand/arm extends outside the box; decrease it
if it's flagging phones that are just sitting nearby, not in use.
