"""
UPGRADE PATH — not required to run the app, only needed if the pretrained
heuristic (phone-near-person) isn't accurate enough once tested on real
footage, and you want a model actually trained to recognize "driver using
phone" as its own learned concept.

Steps to use this:

1. Download the State Farm Distracted Driver Detection dataset from Kaggle:
   https://www.kaggle.com/competitions/state-farm-distracted-driver-detection
   (needs a free Kaggle account; download via the Kaggle CLI or the website)

   It has 10 classes (c0-c9):
     c0 = safe driving        c5 = operating the radio
     c1 = texting - right     c6 = drinking
     c2 = talking on phone - right   c7 = reaching behind
     c3 = texting - left      c8 = hair and makeup
     c4 = talking on phone - left    c9 = talking to passenger

   For this use case we mainly care about c1-c4 (all phone-related) vs. c0
   (safe). You can either train on all 10 classes, or collapse them into a
   simpler "phone_use" vs "no_phone_use" binary problem - binary is easier
   to get working first.

2. The State Farm dataset is organized as whole-image classification
   (one label per image), not object-detection bounding boxes. So there
   are two possible approaches:

   a) CLASSIFICATION (simpler, matches the dataset format directly):
      fine-tune a YOLO *classification* model, or a plain CNN classifier
      (e.g. ResNet/MobileNetV2 via transfer learning) on the whole image -
      "what is the driver doing" rather than "where is the phone".
      This matches how most published research on this dataset works.

   b) DETECTION (matches your existing pipeline style):
      needs bounding-box labels, which the State Farm dataset does NOT
      include out of the box - you'd need to add your own boxes (e.g. with
      Roboflow) around the phone/hand region for a subset of images, or
      use a different bounding-box-labeled phone dataset instead.

   Recommendation: start with (a) - it directly matches the dataset you
   already have access to, and needs no manual labeling.

Below is a working starting point for approach (a): fine-tuning a YOLO
classification model. Run this after downloading and unzipping the
dataset.
"""

from ultralytics import YOLO

# Folder structure Ultralytics expects for classification fine-tuning:
#   dataset/
#     train/
#       c0/  (images)
#       c1/
#       ...
#     val/
#       c0/
#       c1/
#       ...
#
# The Kaggle download comes as one big "train" folder of subfolders c0-c9
# with no separate val split - you'll need to carve out ~15-20% of each
# class into a val/ folder yourself before running this (a simple script
# looping through each cX folder and moving a fraction of files works fine).

DATASET_DIR = "path/to/dataset"  # <- point this at your organized train/val folder

model = YOLO("yolov8n-cls.pt")  # small pretrained classification model, fine-tune from here

results = model.train(
    data=DATASET_DIR,
    epochs=25,
    imgsz=224,
    batch=32,
)

# After training, your fine-tuned weights land in runs/classify/train/weights/best.pt
# Swap that path into camera_worker.py's _load_model() to use it instead of
# the pretrained heuristic:
#
#   from ultralytics import YOLO
#   self.model = YOLO("path/to/best.pt")
#
# and adjust _process_frame() to read the classification result
# (model.predict(frame) -> top class + confidence) instead of the current
# phone/person bounding-box overlap logic.

print("Training complete. Evaluate on held-out images before replacing the live model.")
