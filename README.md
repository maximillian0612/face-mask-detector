# 😷 Real-Time Face Mask Detector

Detects faces in a live webcam feed or an uploaded photo and classifies
each one as wearing a mask or not — a two-stage pipeline (detect, then
classify) built around a real, evidence-based decision about which face
detector to use, since the obvious fast choice turns out to fail on the
exact thing this project needs to detect.

## Overview

| | |
|---|---|
| **Task** | Face detection + binary classification, in real time |
| **Pipeline** | DNN face detector (Caffe SSD) → MobileNetV2 mask classifier |
| **Dataset** | 2,400 cropped face images (1,200 with mask / 1,200 without) |
| **Classifier accuracy** | 98.3% (ROC-AUC 0.999) |
| **Detector choice** | DNN over Haar Cascade — see below for why |

## The detector decision (the actual engineering content here)

Every face-mask-detection tutorial defaults to OpenCV's Haar Cascade for
speed. Before building anything else, this project tested that
assumption directly on the thing that actually matters: **can it detect
faces that are wearing masks** — not faces in general.

![Detector comparison](screenshots/detector_comparison.png)

| | Haar Cascade | DNN (SSD) |
|---|---|---|
| Detects masked faces | **15%** (6/40) | **95%** (38/40) |
| Speed (single CPU core) | 39.6ms/frame | 50.0ms/frame |

Haar Cascade was trained on unoccluded frontal faces and leans heavily on
features around the nose and mouth — exactly what a mask covers. It's
faster, but a face-*mask* detector that misses masked faces 85% of the
time has failed at its one job, regardless of speed. The DNN detector's
real cost turned out to be modest (50ms vs. 39.6ms — still ~20 FPS,
comfortably real-time) once measured properly, which made this an easy
decision once tested, not a hard trade-off.

## Real Bugs Found and Fixed While Building This

1. **A segfault, not a Python error.** Testing `annotate_frame()` by
   `import`-ing `app.py` directly crashed the interpreter with no
   traceback. Cause: `app.py` runs Streamlit UI calls
   (`st.set_page_config()`, etc.) at module level, which is invalid
   outside Streamlit's own runtime. Fix: never import a Streamlit app
   file as a module for testing — test the underlying logic directly
   instead. (This is also why the live webcam mode can't be
   programmatically tested the way everything else in this portfolio
   has been — see Testing Notes below.)
2. **Duplicate, overlapping detection boxes on a single face.** The SSD
   detector often proposes two candidate boxes for the same face at
   different scales — confirmed on a real test image where the two boxes
   had only ~12% IoU overlap, too little for a "standard" NMS threshold
   like 0.3 to merge. Fixed by tuning `nms_threshold` empirically against
   two known cases side by side: a genuine single face (must collapse to
   1 box) and a constructed two-person image (must stay at 2 boxes, not
   incorrectly merge into 1). `0.1` was the value that got both right —
   `0.3` and `0.15` both left the single face split into two.

## Testing Notes — read this before trusting the live mode blindly

This project has two modes, and they are **not equally verified**:

- **📷 Upload a photo** — fully tested. The exact same `annotate_frame()`
  function is exercised against real dataset images throughout
  development (60-image batch check: face detected in 57/60 mixed
  masked/unmasked photos).
- **🎥 Live webcam** — built against the verified, correct
  `streamlit-webrtc` 0.77.0 API (checked directly via
  `inspect.signature`/`inspect.getsource` against the installed package
  before writing any code, not assumed from memory or an older version's
  docs) — but **not personally tested end-to-end**, since that requires
  physical camera hardware this environment doesn't have. Both modes call
  the identical detection + classification pipeline, so if live video
  has problems, the likely cause is WebRTC/browser/network-specific
  (camera permissions, NAT traversal, browser compatibility), not the
  underlying model or detector logic — that part is the tested part.

If the live mode doesn't work for you, please treat that as genuinely
useful information, not a formality — and the Upload mode remains a
completely real way to verify the core pipeline while debugging it.

## Architecture

```
Video frame / uploaded photo
        ↓
DNN face detector (Caffe SSD, 300x300 input)
        ↓
Non-max suppression (nms_threshold=0.1, tuned empirically)
        ↓
For each detected face:
    Crop → resize to 128x128 → MobileNetV2 classifier
        ↓
    "Mask" (green box) or "No Mask" (red box), with confidence
```

The classifier itself reuses Project 5's proven transfer-learning
approach (frozen MobileNetV2 base + small trainable head) — that project
already did the thorough "custom CNN vs. transfer learning" comparison,
so repeating it here would be redundant rather than additive. This
project's new content is the detection stage and the real-time pipeline
around it.

## Results

**Classifier training curves:**

![Training history](screenshots/training_history.png)

**ROC curve and confusion matrix** (165/168 with_mask correct, 181/184
without_mask correct — symmetric, no class bias):

![ROC and confusion matrix](screenshots/roc_and_confusion.png)

**Sample training data:**

![Sample images](screenshots/sample_images.png)

## Known Limitations

- **The live webcam mode is unverified by me directly** — see Testing
  Notes above. This is stated plainly rather than implied to work.
- **Confidence threshold (0.6) and NMS threshold (0.1) were tuned on this
  specific dataset and two specific test cases** — a different camera,
  lighting setup, or crowd density might need retuning.
- **Trained on mostly-frontal, mostly-well-lit faces.** Extreme angles,
  poor lighting, or partial occlusion beyond a standard mask (sunglasses,
  hands, other face coverings) weren't specifically evaluated.
- **Not a safety-critical or compliance tool.** This is a portfolio
  project demonstrating a real-time CV pipeline, not a validated system
  for enforcing mask policies.

## Project Structure

```
mask-detector/
├── detector_utils.py            # Shared: face detector loading, detection, preprocessing
├── train.py                     # Trains the classifier, runs the detector comparison
├── app.py                       # Streamlit app: upload mode (tested) + live webcam mode (untested by me)
├── mask-dataset.zip             # Curated 2,400-image dataset (extract into data/ before training)
├── data/                        # Created by extracting the zip above
│   ├── with_mask/
│   └── without_mask/
├── models/
│   ├── mask_classifier.keras
│   ├── deploy.prototxt            # Face detector config, auto-downloaded + cached
│   └── res10_300x300_ssd_iter_140000.caffemodel  # Face detector weights, auto-downloaded + cached
├── metrics.json
├── requirements.txt
├── README.md
├── notebooks/
│   └── exploration.ipynb        # Not built yet
└── screenshots/
```

## How to Run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Extract the dataset (one-time setup, same reasoning as Project 5)
unzip mask-dataset.zip -d data

# 3. Train the classifier (downloads + caches the face detector and
#    MobileNetV2 weights on first run; full run takes roughly 5 minutes on CPU)
python train.py

# 4. Launch the app
streamlit run app.py
```

Optional flags for `train.py`: `--epochs`, `--batch-size`,
`--random-state`, `--skip-detector-comparison` (skips the slower
Haar-vs-DNN benchmark if you just want to retrain the classifier).

**Common issues:**
- `FileNotFoundError` mentioning `data/with_mask` → extract
  `mask-dataset.zip` into `data/` first (step 2 above).
- `models/mask_classifier.keras not found` when launching the app → run
  `python train.py` first.
- Live webcam mode doesn't start → check your browser's camera
  permissions for the site first. If that's not it, see Testing Notes
  above — this is the one part of the pipeline not independently
  verified end-to-end.

## Tech Stack

Python · TensorFlow/Keras · OpenCV (DNN module) · scikit-learn ·
streamlit-webrtc · Streamlit · Matplotlib

## Key Engineering Decisions

- **Face detector chosen by testing, not by default** — see "The detector
  decision" above. The obvious fast choice (Haar Cascade) was tested
  specifically against this project's actual use case and rejected with
  real numbers, not assumed adequate.
- **Non-max suppression threshold tuned against two contrasting test
  cases**, not left at a library default — a single face and a genuine
  two-face image, checked side by side, so the fix didn't just move the
  bug (over-merging real distinct faces) instead of removing it.
- **Explicit, honest testing boundaries.** The live webcam mode is
  clearly marked as unverified by direct testing rather than silently
  presented with the same confidence as everything else in this
  portfolio — the Upload mode exists partly so the shared pipeline logic
  has a fully-tested path regardless.
- **`opencv-python-headless` in requirements.txt**, not the sandbox's
  `opencv-python` — the identical API, but the version that actually
  installs cleanly on a headless deployment target like Streamlit Cloud.
- **Reused Project 5's transfer-learning approach** for the classifier
  rather than re-running that comparison — this project's genuinely new
  content is detection and real-time integration, not re-litigating a
  question already answered.

---

*Part of a 7-project AI/ML portfolio building toward AI/ML Engineer
internship readiness — and the final one. Project 1: MNIST (dense neural
network). Project 2: Iris (multiclass logistic regression). Project 3:
House Price Prediction (regression, Ridge/Lasso). Project 4: IMDb
Sentiment Analysis (TF-IDF vs. neural embeddings). Project 5: Dog vs Cat
CNN (custom CNN vs. transfer learning, Grad-CAM). Project 6: Stock Price
LSTM (naive vs. linear vs. LSTM, chronological splitting).*
