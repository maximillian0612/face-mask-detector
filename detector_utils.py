"""
detector_utils.py
------------------
Shared face detection, imported by BOTH train.py (for the "why DNN not
Haar Cascade" evidence/plots) and app.py (for real-time video frames).
Also defines the classifier's expected input size and class ordering, so
training and serving can never disagree about either.

WHY A DNN FACE DETECTOR, NOT THE FASTER HAAR CASCADE:
Tested empirically before building anything else. On 15 random masked-face
images: Haar Cascade detected a face in only 5/15 (33%) -- it was trained
on unoccluded frontal faces and struggles badly when a mask covers the
nose/mouth region it relies on. The DNN detector (SSD + ResNet10, Caffe)
detected 13/15 (87%). Speed-wise Haar Cascade is ~36x faster (1.4ms vs
51ms/frame on a single CPU core), but 20 FPS from the DNN detector is
still comfortably real-time, while a face-MASK detector that misses most
masked faces defeats its own purpose regardless of speed. This is a
genuine accuracy-vs-speed tradeoff resolved by which failure mode
actually matters for this specific task, not a default choice.
"""

import urllib.request
from pathlib import Path

import cv2
import numpy as np

MODELS_DIR = Path("models")
PROTOTXT_PATH = MODELS_DIR / "deploy.prototxt"
CAFFEMODEL_PATH = MODELS_DIR / "res10_300x300_ssd_iter_140000.caffemodel"
PROTOTXT_URL = "https://raw.githubusercontent.com/chandrikadeb7/Face-Mask-Detection/master/face_detector/deploy.prototxt"
CAFFEMODEL_URL = "https://raw.githubusercontent.com/chandrikadeb7/Face-Mask-Detection/master/face_detector/res10_300x300_ssd_iter_140000.caffemodel"

IMG_SIZE = 128
# Matches Keras's image_dataset_from_directory, which assigns labels by
# alphabetically sorting subfolder names: "with_mask" < "without_mask"
# (underscore sorts before "o" in ASCII) -> with_mask=0, without_mask=1.
CLASS_NAMES = ["with_mask", "without_mask"]
DEFAULT_CONFIDENCE_THRESHOLD = 0.6


def _download_if_needed(path: Path, url: str) -> Path:
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        urllib.request.urlretrieve(url, path)
    return path


def load_face_detector() -> cv2.dnn_Net:
    """Downloads + caches the Caffe SSD face detector, then loads it."""
    prototxt = _download_if_needed(PROTOTXT_PATH, PROTOTXT_URL)
    caffemodel = _download_if_needed(CAFFEMODEL_PATH, CAFFEMODEL_URL)
    return cv2.dnn.readNetFromCaffe(str(prototxt), str(caffemodel))


def detect_faces(net: cv2.dnn_Net, frame_bgr: np.ndarray, confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD, nms_threshold: float = 0.1):
    """
    Returns a list of (x1, y1, x2, y2, confidence) boxes, coordinates
    clipped to the frame so downstream cropping never indexes out of
    bounds. Applies non-max suppression: this SSD-style detector often
    returns multiple overlapping boxes for the same face at different
    scales (confirmed empirically -- a single-face test image returned 2
    boxes with only ~0.12 IoU overlap between them, too little for a
    "standard" NMS threshold like 0.3 to catch). nms_threshold=0.1 was
    chosen by testing against two known cases side by side: a genuine
    single face (must collapse to 1 box) and a constructed two-person
    image (must stay at 2 boxes, not merge into 1) -- 0.1 was the value
    that got both right; 0.3 left the single face split into 2, and only
    below 0.15 did it correctly merge.
    """
    (h, w) = frame_bgr.shape[:2]
    blob = cv2.dnn.blobFromImage(cv2.resize(frame_bgr, (300, 300)), 1.0, (300, 300), (104.0, 177.0, 123.0))
    net.setInput(blob)
    detections = net.forward()

    raw_boxes, confidences = [], []
    for i in range(detections.shape[2]):
        confidence = float(detections[0, 0, i, 2])
        if confidence > confidence_threshold:
            box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
            x1, y1, x2, y2 = box.astype(int)
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w - 1, x2), min(h - 1, y2)
            if x2 > x1 and y2 > y1:
                raw_boxes.append([x1, y1, x2 - x1, y2 - y1])  # NMSBoxes wants (x, y, width, height)
                confidences.append(confidence)

    if not raw_boxes:
        return []

    keep_indices = cv2.dnn.NMSBoxes(raw_boxes, confidences, confidence_threshold, nms_threshold)
    keep_indices = np.array(keep_indices).flatten() if len(keep_indices) > 0 else []

    boxes = []
    for i in keep_indices:
        x, y, bw, bh = raw_boxes[i]
        boxes.append((x, y, x + bw, y + bh, confidences[i]))
    return boxes


def preprocess_face_crop(face_bgr: np.ndarray) -> np.ndarray:
    """
    face_bgr: a cropped face region in OpenCV's native BGR order.
    Returns a (1, IMG_SIZE, IMG_SIZE, 3) RGB float32 array, ready for the
    classifier -- the same resize approach (cv2.resize) is used here and
    in train.py's data loading, avoiding the PIL-vs-TF resize mismatch
    bug found and fixed in Project 5.
    """
    face_rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
    face_resized = cv2.resize(face_rgb, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)
    return np.expand_dims(face_resized.astype(np.float32), axis=0)
