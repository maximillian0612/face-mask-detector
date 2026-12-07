"""
app.py
------
PROJECT 7: Real-time Face Mask Detector

STREAMLIT APPLICATION ONLY. Loads the already-trained classifier + face
detector from disk.

TESTING NOTE, stated plainly: the live webcam mode (streamlit-webrtc)
cannot be exercised by an AI assistant without physical camera hardware.
Its API was verified directly against the installed streamlit-webrtc
0.77.0 package (inspected via `inspect.signature`/`inspect.getsource`
before writing this, not assumed from memory). Both modes below call the
exact same `annotate_frame()` function -- the "Upload a photo" mode IS
fully tested against real images, so if the live mode has trouble, the
detection/classification logic itself is already verified correct; the
issue would be specific to WebRTC/browser/network configuration, which is
what to debug first.

Run:
    streamlit run app.py
"""

import json
import os

import av
import cv2
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image
from streamlit_webrtc import RTCConfiguration, VideoProcessorBase, webrtc_streamer

from detector_utils import CLASS_NAMES, DEFAULT_CONFIDENCE_THRESHOLD, detect_faces, load_face_detector, preprocess_face_crop

st.set_page_config(page_title="Real-Time Face Mask Detector", page_icon="😷", layout="centered")

CLASSIFIER_PATH = "models/mask_classifier.keras"
METRICS_PATH = "metrics.json"
# Public STUN server, standard for streamlit-webrtc -- helps the browser
# and server negotiate a connection through NAT/firewalls, which matters
# once this is deployed (not just running locally).
RTC_CONFIGURATION = RTCConfiguration({"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]})

DISPLAY_NAMES = {"with_mask": "Mask", "without_mask": "No Mask"}
BOX_COLORS_BGR = {"with_mask": (0, 200, 0), "without_mask": (0, 0, 220)}


@st.cache_resource
def load_models():
    if not os.path.exists(CLASSIFIER_PATH):
        st.error(f"{CLASSIFIER_PATH} not found. Run `python train.py` first.")
        st.stop()
    face_net = load_face_detector()
    classifier = tf.keras.models.load_model(CLASSIFIER_PATH)
    return face_net, classifier


@st.cache_resource
def load_metrics():
    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH) as f:
            return json.load(f)
    return None


def annotate_frame(frame_bgr: np.ndarray, face_net, classifier, confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD) -> np.ndarray:
    """
    Detects faces, classifies each as mask / no-mask, draws boxes + labels
    directly on frame_bgr. Used by BOTH app modes -- one code path, and
    the one actually exercised in automated testing is the upload mode.
    """
    boxes = detect_faces(face_net, frame_bgr, confidence_threshold=confidence_threshold)
    for (x1, y1, x2, y2, det_conf) in boxes:
        face_crop = frame_bgr[y1:y2, x1:x2]
        if face_crop.size == 0:
            continue
        face_input = preprocess_face_crop(face_crop)
        pred = float(classifier.predict(face_input, verbose=0)[0][0])
        label = CLASS_NAMES[1] if pred >= 0.5 else CLASS_NAMES[0]
        confidence = pred if pred >= 0.5 else 1 - pred

        color = BOX_COLORS_BGR[label]
        cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), color, 2)
        text = f"{DISPLAY_NAMES[label]} {confidence:.0%}"
        (text_w, text_h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        text_y = max(y1 - 8, text_h + 4)
        cv2.rectangle(frame_bgr, (x1, text_y - text_h - 6), (x1 + text_w + 6, text_y + 2), color, -1)
        cv2.putText(frame_bgr, text, (x1 + 3, text_y - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    return frame_bgr


class MaskDetectionProcessor(VideoProcessorBase):
    """Per-frame callback for the live webcam mode. Not directly testable
    here (needs a real camera + browser), but calls the same
    annotate_frame() the upload mode uses and IS tested."""

    def __init__(self):
        self.face_net, self.classifier = load_models()

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        img = frame.to_ndarray(format="bgr24")
        img = annotate_frame(img, self.face_net, self.classifier)
        return av.VideoFrame.from_ndarray(img, format="bgr24")


face_net, classifier = load_models()
metrics = load_metrics()

st.title("😷 Real-Time Face Mask Detector")
st.write(
    "Detects faces and classifies each as wearing a mask or not — live "
    "from your webcam, or from an uploaded photo. Two-stage pipeline: a "
    "DNN face detector locates faces, then a MobileNetV2 classifier "
    "checks each detected face for a mask."
)

if metrics:
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Classifier accuracy", f"{metrics['classifier']['accuracy']:.1%}")
    with col2:
        dc = metrics.get("detector_comparison")
        if dc:
            st.metric(
                "DNN detector finds masked faces", f"{dc['dnn_detection_rate']:.0%}",
                help=f"vs. only {dc['haar_detection_rate']:.0%} for the faster but far less "
                     f"reliable-on-masks Haar Cascade — see README for the full comparison.",
            )

mode = st.radio("Mode", ["📷 Upload a photo", "🎥 Live webcam"], horizontal=True)

if mode == "📷 Upload a photo":
    uploaded_file = st.file_uploader("Upload a photo with one or more faces", type=["jpg", "jpeg", "png"])
    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")
        frame_bgr = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        annotated = annotate_frame(frame_bgr.copy(), face_net, classifier)
        annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
        st.image(annotated_rgb, caption="Detected faces, classified", use_container_width=True)
    else:
        st.info("Upload a photo to see detection + classification in action.")

else:
    st.warning(
        "Requires camera permission in your browser. If video doesn't "
        "start, check your browser's camera permission for this site, "
        "and that no other app is currently using the camera."
    )
    webrtc_streamer(
        key="mask-detector",
        video_processor_factory=MaskDetectionProcessor,
        rtc_configuration=RTC_CONFIGURATION,
        media_stream_constraints={"video": True, "audio": False},
    )

st.divider()
st.caption(
    "Pipeline: DNN face detector (Caffe SSD) locates faces -> each face is "
    "cropped and resized -> MobileNetV2 classifier predicts mask / no mask. "
    "See README for why a DNN detector was used instead of the faster but "
    "much less reliable Haar Cascade for this specific task."
)
