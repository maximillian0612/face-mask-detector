"""
train.py
--------
PROJECT 7: Real-time Face Mask Detector

TRAINING / EVALUATION SCRIPT ONLY. No Streamlit/webcam code lives here.

Two things happen here:
  1. Reproduces the Haar Cascade vs. DNN face detector comparison that
     decided detector_utils.py's design (see that file's docstring) --
     formalized into a script + plot instead of a one-off manual test.
  2. Trains a MobileNetV2 transfer-learning classifier (same proven
     approach as Project 5 -- that project already did the "custom CNN
     vs. transfer learning" comparison thoroughly; redoing it here would
     be redundant, not additive) on cropped with_mask / without_mask
     face images.

REQUIRES: mask-dataset.zip extracted into data/ first (see README).

Outputs:
    models/mask_classifier.keras
    metrics.json
    screenshots/*.png

Run:
    python train.py
    python train.py --epochs 15
"""

import argparse
import json
import locale
import sys
from datetime import datetime
from pathlib import Path

if sys.platform == "win32":
    locale.getpreferredencoding = lambda do_setlocale=True: "utf-8"
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

import cv2
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, ConfusionMatrixDisplay,
)

from detector_utils import load_face_detector, detect_faces, IMG_SIZE, CLASS_NAMES

DATA_DIR = Path("data")
MODELS_DIR = Path("models")
SCREENSHOTS_DIR = Path("screenshots")
METRICS_PATH = Path("metrics.json")
CLASSIFIER_PATH = MODELS_DIR / "mask_classifier.keras"

MOBILENET_WEIGHTS_URL = (
    "https://github.com/JonathanCMitchell/mobilenet_v2_keras/releases/"
    "download/v1.1/mobilenet_v2_weights_tf_dim_ordering_tf_kernels_1.0_128_no_top.h5"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the face mask classifier.")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--skip-detector-comparison", action="store_true",
                         help="Skip the (slower) Haar vs DNN detector benchmark.")
    return parser.parse_args()


def check_data() -> None:
    for cls in ["with_mask", "without_mask"]:
        path = DATA_DIR / cls
        if not path.exists() or not any(path.iterdir()):
            raise FileNotFoundError(
                f"{path} is missing or empty. Download mask-dataset.zip and "
                f"extract it into data/ first -- see the README."
            )
    print("=" * 60)
    print("DATA CHECK")
    print("=" * 60)
    print(f"with_mask:    {len(list((DATA_DIR/'with_mask').iterdir()))} images")
    print(f"without_mask: {len(list((DATA_DIR/'without_mask').iterdir()))} images")


def compare_face_detectors(n_samples: int = 40, random_state: int = 42) -> dict:
    """
    Reproduces the Haar Cascade vs. DNN detector comparison on masked
    faces that motivated detector_utils.py's design choice. Runs on a
    larger, seeded sample than the original manual 15-image check for a
    more stable estimate.

    Images are loaded into memory FIRST, then timed in a separate loop --
    timing cv2.imread() together with detection would measure disk I/O,
    not detector speed, and would hide the real algorithmic gap between
    the two methods.
    """
    print("\n" + "=" * 60)
    print("FACE DETECTOR COMPARISON (Haar Cascade vs. DNN, on masked faces)")
    print("=" * 60)

    rng = np.random.RandomState(random_state)
    all_files = sorted((DATA_DIR / "with_mask").iterdir())
    sample_files = rng.choice(all_files, size=min(n_samples, len(all_files)), replace=False)

    images = [cv2.imread(str(f)) for f in sample_files]
    images = [img for img in images if img is not None]

    haar_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    dnn_net = load_face_detector()

    haar_hits, dnn_hits = 0, 0
    for img in images:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if len(haar_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))) > 0:
            haar_hits += 1
        if len(detect_faces(dnn_net, img)) > 0:
            dnn_hits += 1

    # Separate timing pass, in memory, no disk I/O -- and averaged over
    # multiple repeats per image since a single call is noisy at
    # millisecond scale.
    haar_times, dnn_times = [], []
    for img in images:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        t0 = cv2.getTickCount()
        for _ in range(5):
            haar_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
        haar_times.append((cv2.getTickCount() - t0) / cv2.getTickFrequency() / 5)

        t0 = cv2.getTickCount()
        for _ in range(5):
            detect_faces(dnn_net, img)
        dnn_times.append((cv2.getTickCount() - t0) / cv2.getTickFrequency() / 5)

    n = len(images)
    results = {
        "n_samples": int(n),
        "haar_detection_rate": haar_hits / n,
        "dnn_detection_rate": dnn_hits / n,
        "haar_ms_per_frame": float(np.mean(haar_times) * 1000),
        "dnn_ms_per_frame": float(np.mean(dnn_times) * 1000),
    }
    print(f"Sample size: {n} masked-face images")
    print(f"Haar Cascade detection rate: {haar_hits}/{n} ({results['haar_detection_rate']:.1%}), "
          f"{results['haar_ms_per_frame']:.1f}ms/frame (compute only, no I/O)")
    print(f"DNN detector detection rate: {dnn_hits}/{n} ({results['dnn_detection_rate']:.1%}), "
          f"{results['dnn_ms_per_frame']:.1f}ms/frame (compute only, no I/O)")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].bar(["Haar Cascade", "DNN (SSD)"], [results["haar_detection_rate"] * 100, results["dnn_detection_rate"] * 100],
                color=["firebrick", "seagreen"])
    axes[0].set_ylabel("Masked faces detected (%)")
    axes[0].set_title("Detection Rate on Masked Faces")
    axes[0].set_ylim(0, 100)

    axes[1].bar(["Haar Cascade", "DNN (SSD)"], [results["haar_ms_per_frame"], results["dnn_ms_per_frame"]],
                color=["firebrick", "seagreen"])
    axes[1].set_ylabel("Milliseconds per frame")
    axes[1].set_title("Speed (single CPU core)")

    plt.tight_layout()
    path = SCREENSHOTS_DIR / "detector_comparison.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {path}")

    return results


def plot_sample_grid(train_ds) -> None:
    plt.figure(figsize=(9, 9))
    for images, labels in train_ds.take(1):
        for i in range(9):
            plt.subplot(3, 3, i + 1)
            plt.imshow(images[i].numpy().astype("uint8"))
            plt.title(CLASS_NAMES[int(labels[i][0])])
            plt.axis("off")
    plt.suptitle("Sample Training Images")
    path = SCREENSHOTS_DIR / "sample_images.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {path}")


def build_classifier(seed: int) -> tf.keras.Model:
    weights_path = tf.keras.utils.get_file(
        fname="mobilenetv2_128_notop.h5", origin=MOBILENET_WEIGHTS_URL,
        cache_subdir="weights", cache_dir=".",
    )
    base = tf.keras.applications.MobileNetV2(input_shape=(IMG_SIZE, IMG_SIZE, 3), include_top=False, weights=None)
    base.load_weights(weights_path)
    base.trainable = False

    augmentation = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal", seed=seed),
        tf.keras.layers.RandomRotation(0.1, seed=seed),
        tf.keras.layers.RandomZoom(0.1, seed=seed),
        tf.keras.layers.RandomBrightness(0.1, seed=seed),
    ], name="augmentation")

    inputs = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    x = augmentation(inputs)
    x = tf.keras.applications.mobilenet_v2.preprocess_input(x)
    x = base(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    outputs = tf.keras.layers.Dense(1, activation="sigmoid")(x)
    model = tf.keras.Model(inputs, outputs, name="mask_classifier")
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    return model


def evaluate_binary(y_true, y_pred, y_proba) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred)),
        "recall": float(recall_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred)),
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
    }


def get_true_and_pred(model, test_ds):
    y_true, y_proba = [], []
    for images, labels in test_ds:
        preds = model.predict(images, verbose=0).flatten()
        y_proba.extend(preds.tolist())
        y_true.extend(labels.numpy().flatten().tolist())
    y_true = np.array(y_true)
    y_proba = np.array(y_proba)
    y_pred = (y_proba >= 0.5).astype(int)
    return y_true, y_pred, y_proba


def plot_training_history(history) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(history.history["loss"], label="train")
    axes[0].plot(history.history["val_loss"], label="val")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[1].plot(history.history["accuracy"], label="train")
    axes[1].plot(history.history["val_accuracy"], label="val")
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    plt.tight_layout()
    path = SCREENSHOTS_DIR / "training_history.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {path}")


def plot_roc_and_confusion(y_true, y_pred, y_proba) -> float:
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    auc = roc_auc_score(y_true, y_proba)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].plot(fpr, tpr, label=f"AUC={auc:.3f}")
    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.4)
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].set_title("ROC Curve")
    axes[0].legend()

    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=CLASS_NAMES)
    disp.plot(ax=axes[1], cmap="Blues", colorbar=False)
    axes[1].set_title("Confusion Matrix")

    plt.tight_layout()
    path = SCREENSHOTS_DIR / "roc_and_confusion.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {path}")
    return auc


def main() -> None:
    args = parse_args()
    tf.keras.utils.set_random_seed(args.random_state)
    MODELS_DIR.mkdir(exist_ok=True)
    SCREENSHOTS_DIR.mkdir(exist_ok=True)

    check_data()

    detector_comparison = None
    if not args.skip_detector_comparison:
        detector_comparison = compare_face_detectors(random_state=args.random_state)

    train_ds = tf.keras.utils.image_dataset_from_directory(
        DATA_DIR, image_size=(IMG_SIZE, IMG_SIZE), batch_size=args.batch_size,
        validation_split=0.3, subset="training", seed=args.random_state, label_mode="binary",
    )
    val_test_ds = tf.keras.utils.image_dataset_from_directory(
        DATA_DIR, image_size=(IMG_SIZE, IMG_SIZE), batch_size=args.batch_size,
        validation_split=0.3, subset="validation", seed=args.random_state, label_mode="binary",
    )
    print(f"\nClass indices confirmed: {train_ds.class_names} -> [0, 1] (alphabetical)")
    plot_sample_grid(train_ds)

    # Split val_test_ds further into a real validation set and a held-out
    # test set (val_test_ds is ~30% of the data; take half for each).
    val_batches = tf.data.experimental.cardinality(val_test_ds)
    test_ds = val_test_ds.take(val_batches // 2)
    val_ds = val_test_ds.skip(val_batches // 2)

    autotune = tf.data.AUTOTUNE
    train_ds = train_ds.cache().shuffle(1000, seed=args.random_state).prefetch(autotune)
    val_ds = val_ds.cache().prefetch(autotune)
    test_ds = test_ds.cache().prefetch(autotune)

    model = build_classifier(args.random_state)
    model.summary()

    early_stop = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True)
    history = model.fit(
        train_ds, validation_data=val_ds, epochs=args.epochs,
        callbacks=[early_stop], verbose=2,
    )
    plot_training_history(history)

    y_true, y_pred, y_proba = get_true_and_pred(model, test_ds)
    test_metrics = evaluate_binary(y_true, y_pred, y_proba)
    print("\n" + "=" * 60)
    print("TEST SET RESULTS")
    print("=" * 60)
    for k, v in test_metrics.items():
        print(f"  {k}: {v:.4f}")

    plot_roc_and_confusion(y_true, y_pred, y_proba)

    model.save(CLASSIFIER_PATH)
    print(f"\nSaved {CLASSIFIER_PATH}")

    metrics_out = {
        "classifier": test_metrics,
        "detector_comparison": detector_comparison,
        "n_test_samples": int(len(y_true)),
        "epochs_trained": len(history.history["loss"]),
        "img_size": IMG_SIZE,
        "random_state": args.random_state,
        "trained_at": datetime.now().isoformat(timespec="seconds"),
    }
    with open(METRICS_PATH, "w") as f:
        json.dump(metrics_out, f, indent=2)
    print(f"Saved {METRICS_PATH}")
    print("\nDone. Run 'streamlit run app.py' next.")


if __name__ == "__main__":
    main()
