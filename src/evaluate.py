"""
Functional Requirement #7 — evaluation metrics.

Reports per-class precision / recall / F1, macro & weighted averages,
a confusion matrix, and (if YOLO weights exist) mAP + mean IoU.

Read the RECALL column for MEL, BCC and SCC. A false negative on melanoma is
the failure mode that actually matters; overall accuracy hides it completely.

Run:  python -m src.evaluate
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import (
    ConfusionMatrixDisplay, classification_report, confusion_matrix, roc_auc_score,
)

sys.path.append(str(Path(__file__).resolve().parents[1]))
from config import (  # noqa: E402
    ARTIFACTS_DIR, BATCH_SIZE, CLASS_NAMES, CLASS_TO_ID, CLASSIFIER_PATH,
    IMG_SIZE, MALIGNANT, PROCESSED_DIR, YOLO_DIR, YOLO_WEIGHTS,
)

AUTOTUNE = tf.data.AUTOTUNE


def _decode(path, label):
    img = tf.io.read_file(path)
    img = tf.image.decode_jpeg(img, channels=3)
    img = tf.image.resize(img, (IMG_SIZE, IMG_SIZE))
    return tf.cast(img, tf.float32), label


def evaluate_classifier() -> None:
    if not CLASSIFIER_PATH.exists():
        print(f"No classifier at {CLASSIFIER_PATH} — skipping.")
        return

    df = pd.read_csv(PROCESSED_DIR / "splits.csv")
    test = df[df.split == "test"]
    y_true = test["label"].map(CLASS_TO_ID).to_numpy()

    ds = (tf.data.Dataset
          .from_tensor_slices((test["path"].tolist(), y_true))
          .map(_decode, num_parallel_calls=AUTOTUNE)
          .batch(BATCH_SIZE).prefetch(AUTOTUNE))

    model = tf.keras.models.load_model(CLASSIFIER_PATH, compile=False)
    probs = model.predict(ds, verbose=1)
    y_pred = probs.argmax(axis=1)

    print("\n" + "=" * 62)
    print("CLASSIFICATION REPORT (test set)")
    print("=" * 62)
    print(classification_report(y_true, y_pred, target_names=CLASS_NAMES, digits=4))

    try:
        auc = roc_auc_score(y_true, probs, multi_class="ovr", average="macro")
        print(f"Macro ROC-AUC (one-vs-rest): {auc:.4f}")
    except ValueError:
        pass

    # Clinically meaningful collapse: malignant vs benign
    mal_ids = {CLASS_TO_ID[c] for c in MALIGNANT}
    bt = np.isin(y_true, list(mal_ids)).astype(int)
    bp = np.isin(y_pred, list(mal_ids)).astype(int)
    tp = int(((bt == 1) & (bp == 1)).sum())
    fn = int(((bt == 1) & (bp == 0)).sum())
    tn = int(((bt == 0) & (bp == 0)).sum())
    fp = int(((bt == 0) & (bp == 1)).sum())
    sens = tp / (tp + fn) if tp + fn else 0.0
    spec = tn / (tn + fp) if tn + fp else 0.0
    print("\nBinary malignant-vs-benign:")
    print(f"  Sensitivity (recall on malignant): {sens:.4f}   <- the number that matters")
    print(f"  Specificity:                       {spec:.4f}")
    print(f"  Missed malignancies (FN):          {fn}")

    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(1, 2, figsize=(14, 5.5))
    ConfusionMatrixDisplay(cm, display_labels=CLASS_NAMES).plot(ax=ax[0], colorbar=False)
    ax[0].set_title("Counts")
    sns.heatmap(cm / cm.sum(axis=1, keepdims=True), annot=True, fmt=".2f",
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, cmap="Blues", ax=ax[1])
    ax[1].set_title("Row-normalised (recall per class)")
    ax[1].set_xlabel("Predicted"); ax[1].set_ylabel("True")
    fig.tight_layout()

    out = ARTIFACTS_DIR / "confusion_matrix.png"
    fig.savefig(out, dpi=150)
    print(f"\nSaved {out}")


def evaluate_detector() -> None:
    if not YOLO_WEIGHTS.exists():
        print(f"\nNo YOLO weights at {YOLO_WEIGHTS} — skipping detection metrics.")
        return

    from ultralytics import YOLO

    model = YOLO(str(YOLO_WEIGHTS))
    m = model.val(data=str(YOLO_DIR / "data.yaml"), split="test")

    print("\n" + "=" * 62)
    print("DETECTION METRICS (test set)")
    print("=" * 62)
    print(f"mAP@0.50      : {m.box.map50:.4f}")
    print(f"mAP@0.50:0.95 : {m.box.map:.4f}   <- this is your IoU-based score")
    print(f"Precision     : {m.box.mp:.4f}")
    print(f"Recall        : {m.box.mr:.4f}")
    for i, name in enumerate(CLASS_NAMES):
        try:
            print(f"  {name:<7} mAP50 = {m.box.maps[i]:.4f}")
        except (IndexError, TypeError):
            pass


def iou(box_a, box_b) -> float:
    """IoU for two (x1, y1, x2, y2) boxes — useful for a manual worked example."""
    xa, ya = max(box_a[0], box_b[0]), max(box_a[1], box_b[1])
    xb, yb = min(box_a[2], box_b[2]), min(box_a[3], box_b[3])
    inter = max(0, xb - xa) * max(0, yb - ya)
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return inter / union if union else 0.0


if __name__ == "__main__":
    evaluate_classifier()
    evaluate_detector()
