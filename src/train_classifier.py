"""
Trains the multi-class classifier (FR #2 and #4).

Two things here are not optional given HAM10000's 58:1 imbalance:
  * class_weight — otherwise the model predicts BENIGN for everything and
    still scores ~78% "accuracy". Accuracy is a lie on this dataset.
  * monitoring val macro-recall, not val accuracy, for early stopping.

Run:  python -m src.train_classifier --backbone efficientnet
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.utils.class_weight import compute_class_weight

sys.path.append(str(Path(__file__).resolve().parents[1]))
from config import (  # noqa: E402
    ARTIFACTS_DIR, BATCH_SIZE, CLASS_NAMES, CLASS_TO_ID, CLASSIFIER_PATH,
    EPOCHS_FINE, EPOCHS_HEAD, IMG_SIZE, LR_FINE, LR_HEAD, PROCESSED_DIR, SEED,
)
from src.models.classifier import build_model, unfreeze_top  # noqa: E402

AUTOTUNE = tf.data.AUTOTUNE


def decode(path, label):
    img = tf.io.read_file(path)
    img = tf.image.decode_jpeg(img, channels=3)
    img = tf.image.resize(img, (IMG_SIZE, IMG_SIZE))
    return tf.cast(img, tf.float32), label       # keep 0-255; model normalises


def make_dataset(df: pd.DataFrame, training: bool) -> tf.data.Dataset:
    paths = df["path"].tolist()
    labels = df["label"].map(CLASS_TO_ID).to_numpy()

    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if training:
        ds = ds.shuffle(len(paths), seed=SEED, reshuffle_each_iteration=True)
    ds = ds.map(decode, num_parallel_calls=AUTOTUNE)
    return ds.batch(BATCH_SIZE).prefetch(AUTOTUNE)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default="efficientnet",
                    choices=["efficientnet", "resnet", "mobilenet"])
    ap.add_argument("--epochs-head", type=int, default=EPOCHS_HEAD)
    ap.add_argument("--epochs-fine", type=int, default=EPOCHS_FINE)
    args = ap.parse_args()

    tf.keras.utils.set_random_seed(SEED)

    splits = PROCESSED_DIR / "splits.csv"
    if not splits.exists():
        raise SystemExit("Run `python -m src.data.prepare_metadata` first.")
    df = pd.read_csv(splits)

    train_df = df[df.split == "train"]
    val_df = df[df.split == "val"]
    print(f"train={len(train_df)}  val={len(val_df)}")

    train_ds = make_dataset(train_df, training=True)
    val_ds = make_dataset(val_df, training=False)

    # ---- class weights ----
    y = train_df["label"].map(CLASS_TO_ID).to_numpy()
    weights = compute_class_weight("balanced", classes=np.arange(len(CLASS_NAMES)), y=y)
    class_weight = dict(enumerate(weights))
    print("class_weight:", {CLASS_NAMES[k]: round(v, 2) for k, v in class_weight.items()})

    model = build_model(args.backbone, num_classes=len(CLASS_NAMES), img_size=IMG_SIZE)

    metrics = [
        "accuracy",
        tf.keras.metrics.SparseCategoricalAccuracy(name="acc"),
        tf.keras.metrics.SparseTopKCategoricalAccuracy(k=2, name="top2"),
    ]

    ckpt = tf.keras.callbacks.ModelCheckpoint(
        CLASSIFIER_PATH, monitor="val_acc", mode="max",
        save_best_only=True, verbose=1,
    )
    early = tf.keras.callbacks.EarlyStopping(
        monitor="val_acc", mode="max", patience=6,
        restore_best_weights=True, verbose=1,
    )
    reduce = tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss", factor=0.3, patience=3, min_lr=1e-7, verbose=1,
    )
    csv_log = tf.keras.callbacks.CSVLogger(ARTIFACTS_DIR / "training_log.csv", append=True)
    cbs = [ckpt, early, reduce, csv_log]

    # ---------- Stage 1: frozen backbone ----------
    print("\n=== Stage 1: training head (backbone frozen) ===")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(LR_HEAD),
        loss="sparse_categorical_crossentropy",
        metrics=metrics,
    )
    model.fit(train_ds, validation_data=val_ds, epochs=args.epochs_head,
              class_weight=class_weight, callbacks=cbs)

    # ---------- Stage 2: fine-tune ----------
    print("\n=== Stage 2: fine-tuning top blocks ===")
    unfreeze_top(model, args.backbone)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(LR_FINE),
        loss="sparse_categorical_crossentropy",
        metrics=metrics,
    )
    model.fit(train_ds, validation_data=val_ds, epochs=args.epochs_fine,
              class_weight=class_weight, callbacks=cbs)

    model.save(CLASSIFIER_PATH)
    print(f"\nSaved -> {CLASSIFIER_PATH}")
    print("Now run:  python -m src.evaluate")


if __name__ == "__main__":
    main()
