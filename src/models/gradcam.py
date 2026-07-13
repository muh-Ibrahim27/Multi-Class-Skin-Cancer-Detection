"""
Functional Requirement #8 — Grad-CAM interpretability.

Gotcha this file handles for you: because `build_model` nests the pretrained
network as a *sub-model*, `model.get_layer("top_conv")` raises ValueError —
the conv layer lives one level down. We reach into `model.base_model` instead.
"""
from __future__ import annotations

import cv2
import numpy as np
import tensorflow as tf


def compute_gradcam(
    model: tf.keras.Model,
    img_batch: np.ndarray,
    last_conv_layer: str,
    class_index: int | None = None,
) -> tuple[np.ndarray, int, float]:
    """Return (heatmap in [0,1] at conv resolution, predicted class, confidence)."""
    base = getattr(model, "base_model", None)
    if base is None:
        raise ValueError("Model has no .base_model handle — rebuild via build_model().")

    conv_layer = base.get_layer(last_conv_layer)

    # Sub-model exposing the conv feature maps of the nested backbone.
    backbone_tap = tf.keras.Model(base.inputs, [conv_layer.output, base.output])

    # Re-run the outer graph, capturing the conv activations en route.
    with tf.GradientTape() as tape:
        x = img_batch
        for layer in model.layers:
            if layer.name == "augmentation":
                continue                       # no augmentation at inference
            if layer is base:
                conv_out, x = backbone_tap(x)
                tape.watch(conv_out)
            elif layer.name != "image":
                x = layer(x)

        preds = x
        if class_index is None:
            class_index = int(tf.argmax(preds[0]))
        loss = preds[:, class_index]

    grads = tape.gradient(loss, conv_out)
    if grads is None:
        raise RuntimeError("No gradient flowed to the conv layer.")

    # Channel importance = spatially averaged gradient
    weights = tf.reduce_mean(grads, axis=(0, 1, 2))
    heatmap = tf.reduce_sum(conv_out[0] * weights, axis=-1)

    heatmap = tf.maximum(heatmap, 0)                       # ReLU
    denom = tf.reduce_max(heatmap)
    heatmap = heatmap / denom if denom > 0 else heatmap

    return heatmap.numpy(), class_index, float(preds[0][class_index])


def overlay_heatmap(
    img_bgr: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.4,
    colormap: int = cv2.COLORMAP_JET,
) -> np.ndarray:
    """Blend a Grad-CAM heatmap over the original image. Returns BGR uint8."""
    h, w = img_bgr.shape[:2]
    hm = cv2.resize(heatmap, (w, h), interpolation=cv2.INTER_LINEAR)
    hm = np.uint8(255 * np.clip(hm, 0, 1))
    hm = cv2.applyColorMap(hm, colormap)
    return cv2.addWeighted(img_bgr, 1 - alpha, hm, alpha, 0)
