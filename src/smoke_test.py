"""
Verifies the code wiring end-to-end WITHOUT the real dataset, using a handful
of synthetic images. Run this right after `pip install` to confirm your
environment is sane before you spend an hour downloading HAM10000.

Run:  python -m src.smoke_test
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[1]))


def test_preprocessing() -> None:
    import cv2
    from src.preprocessing import preprocess, to_model_input

    img = (np.random.rand(400, 400, 3) * 255).astype(np.uint8)
    cv2.line(img, (50, 50), (350, 360), (10, 10, 10), 2)   # fake hair

    out = preprocess(img, size=224)
    assert out.shape == (224, 224, 3), out.shape

    batch = to_model_input(img, size=224)
    assert batch.shape == (1, 224, 224, 3), batch.shape
    print("preprocessing        OK")


def test_classifier_forward() -> None:
    from src.models.classifier import build_model, last_conv_layer_name

    model = build_model("mobilenet", num_classes=4, img_size=224)  # smallest -> fast
    x = np.random.rand(2, 224, 224, 3).astype("float32") * 255
    y = model.predict(x, verbose=0)
    assert y.shape == (2, 4), y.shape
    assert np.allclose(y.sum(axis=1), 1, atol=1e-4), "softmax should sum to 1"
    assert last_conv_layer_name("mobilenet") == "out_relu"
    print("classifier forward   OK")


def test_gradcam() -> None:
    from src.models.classifier import build_model, last_conv_layer_name
    from src.models.gradcam import compute_gradcam, overlay_heatmap

    model = build_model("mobilenet", num_classes=4, img_size=224)
    x = np.random.rand(1, 224, 224, 3).astype("float32") * 255
    heat, cls, conf = compute_gradcam(model, x, last_conv_layer_name("mobilenet"))
    assert heat.ndim == 2 and 0 <= cls < 4 and 0 <= conf <= 1
    overlay = overlay_heatmap((x[0]).astype("uint8"), heat)
    assert overlay.shape == (224, 224, 3)
    print("grad-cam             OK")


def test_bbox_from_mask() -> None:
    import cv2
    from src.data.build_yolo_dataset import mask_to_bbox, to_yolo_line

    mask = np.zeros((200, 200), np.uint8)
    cv2.rectangle(mask, (40, 60), (150, 170), 255, -1)
    bbox = mask_to_bbox(mask)
    assert bbox is not None
    line = to_yolo_line(bbox, 200, 200, 2)
    cid, xc, yc, w, h = line.split()
    assert cid == "2" and 0 < float(xc) < 1 and 0 < float(w) < 1
    assert mask_to_bbox(np.zeros((200, 200), np.uint8)) is None  # empty -> None
    print("mask -> bbox         OK")


def test_iou() -> None:
    from src.evaluate import iou

    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
    assert abs(iou((0, 0, 10, 10), (5, 0, 15, 10)) - (50 / 150)) < 1e-6
    print("iou                  OK")


if __name__ == "__main__":
    print("Running smoke tests…\n")
    test_preprocessing()
    test_bbox_from_mask()
    test_iou()
    test_classifier_forward()
    test_gradcam()
    print("\nAll smoke tests passed. Environment is wired correctly.")
