"""
Functional Requirement #5 — lesion localization with YOLO.

Uses Ultralytics YOLOv8. Note this is PyTorch, while the classifier is
TensorFlow. That's fine and normal; they never run in the same graph.
If your supervisor insists on Faster R-CNN too, see `train_faster_rcnn()`
at the bottom for the torchvision route (slower, higher mAP on small objects).

Run:  python -m src.train_yolo --model yolov8n.pt --epochs 60
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from config import ARTIFACTS_DIR, SEED, YOLO_DIR, YOLO_IMG_SIZE  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolov8n.pt",
                    help="yolov8n/s/m.pt — start with n, it's plenty for 1 object/image")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--imgsz", type=int, default=YOLO_IMG_SIZE)
    args = ap.parse_args()

    from ultralytics import YOLO

    data_yaml = YOLO_DIR / "data.yaml"
    if not data_yaml.exists():
        raise SystemExit("Run `python -m src.data.build_yolo_dataset` first.")

    model = YOLO(args.model)
    model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        seed=SEED,
        project=str(ARTIFACTS_DIR),
        name="yolo",
        exist_ok=True,
        patience=15,
        # Lesions have no canonical orientation -> aggressive geometric aug is safe.
        fliplr=0.5, flipud=0.5, degrees=180, scale=0.3,
        # Colour is diagnostic. Keep HSV jitter conservative.
        hsv_h=0.010, hsv_s=0.3, hsv_v=0.2,
        mosaic=0.5,
    )

    metrics = model.val(split="test")
    print("\n--- Test set ---")
    print(f"mAP50    : {metrics.box.map50:.4f}")
    print(f"mAP50-95 : {metrics.box.map:.4f}")
    print(f"Weights  : {ARTIFACTS_DIR / 'yolo' / 'weights' / 'best.pt'}")


def train_faster_rcnn() -> None:
    """Sketch of the torchvision alternative, for the comparison table in your report.

    Fill in a Dataset that yields (image_tensor, {"boxes": [[x1,y1,x2,y2]],
    "labels": [cls]}) reading the same YOLO label files, then:

        import torchvision
        from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

        model = torchvision.models.detection.fasterrcnn_resnet50_fpn(weights="DEFAULT")
        in_f = model.roi_heads.box_predictor.cls_score.in_features
        model.roi_heads.box_predictor = FastRCNNPredictor(in_f, num_classes + 1)  # +1 bg
        # standard torch training loop; model(images, targets) returns a loss dict
    """
    raise NotImplementedError("See docstring — implement if your rubric needs it.")


if __name__ == "__main__":
    main()
