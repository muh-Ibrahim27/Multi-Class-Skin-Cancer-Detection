"""
Functional Requirement #1 — preprocessing.

Dermatoscopic images have three characteristic problems:
  1. Hair occluding the lesion       -> DullRazor inpainting
  2. Low local contrast              -> CLAHE on the L channel of LAB
  3. Vignetting / uneven illumination-> optional shading correction

Everything here operates on BGR uint8 images (OpenCV convention) and
returns BGR uint8, so the steps compose cleanly.
"""
from __future__ import annotations

import cv2
import numpy as np


# ------------------------------------------------------------------ #
# 1. Hair removal (DullRazor algorithm)
# ------------------------------------------------------------------ #
def remove_hair(img_bgr: np.ndarray, kernel_size: int = 17, threshold: int = 10) -> np.ndarray:
    """Detect dark elongated hair strands and inpaint them away.

    Blackhat morphology highlights dark structures thinner than the kernel.
    We threshold that response into a hair mask and let Telea inpainting
    fill the pixels from surrounding skin.
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_size, kernel_size))
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)

    _, mask = cv2.threshold(blackhat, threshold, 255, cv2.THRESH_BINARY)
    mask = cv2.dilate(mask, np.ones((3, 3), np.uint8), iterations=1)

    return cv2.inpaint(img_bgr, mask, inpaintRadius=3, flags=cv2.INPAINT_TELEA)


# ------------------------------------------------------------------ #
# 2. Contrast enhancement (CLAHE)
# ------------------------------------------------------------------ #
def enhance_contrast(img_bgr: np.ndarray, clip_limit: float = 2.0, grid: int = 8) -> np.ndarray:
    """Contrast Limited Adaptive Histogram Equalization on luminance only.

    Applying CLAHE to L (not to R/G/B separately) preserves the colour
    ratios that actually carry diagnostic signal.
    """
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(grid, grid))
    l = clahe.apply(l)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)


# ------------------------------------------------------------------ #
# 3. Noise removal
# ------------------------------------------------------------------ #
def denoise(img_bgr: np.ndarray, d: int = 5, sigma: int = 50) -> np.ndarray:
    """Bilateral filter: smooths noise but keeps lesion border sharp."""
    return cv2.bilateralFilter(img_bgr, d, sigma, sigma)


# ------------------------------------------------------------------ #
# 4. Shading / vignette correction  (optional, off by default)
# ------------------------------------------------------------------ #
def correct_shading(img_bgr: np.ndarray, sigma: int = 51) -> np.ndarray:
    """Divide out a heavily blurred copy to flatten uneven illumination."""
    blur = cv2.GaussianBlur(img_bgr, (sigma | 1, sigma | 1), 0).astype(np.float32) + 1.0
    flat = (img_bgr.astype(np.float32) / blur) * float(blur.mean())
    return np.clip(flat, 0, 255).astype(np.uint8)


# ------------------------------------------------------------------ #
# Pipeline
# ------------------------------------------------------------------ #
def preprocess(
    img_bgr: np.ndarray,
    size: int | None = 224,
    hair: bool = True,
    clahe: bool = True,
    bilateral: bool = True,
    shading: bool = False,
) -> np.ndarray:
    """Full preprocessing chain. Returns BGR uint8, optionally resized."""
    out = img_bgr
    if hair:
        out = remove_hair(out)
    if bilateral:
        out = denoise(out)
    if shading:
        out = correct_shading(out)
    if clahe:
        out = enhance_contrast(out)
    if size is not None:
        out = cv2.resize(out, (size, size), interpolation=cv2.INTER_AREA)
    return out


def to_model_input(img_bgr: np.ndarray, size: int = 224) -> np.ndarray:
    """BGR uint8 -> (1, size, size, 3) float32 RGB batch, scaled to [0, 255].

    Keras `preprocess_input` for EfficientNet/ResNet expects raw 0-255 RGB,
    so we deliberately do NOT divide by 255 here. The Rescaling/normalisation
    lives inside the model (see src/models/classifier.py).
    """
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    rgb = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)
    return np.expand_dims(rgb.astype(np.float32), axis=0)


if __name__ == "__main__":
    import sys

    src = sys.argv[1]
    img = cv2.imread(src)
    if img is None:
        raise SystemExit(f"Could not read {src}")

    stages = {
        "0_original": img,
        "1_hair_removed": remove_hair(img),
        "2_denoised": denoise(remove_hair(img)),
        "3_clahe": preprocess(img, size=None),
    }
    strip = np.hstack([cv2.resize(v, (300, 300)) for v in stages.values()])
    cv2.imwrite("preprocessing_stages.png", strip)
    print("Wrote preprocessing_stages.png ->", list(stages))
