"""Central configuration. Import this everywhere instead of hardcoding paths."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# ---------------- Paths ----------------
DATA_DIR       = ROOT / "data"
RAW_DIR        = DATA_DIR / "raw"            # HAM10000_images_part_1/2, masks, metadata csv
PROCESSED_DIR  = DATA_DIR / "processed"      # cleaned images + splits
YOLO_DIR       = DATA_DIR / "yolo"           # YOLO-format dataset (images/ labels/)
ARTIFACTS_DIR  = ROOT / "artifacts"          # saved models, plots, reports

RAW_IMAGES     = RAW_DIR / "images"          # merge part_1 + part_2 here
RAW_MASKS      = RAW_DIR / "masks"           # HAM10000_segmentations_lesion_tschandl
METADATA_CSV   = RAW_DIR / "HAM10000_metadata.csv"

CLASSIFIER_PATH = ARTIFACTS_DIR / "classifier.keras"
YOLO_WEIGHTS    = ARTIFACTS_DIR / "yolo" / "weights" / "best.pt"

for _p in (DATA_DIR, RAW_DIR, PROCESSED_DIR, YOLO_DIR, ARTIFACTS_DIR):
    _p.mkdir(parents=True, exist_ok=True)

# ---------------- Classes ----------------
# HAM10000 ships 7 diagnostic labels. The project spec asks for 4.
# NOTE: HAM10000 has NO true SCC class. `akiec` = actinic keratoses /
# intraepithelial carcinoma (Bowen's disease) = SCC *in situ*, so we map it
# to the SCC family and say so explicitly in the report.
HAM_TO_PROJECT = {
    "mel":   "MEL",     # Melanoma
    "bcc":   "BCC",     # Basal cell carcinoma
    "akiec": "SCC",     # SCC family (AK / Bowen's = SCC in situ)
    "bkl":   "BENIGN",  # Benign keratosis
    "nv":    "BENIGN",  # Melanocytic nevi
    "df":    "BENIGN",  # Dermatofibroma
    "vasc":  "BENIGN",  # Vascular lesions
}

CLASS_NAMES = ["BENIGN", "MEL", "BCC", "SCC"]          # index == label id
CLASS_TO_ID = {c: i for i, c in enumerate(CLASS_NAMES)}
NUM_CLASSES = len(CLASS_NAMES)

# Human-readable, for the UI
CLASS_FULL_NAME = {
    "BENIGN": "Benign lesion",
    "MEL":    "Melanoma",
    "BCC":    "Basal cell carcinoma",
    "SCC":    "Squamous cell carcinoma (AK / Bowen's)",
}
MALIGNANT = {"MEL", "BCC", "SCC"}

# ---------------- Training ----------------
IMG_SIZE      = 224          # classifier input (EfficientNetB0 / ResNet50 / MobileNetV2)
YOLO_IMG_SIZE = 640
BATCH_SIZE    = 32
SEED          = 42
VAL_SPLIT     = 0.15
TEST_SPLIT    = 0.15

BACKBONE = "efficientnet"    # one of: efficientnet | resnet | mobilenet
EPOCHS_HEAD = 10             # stage 1: frozen backbone
EPOCHS_FINE = 20             # stage 2: unfreeze top blocks
LR_HEAD = 1e-3
LR_FINE = 1e-5
