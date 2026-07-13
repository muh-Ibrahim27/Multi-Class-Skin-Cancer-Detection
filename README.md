# Multi-Class Skin Cancer Detection & Localization

Deep-learning system that **classifies** a dermatoscopic image into four lesion
categories and **localizes** the lesion with a bounding box, wrapped in a
Streamlit GUI with Grad-CAM explanations.

- **Classification** (TensorFlow/Keras): EfficientNetB0 / ResNet50 / MobileNetV2 → 4 classes
- **Localization** (PyTorch/Ultralytics): YOLOv8 bounding boxes
- **Interpretability**: Grad-CAM heatmaps
- **GUI**: Streamlit upload-and-analyse app

---

## Which dataset — and the one thing you must know

**Use HAM10000.** It is the right choice for this project, but there is a
critical catch your proposal doesn't mention, so read this before you commit.

### The catch: your 4 classes don't exist in any dataset as-is
Your proposal asks for **Melanoma, BCC, SCC, Benign**. HAM10000 ships **7**
diagnostic labels, and **there is no SCC class in it.** Here's the honest mapping
this project uses (see `config.py → HAM_TO_PROJECT`):

| Your class | HAM10000 label(s) used | Note |
|---|---|---|
| **MEL** (Melanoma) | `mel` | direct |
| **BCC** | `bcc` | direct |
| **SCC** | `akiec` | **approximation** — `akiec` = actinic keratoses / Bowen's disease, which is SCC *in situ* (pre-invasive). Not identical to invasive SCC. |
| **BENIGN** | `nv`, `bkl`, `df`, `vasc` | four benign types merged |

**You must state this `akiec → SCC` approximation explicitly in your report.**
If your supervisor requires *true* SCC, you'd need **ISIC 2019** (it has a real
`SCC` class of 253 images) — but ISIC 2019 has **no segmentation masks**, which
breaks localization (see below). HAM10000 is the pragmatic, defensible choice.

### The second catch: localization needs boxes nobody gives you
YOLO and Faster R-CNN need **bounding boxes**. No skin dataset ships them.
HAM10000's rescue is that it *does* ship **binary segmentation masks**, and this
project **derives boxes from those masks automatically**
(`src/data/build_yolo_dataset.py`). This is the single hardest part of the
project and it's already solved for you — but it means you **must download the
masks**, not just the images.

### Where to download (all free, needs a free Harvard login)

**Primary — Harvard Dataverse** (get everything here):
`https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/DBW86T`

Download and unzip all of these:
- `HAM10000_images_part_1.zip` + `HAM10000_images_part_2.zip` → the 10,015 images
- `HAM10000_metadata.csv` → the labels
- **`HAM10000_segmentations_lesion_tschandl.zip`** → the masks (**needed for YOLO**)

**Mirrors** if Dataverse is slow:
- Kaggle: search "HAM10000" (images + metadata; the `eliocordeiropereira/skin-cancer-the-ham10000-dataset` mirror includes the ISIC-2018 test set)
- ISIC Archive: `https://www.isic-archive.com`
- Note: many Kaggle HAM10000 mirrors **omit the masks** — get those from Dataverse.

License: **CC BY-NC 4.0** (non-commercial, attribution). Fine for an academic
FYP; cite Tschandl et al., *Sci. Data* 2018.

### Class imbalance — plan for it
HAM10000 is severely imbalanced: `nv` alone is ~6,705 images while `df` is ~115.
After merging into your 4 classes, BENIGN dominates. If you ignore this, the
model predicts BENIGN for everything and still shows ~78% accuracy. This project
handles it with **class weights + augmentation** and reports **per-class recall**
and **malignant-vs-benign sensitivity** instead of trusting raw accuracy.

---

## Setup (virtual environment + VS Code)

```bash
# from the project root
# --- Windows (PowerShell) ---
powershell -ExecutionPolicy Bypass -File setup.ps1

# --- macOS / Linux ---
bash setup.sh
```

This creates `.venv/` and installs everything. Then in VS Code:

1. Open the folder.
2. `Ctrl/Cmd + Shift + P` → **Python: Select Interpreter** → pick `./.venv`.
3. The included `.vscode/launch.json` gives you one-click debug configs for every
   stage (metadata → YOLO dataset → train → evaluate → app).

**Verify the wiring before downloading 3 GB of data:**
```bash
python -m src.smoke_test
```
This runs the whole pipeline on synthetic images. If it passes, your environment
is correct.

### GPU / TensorFlow on Windows note
`tensorflow` ≥ 2.11 **has no native Windows GPU support**. Options:
- CPU only — fine for MobileNet and small runs (slower).
- **WSL2 + Ubuntu** — full GPU support, recommended for training.
- Or pin `tensorflow==2.10` on native Windows for GPU.
YOLO (PyTorch) has native Windows GPU support either way — install the CUDA
build of `torch` from pytorch.org if you have an NVIDIA card.

---

## Running the pipeline

```bash
# 0. (once) put the downloaded files in place
python -m src.data.organise_download --source /path/to/unzipped/ham10000

# 1. map 7→4 classes and make a lesion-aware stratified split
python -m src.data.prepare_metadata

# 2. derive YOLO bounding boxes from the segmentation masks
python -m src.data.build_yolo_dataset
python -m src.data.build_yolo_dataset --visualise   # eyeball the boxes!

# 3. train the classifier (two-stage transfer learning)
python -m src.train_classifier --backbone efficientnet

# 4. train the detector
python -m src.train_yolo --model yolov8n.pt --epochs 60

# 5. full metrics: accuracy/precision/recall/F1, confusion matrix, mAP, IoU
python -m src.evaluate

# 6. launch the GUI
streamlit run app/app.py
```

The app works as soon as **either** model is trained — you don't have to wait
for both.

---

## Project structure

```
skin-cancer-detection/
├── config.py                     # paths, class mapping, hyperparameters — edit here
├── requirements.txt
├── setup.ps1 / setup.sh
├── .vscode/                      # interpreter + debug launch configs
├── app/
│   └── app.py                    # Streamlit GUI (FR #6)
└── src/
    ├── preprocessing.py          # hair removal, CLAHE, denoise (FR #1)
    ├── smoke_test.py             # environment check — run this first
    ├── train_classifier.py       # FR #2, #4
    ├── train_yolo.py             # FR #5
    ├── evaluate.py               # FR #7 (+ IoU helper)
    ├── data/
    │   ├── organise_download.py  # tidy the raw download
    │   ├── prepare_metadata.py   # 7→4 classes, stratified split
    │   └── build_yolo_dataset.py # masks → bounding boxes  ← the clever bit
    └── models/
        ├── classifier.py         # ResNet/MobileNet/EfficientNet factory (FR #4)
        └── gradcam.py            # Grad-CAM (FR #8)
```

## Functional requirements → where each lives

| # | Requirement | Implementation |
|---|---|---|
| 1 | Preprocess images | `src/preprocessing.py` |
| 2 | Multi-class classification | `src/train_classifier.py` |
| 3 | Localize lesions | `src/train_yolo.py` + `app/app.py` overlay |
| 4 | ResNet / MobileNet / EfficientNet | `src/models/classifier.py` (`--backbone`) |
| 5 | YOLO / Faster R-CNN | `src/train_yolo.py` (R-CNN sketch in same file) |
| 6 | GUI upload | `app/app.py` |
| 7 | accuracy / precision / recall / F1 / IoU | `src/evaluate.py` |
| 8 | Grad-CAM | `src/models/gradcam.py`, surfaced in the app |

---

## Important honesty for your report / viva

- This is a **research prototype, not a medical device.** The app says so, and
  you should too. Don't overclaim clinical performance.
- The **`akiec → SCC` mapping is an approximation** (SCC in situ, not invasive SCC).
- Boxes are **derived from segmentation masks**, so localization quality is
  bounded by mask quality — mention this as a limitation.
- Report **per-class recall and malignant sensitivity**, not just accuracy;
  a missed melanoma is the failure that matters.

## Citation
Tschandl, P., Rosendahl, C. & Kittler, H. *The HAM10000 dataset, a large
collection of multi-source dermatoscopic images of common pigmented skin
lesions.* Sci. Data 5, 180161 (2018). doi:10.1038/sdata.2018.161
