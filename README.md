Multi-Class Skin Cancer Detection and Localization

A deep learning system that classifies skin lesions into 4 categories and localizes them with bounding boxes, with a web-based GUI for easy use.


What This Project Does


Classifies dermoscopic skin images into: Melanoma, Basal Cell Carcinoma (BCC), Squamous Cell Carcinoma (SCC), and Benign
Localizes the lesion in the image using a bounding box (YOLO)
Explains predictions visually using Grad-CAM heatmaps
GUI — upload any image and get instant results in the browser



Project Structure

skin-cancer-detection/
├── app/
│   └── app.py                  # Streamlit web interface
├── src/
│   ├── preprocessing.py        # Image cleaning (hair removal, CLAHE, denoising)
│   ├── train_classifier.py     # Train EfficientNet / ResNet / MobileNet
│   ├── train_yolo.py           # Train YOLOv8 lesion detector
│   ├── evaluate.py             # Metrics: accuracy, F1, IoU, confusion matrix
│   ├── smoke_test.py           # Quick environment check
│   ├── data/
│   │   ├── organise_download.py    # Sort raw dataset files
│   │   ├── prepare_metadata.py     # Build train/val/test splits
│   │   └── build_yolo_dataset.py   # Convert masks to bounding boxes
│   └── models/
│       ├── classifier.py       # Model factory (3 backbones)
│       └── gradcam.py          # Grad-CAM visualization
├── config.py                   # All paths and settings
├── requirements.txt            # All dependencies
└── README.md


Dataset

HAM10000 — Human Against Machine with 10,000 training images

SourceLinkHarvard Dataverse (full, with masks)https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/DBW86TKaggle mirror (images + metadata)https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000Kaggle with maskshttps://www.kaggle.com/datasets/surajghuwalewala/ham1000-segmentation-and-classification

Class mapping used in this project:

Project ClassHAM10000 LabelCountBENIGNnv, bkl, df, vasc~8,061MELmel~1,113BCCbcc~514SCCakiec (SCC in situ)~327


Note: HAM10000 has no true SCC class. akiec (actinic keratoses / Bowen's disease) is used as SCC in situ, which is SCC's precursor. This approximation is stated clearly in the project report.




Setup

1. Create and activate virtual environment

Windows:

powershellpython -m venv .venv
.\.venv\Scripts\Activate.ps1

Mac/Linux:

bashpython3 -m venv .venv
source .venv/bin/activate

2. Install dependencies

powershellpip install -r requirements.txt

3. Verify everything works

powershellcd skin-cancer-detection
python -m src.smoke_test

Should print: All smoke tests passed. Environment is wired correctly.


Running the Pipeline


Important: Always cd skin-cancer-detection first, and make sure (.venv) shows in your terminal prompt before running any command.



Step 1 — Organise the downloaded dataset

powershellpython -m src.data.organise_download --source "PATH\TO\YOUR\ham10000_raw"

Step 2 — Build class labels and train/val/test split

powershellpython -m src.data.prepare_metadata

Step 3 — Build YOLO bounding boxes from segmentation masks

powershellpython -m src.data.build_yolo_dataset
python -m src.data.build_yolo_dataset --visualise

Open yolo_label_check.png and confirm green boxes sit on the lesions.

Step 4 — Train the classifier

powershellpython -m src.train_classifier --backbone efficientnet

Backbone options: efficientnet (recommended), resnet, mobilenet

Step 5 — Train the YOLO detector

powershellpython -m src.train_yolo --model yolov8n.pt --epochs 60

Step 6 — Evaluate both models

powershellpython -m src.evaluate

Outputs: accuracy, precision, recall, F1-score, confusion matrix, mAP, IoU

Step 7 — Launch the web GUI

powershellstreamlit run app/app.py

Opens automatically at http://localhost:8501


Tools and Technologies

CategoryToolsLanguagePython 3.11ClassificationTensorFlow, KerasDetectionPyTorch, Ultralytics YOLOv8Image ProcessingOpenCV, AlbumentationsMetricsScikit-learnFrontendStreamlitDatasetHAM10000 (ISIC)BackbonesEfficientNetB0, ResNet50, MobileNetV2


Evaluation Metrics

MetricUsed ForAccuracyOverall correctnessPrecisionHow many detections were correctRecallHow many actual cases were caughtF1-ScoreBalance of precision and recallIoUBounding box overlap qualitymAP@0.50YOLO detection performanceGrad-CAMVisual explanation of predictions


Important: Raw accuracy is misleading on this dataset due to class imbalance. Always check per-class recall for MEL, BCC and SCC — a missed melanoma is the failure that matters most.




GUI Features


Upload any dermoscopic image (JPG, PNG, BMP)
Toggle preprocessing steps (hair removal, CLAHE, denoising)
View Original / Preprocessed / Detection / Grad-CAM tabs
See 4-class prediction with confidence bars
Malignant vs Benign verdict with colour coding
Adjustable detection confidence threshold
Adjustable Grad-CAM opacity



Disclaimer

This is a research prototype built for academic purposes. It is not a medical device, has not been clinically validated, and must not be used to make any diagnostic or treatment decisions. Any skin lesion of concern should be examined by a qualified dermatologist.
