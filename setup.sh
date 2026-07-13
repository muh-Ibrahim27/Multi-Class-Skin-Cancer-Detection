#!/usr/bin/env bash
# macOS / Linux setup.  Run from the project root:  bash setup.sh
set -e

echo "Creating virtual environment (.venv)..."
python3 -m venv .venv

echo "Activating..."
# shellcheck disable=SC1091
source .venv/bin/activate

echo "Upgrading pip..."
python -m pip install --upgrade pip

echo "Installing requirements (this takes a few minutes)..."
pip install -r requirements.txt

echo ""
echo "Done. Next steps:"
echo "  1. python -m src.smoke_test        # verify the wiring"
echo "  2. Download HAM10000 into data/raw (see README)"
echo "  3. python -m src.data.prepare_metadata"
echo "  4. python -m src.data.build_yolo_dataset"
echo "  5. python -m src.train_classifier --backbone efficientnet"
echo "  6. python -m src.train_yolo"
echo "  7. streamlit run app/app.py"
