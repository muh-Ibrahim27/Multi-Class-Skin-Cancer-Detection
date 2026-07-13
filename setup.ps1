# Windows / PowerShell setup.  Run from the project root:
#     powershell -ExecutionPolicy Bypass -File setup.ps1
Write-Host "Creating virtual environment (.venv)..." -ForegroundColor Cyan
python -m venv .venv

Write-Host "Activating..." -ForegroundColor Cyan
. .\.venv\Scripts\Activate.ps1

Write-Host "Upgrading pip..." -ForegroundColor Cyan
python -m pip install --upgrade pip

Write-Host "Installing requirements (this takes a few minutes)..." -ForegroundColor Cyan
pip install -r requirements.txt

Write-Host ""
Write-Host "Done. Next steps:" -ForegroundColor Green
Write-Host "  1. python -m src.smoke_test        # verify the wiring"
Write-Host "  2. Download HAM10000 into data/raw (see README)"
Write-Host "  3. python -m src.data.prepare_metadata"
Write-Host "  4. python -m src.data.build_yolo_dataset"
Write-Host "  5. python -m src.train_classifier --backbone efficientnet"
Write-Host "  6. python -m src.train_yolo"
Write-Host "  7. streamlit run app/app.py"
