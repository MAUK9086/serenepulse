# SerenePulse rPPG App

Minimal standalone remote-PPG project for webcam-based pulse extraction and live session metrics.

## What Is Included

- `run_authenticity_test.py`: single-run 60s webcam authenticity and signal quality test.
- `main.py`: single-process FastAPI live server.
- `static/`: frontend files used by the live server.
- `config_unsupervised.yaml`: runtime config for the authenticity script.
- `requirements.txt`: direct dependencies only.

## Project Structure

```text
.
├── config_unsupervised.yaml
├── main.py
├── run_authenticity_test.py
├── static/
├── results/            # generated outputs (ignored by git)
├── diagnostics/        # generated diagnostics (ignored by git)
├── models/             # downloaded model assets (ignored by git)
└── venv_rppg/          # local virtual env (ignored by git)
```

## Setup

1. Create venv (if needed):

```powershell
python -m venv venv_rppg
```

2. Activate venv:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
& .\venv_rppg\Scripts\Activate.ps1
```

3. Install dependencies:

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Run

Run authenticity test:

```powershell
python run_authenticity_test.py
```

Run live server (single process):

```powershell
python main.py
```

Then open `http://127.0.0.1:8000/`.
