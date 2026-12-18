# Contributing Guide

> **[Tiếng Việt](CONTRIBUTING.md)** | **English**

Thank you for your interest in contributing to **AgriLabel**! Below is the standard workflow for setting up your development environment, navigating the codebase, and submitting a Pull Request (PR).

---

## 1. Development Setup

1. Fork this repository and clone it locally:
   ```powershell
   git clone https://github.com/<your-username>/auto-label.git
   cd auto-label
   ```
2. Create and activate `.venv`:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
3. Install PyTorch (CUDA or CPU) and dependencies:
   ```powershell
   pip install -r requirements.txt
   ```

---

## 2. Codebase Structure

- `backend/config.py`: Paths, model IDs (`OWLv2`, `SAM 2`), and default inference parameters.
- `backend/hardware.py`: Device detection (`CUDA`/`CPU`), `bfloat16`/`float16` selection, and VRAM monitoring.
- `backend/pipeline.py`: AI inference pipeline (OWLv2 Large + SAM 2 with image embedding caching).
- `backend/image_utils.py`: `.heic` decoding, NMS, polygon/contour utilities, YOLO & `focus_regions.json` export.
- `backend/main.py`: FastAPI REST API and static frontend serving.
- `backend/video_stub.py`: Modular stub for future FPS-based video frame extraction.
- `frontend/`: Vanilla HTML/CSS/JS UI (`index.html`, `styles.css`, `app.js`).

---

## 3. Pull Request Workflow

1. Create a new branch from `main` with a descriptive name:
   ```bash
   git checkout -b feat/feature-name
   # or
   git checkout -b fix/issue-description
   ```
2. Keep changes focused and never commit personal datasets or environment folders (`.venv/`, `input_images/`, `output_labels/` are ignored via `.gitignore`).
3. Verify your changes before committing:
   - Server starts cleanly: `python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000`
   - CLI help works: `python -m backend.batch_run --help`
   - If modifying `frontend/`, verify both **Light Mode** and **Dark Mode**, as well as hover explanation tooltips (`data-help`).
4. Use clear commit messages (e.g., `feat: add video FPS extraction`, `fix: handle empty polygon export`) and open a Pull Request describing your changes.

---

## 4. Reporting Issues

When opening an Issue, please include:
- OS, Python version, and GPU/CPU info (shown in the `RUNNING ON` panel).
- Steps to reproduce the issue and any terminal error logs.
