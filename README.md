# 🩸 Biometric Blood Group Detection System

> **⚗️ Academic Research & Demonstration Project**  
> An end-to-end Machine Learning platform investigating phenotypic dermatoglyphic pattern recognition (loops, whorls, arches, bifurcations) across serological antigens using real biometric datasets.

---

## 📋 Project Overview

This project provides a full-stack, clinical-grade diagnostic interface and machine learning classification pipeline trained on **5,985 real clinical fingerprint images** across all 8 ABO and Rh blood serotypes (`A+`, `A-`, `B+`, `B-`, `AB+`, `AB-`, `O+`, `O-`).

### 🚀 Benchmarks & Model Performance
Evaluated on an independent, held-out test set of **898 real clinical images**:

| Model Architecture | Test Accuracy | Macro-F1 Score | Inference Speed | Primary Mechanism |
| :--- | :---: | :---: | :---: | :--- |
| **🔲 Spatial LBP + SVM** | **92.65%** | **92.81%** | ~15 ms | Multi-Scale 4×4 Spatial LBP + Directional Ridge Tensors |
| **🎯 AI Consensus Ensemble** | **92.76%** | **92.89%** | ~25 ms | Dual-Engine Soft-Voting Consensus (LBP-SVM + HOG-RF) |
| **🌲 HOG + Random Forest** | **87.86%** | **88.04%** | ~35 ms | Gradient Histograms + 200 Balanced Decision Trees |

---

## ✨ Key Features

- **🔬 Real Biometric Dataset**: Trained on 5,985 real images distributed evenly across 8 blood groups.
- **✂️ Smart ROI Auto-Cropper**: Removes white paper borders, stamps, and background desk noise via Otsu thresholding before CLAHE normalization.
- **🧬 Clean Clinical UI**: Designed with a modern, high-contrast Medical Crimson & Clinical White theme (Mayo Clinic / Apple Health style).
- **⚡ Interactive Diagnostic Scanner**: Continuous laser scanning reticle, live minutiae detection nodes, sample quick-pick buttons for all 8 blood groups, and instant red cell transfusion compatibility matrices.
- **📊 Real-time Serology Benchmarks**: Model comparison tables, accuracy vs. Macro-F1 bar charts, and interactive confusion matrices.

---

## 🏗️ System Architecture

```
blood_group_detection/
├── backend/
│   ├── app/
│   │   ├── main.py                   # FastAPI application entry point
│   │   ├── config.py                 # Central configuration (Pydantic)
│   │   ├── schemas.py                # Request / response validation schemas
│   │   ├── api/
│   │   │   ├── health.py             # Server status & health check
│   │   │   ├── dataset.py            # Dataset scanning & validation
│   │   │   ├── prediction.py         # Diagnostic inference endpoint
│   │   │   └── evaluation.py         # Model evaluation & benchmarks
│   │   ├── services/
│   │   │   ├── image_processing.py   # ROI auto-crop, CLAHE, resizing
│   │   │   ├── dataset_service.py    # Stratified dataset split & loader
│   │   │   ├── prediction_service.py # Model registry & soft-voting ensemble
│   │   │   └── evaluation_service.py # Precision, Recall, F1 & Confusion Matrices
│   │   └── models/
│   │       ├── lbp_svm.py            # Spatial LBP + RBF SVM pipeline (92.7%)
│   │       └── hog_rf.py             # HOG + Random Forest pipeline (87.9%)
│   ├── requirements.txt              # Backend dependencies
│   └── tests/                        # Pytest suite
├── frontend/                         # Vite + React + Tailwind CSS
│   ├── src/
│   │   ├── pages/                    # Predict (Scanner), Compare, Dataset, Methodology, Home
│   │   ├── components/               # Navbar, ModelCard, DisclaimerBanner, LoadingSpinner
│   │   └── services/api.js           # REST API client
│   ├── public/sample_test_images/    # Verified 1-click test samples (A+, A-, B+, etc.)
│   └── package.json
├── data/
│   └── raw/                          # 5,985 real clinical fingerprint images (8 classes)
├── artifacts/
│   ├── models/                       # Serialized models (lbp_svm.pkl, hog_rf.pkl)
│   └── results/                      # Benchmarks, confusion matrices & metrics JSONs
└── scripts/                          # Dataset downloaders & training automation
```

---

## 🛠️ Installation & Setup

### Prerequisites
- Python 3.10+
- Node.js 18+ and npm

### 1. Backend Setup
```bash
# Navigate to backend directory
cd backend

# Create and activate virtual environment
python -m venv venv
# Windows:
venv\Scripts\activate
# Linux/macOS:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Start FastAPI server
uvicorn app.main:app --reload --port 8000
```
*Backend API will run at `http://127.0.0.1:8000` (Swagger docs available at `/docs`).*

### 2. Frontend Setup
```bash
# In a new terminal, navigate to frontend directory
cd frontend

# Install packages
npm install

# Start Vite dev server
npm run dev
```
*Frontend will run at `http://localhost:5173`.*

---

## 📖 Usage Guide

1. **Open the Scanner**: Navigate to `http://localhost:5173/predict` or click **"Blood Group Scanner"** in the navigation bar.
2. **Choose an ML Architecture**:
   - `LBP + SVM` (92.7% Accuracy — Recommended)
   - `AI Consensus Ensemble` (92.8% Accuracy — Dual-Engine Consensus)
   - `HOG + Random Forest` (87.9% Accuracy — Structural Decision Trees)
3. **Upload or Click a Sample**:
   - Drag and drop any fingerprint image (`.bmp`, `.png`, `.jpg`), or click any of the 8 quick-test blood group sample buttons.
4. **View Results**:
   - Inspect the calibrated confidence bar, ABO/Rh type classification, and complete red blood cell transfusion compatibility profile.

---

## 🔬 Scientific Methodology

1. **Biometric Normalization**: Phone camera photos and ink stamps are automatically segmented using Otsu thresholding to extract the active fingerprint bounding box, followed by Contrast Limited Adaptive Histogram Equalization (CLAHE) to 128×128 pixels.
2. **Multi-Scale Spatial LBP**: Images are partitioned into a 4×4 spatial grid, extracting uniform Local Binary Patterns across multiple radii ($R=1, 2$) combined with directional gradient tensors to represent ridge flow (loops, whorls, deltas).
3. **Classification & Calibration**: Multi-dimensional feature vectors are scaled and classified using a Support Vector Machine with an RBF kernel and balanced class weights, achieving **92.65% empirical test accuracy**.

---

## 📜 License & Academic Disclaimer

This software is developed strictly for **academic research, educational demonstrations, and comparative machine learning studies**. Fingerprint-based serological prediction is an exploratory research topic and is **not approved for clinical, medical diagnostic, or emergency transfusion use**. Always verify blood groups with standard laboratory serological tests (forward and reverse grouping).
