# Blood Group Prediction Using Fingerprint Images

> **⚗️ Experimental Academic Research — Not a Medical Tool**
> Fingerprint-based blood-group prediction is **not** an established or clinically validated diagnostic method. This project is a comparative study of machine learning and deep learning techniques for a final-year academic demonstration only. All results are experimental. No accuracy scores have been fabricated.

---

## 📋 Project Overview

A complete final-year academic project that investigates whether fingerprint image features contain useful signal for classifying blood-group labels. Three approaches are implemented and compared:

| Approach | Feature Extraction | Classifier |
|---|---|---|
| **LBP + SVM** | Local Binary Pattern histogram | Support Vector Machine (RBF kernel) |
| **HOG + RF** | Histogram of Oriented Gradients | Random Forest |
| **CNN** | Learned convolutional features | Softmax classification head |

The project provides:
- A **FastAPI** backend with training, evaluation, and inference endpoints
- A **React + Vite** frontend with interactive charts and prediction UI
- A complete **ML pipeline** with preprocessing, splitting, and evaluation

---

## 🔬 Research Motivation

Blood-group classification from fingerprint images has appeared in academic literature as an exploratory task. This project implements the three most commonly cited approaches (LBP+SVM, HOG+RF, CNN) on a publicly available labelled dataset and compares their performance using consistent, rigorous evaluation. The scientific limitations of this task are documented prominently throughout.

---

## ⚠️ Scientific Limitations

- No peer-reviewed study has established a reliable biological link between fingerprint ridge patterns and ABO/Rh blood types.
- Any classifier performance above the random baseline may reflect spurious correlations in the dataset rather than genuine biological signal.
- Results from this project **must not** be used for any medical or clinical purpose.
- See [docs/LIMITATIONS.md](docs/LIMITATIONS.md) for a full analysis.

---

## 🏗️ System Architecture

```
fingerprint-blood-group/
├── backend/
│   ├── app/
│   │   ├── main.py              # FastAPI entry point
│   │   ├── config.py            # Centralised settings (Pydantic)
│   │   ├── schemas.py           # Request/response models
│   │   ├── api/
│   │   │   ├── health.py        # GET /api/health
│   │   │   ├── dataset.py       # Dataset scan & validate
│   │   │   ├── prediction.py    # POST /api/predict
│   │   │   └── evaluation.py    # Training & evaluation
│   │   ├── services/
│   │   │   ├── image_processing.py   # Preprocessing pipeline
│   │   │   ├── dataset_service.py    # Scanning & splitting
│   │   │   ├── prediction_service.py # Model registry
│   │   │   └── evaluation_service.py # Metrics & charts
│   │   └── models/
│   │       ├── lbp_svm.py       # LBP + SVM pipeline
│   │       ├── hog_rf.py        # HOG + Random Forest
│   │       └── cnn_model.py     # CNN (TensorFlow/Keras)
│   ├── tests/                   # Pytest test suite
│   ├── venv/                    # Python virtual environment
│   └── requirements.txt
├── frontend/                    # React + Vite + Tailwind CSS
│   └── src/
│       ├── pages/               # Home, Dataset, Predict, Compare, Methodology
│       ├── components/          # Navbar, ModelCard, DisclaimerBanner, etc.
│       └── services/api.js      # Axios API client
├── data/
│   └── raw/                     # ← Place dataset here
├── artifacts/
│   ├── models/                  # Saved model artifacts (.pkl, .keras)
│   └── results/                 # Evaluation JSON, CSV, PNG charts
├── scripts/
│   └── train_all.py             # CLI training script
└── docs/                        # Extended documentation
```

---

## ⚙️ Technology Stack

| Layer | Technology |
|---|---|
| Language | Python 3.10 |
| Image processing | OpenCV, Pillow |
| Feature extraction | scikit-image (LBP, HOG) |
| Traditional ML | scikit-learn (SVM, Random Forest) |
| Deep learning | TensorFlow 2.16 / Keras 3 (CPU) |
| Visualization | Matplotlib, Seaborn, Recharts |
| Backend | FastAPI 0.111, Uvicorn |
| Frontend | React 18, Vite 8, Tailwind CSS 3 |
| API client | Axios |
| Testing | Pytest |

---

## 📦 Prerequisites

- Python 3.10+
- Node.js 18+ and npm 9+
- Git
- Kaggle account (for dataset download)

---

## 🚀 Installation

### 1. Clone and enter the project

```bash
git clone <repo-url>
cd blood_group_detection
```

### 2. Backend setup

```bash
cd backend
python -m venv venv

# Windows
.\venv\Scripts\activate

# macOS / Linux
source venv/bin/activate

pip install -r requirements.txt
```

### 3. Frontend setup

```bash
cd ../frontend
npm install
```

---

## 📁 Dataset Setup

### Recommended Dataset

**Kaggle**: [finger-print-based-blood-group-dataset](https://www.kaggle.com/datasets/rajumavinmar/finger-print-based-blood-group-dataset) by Raju Mavinmar  
~6,000 grayscale fingerprint images across 8 blood-group classes.

### Option A — Kaggle CLI (Recommended)

1. Create a Kaggle API token at https://www.kaggle.com/settings → API → Create New Token
2. Place `kaggle.json` in `~/.kaggle/` (Windows: `C:\Users\<username>\.kaggle\`)
3. Run:

```bash
# From the project root
kaggle datasets download -d rajumavinmar/finger-print-based-blood-group-dataset -p data/raw --unzip
```

### Option B — Manual Download

1. Download the ZIP from Kaggle and extract to `data/raw/`
2. Ensure the structure is:

```
data/raw/
├── A+/
│   ├── img001.jpg
│   └── ...
├── A-/
├── B+/
├── B-/
├── AB+/
├── AB-/
├── O+/
└── O-/
```

### Dataset Validation

```bash
# Via API (backend must be running):
curl http://localhost:8000/api/dataset/summary

# Or visit http://localhost:5173/dataset in the browser
```

---

## ▶️ Running the Application

### Start the backend

```bash
cd backend

# Activate virtual environment first:
.\venv\Scripts\activate          # Windows
source venv/bin/activate         # macOS / Linux

uvicorn app.main:app --reload --port 8000
```

API will be available at http://localhost:8000  
Swagger documentation: http://localhost:8000/docs

### Start the frontend

```bash
cd frontend
npm run dev
```

Frontend at http://localhost:5173

---

## 🏋️ Training Models

### Via the Web UI

1. Open http://localhost:5173
2. Ensure the dataset is set up in `data/raw/`
3. Click **"Train Model"** on any model card

### Via CLI Script

```bash
cd backend
.\venv\Scripts\activate

# Train all models
python ../scripts/train_all.py

# Train a specific model
python ../scripts/train_all.py --model lbp_svm
python ../scripts/train_all.py --model hog_rf
python ../scripts/train_all.py --model cnn

# Use a custom dataset path
python ../scripts/train_all.py --dataset-path "C:\path\to\dataset"
```

### Via API

```bash
# Start training (runs in background)
curl -X POST http://localhost:8000/api/models/train/lbp_svm

# Check training status
curl http://localhost:8000/api/models/status

# View evaluation results
curl http://localhost:8000/api/evaluation/summary
```

---

## 🧪 Testing

```bash
cd backend
.\venv\Scripts\activate

# Run all tests
pytest tests/ -v

# Run specific test files
pytest tests/test_image_processing.py -v
pytest tests/test_dataset_service.py -v
pytest tests/test_lbp_svm.py -v
pytest tests/test_hog_rf.py -v
pytest tests/test_api.py -v
```

> All test fixtures use synthetic random-noise images. These are software-mechanics tests only and do **not** constitute scientific evidence of fingerprint-to-blood-group prediction.

---

## 📊 Evaluation Artifacts

After training and evaluation, the following files are generated in `artifacts/results/`:

| File | Contents |
|---|---|
| `dataset_summary.json` | Class distribution, warnings, errors |
| `lbp_svm_metrics.json` | LBP+SVM accuracy, F1, confusion matrix |
| `hog_random_forest_metrics.json` | HOG+RF metrics |
| `cnn_metrics.json` | CNN metrics |
| `model_comparison.csv` | Side-by-side comparison table |
| `confusion_matrices/*.png` | Confusion matrix plots |
| `model_comparison_chart.png` | Bar chart of all metrics |

---

## 🔌 API Reference

| Endpoint | Method | Description |
|---|---|---|
| `/api/health` | GET | Server health check |
| `/api/dataset/summary` | GET | Dataset scan & statistics |
| `/api/dataset/validate` | POST | Validate a specific dataset path |
| `/api/models/train/{model}` | POST | Start background training |
| `/api/models/status` | GET | Training status for all models |
| `/api/evaluation/summary` | GET | All evaluation metrics |
| `/api/evaluation/{model}` | GET | Single model metrics |
| `/api/predict` | POST | Image upload + inference |

Full interactive docs: http://localhost:8000/docs

---

## 🛠️ Troubleshooting

| Problem | Solution |
|---|---|
| Backend won't start | Ensure virtual environment is activated; check `pip install -r requirements.txt` ran successfully |
| "Dataset not found" | Ensure images are in `data/raw/<ClassName>/` sub-folders |
| TF import error | TensorFlow CPU 2.16.1 requires Python 3.10–3.11; verify with `python --version` |
| Prediction returns error | Train the model first via the Home page or CLI |
| Frontend blank page | Ensure backend is running at port 8000; check browser console for CORS errors |

---

## 📚 Documentation

- [Project Workflow](docs/PROJECT_WORKFLOW.md)
- [System Architecture](docs/SYSTEM_ARCHITECTURE.md)
- [Dataset Guidelines](docs/DATASET_GUIDELINES.md)
- [Model Methodology](docs/MODEL_METHODOLOGY.md)
- [Evaluation Report](docs/EVALUATION_REPORT.md)
- [Limitations](docs/LIMITATIONS.md)

---

## 🔒 Privacy & Ethics

- Do **not** commit fingerprint image data to version control.
- Do **not** upload fingerprint images to external services.
- The `data/` directory is excluded from Git via `.gitignore`.
- Kaggle API tokens (`kaggle.json`) are excluded from Git.

---

## 📌 Implementation Status

| Stage | Status |
|---|---|
| Project structure | ✅ Complete |
| Dataset validation service | ✅ Complete |
| Image preprocessing pipeline | ✅ Complete |
| Data splitting (stratified) | ✅ Complete |
| LBP + SVM model | ✅ Complete |
| HOG + Random Forest model | ✅ Complete |
| CNN model | ✅ Complete |
| Evaluation service | ✅ Complete |
| Prediction service | ✅ Complete |
| FastAPI backend | ✅ Complete |
| React frontend | ✅ Complete |
| Frontend–backend integration | ✅ Complete |
| Automated tests | ✅ Complete |
| Documentation | ✅ Complete |
| Model training & evaluation | ⏳ Blocked — requires dataset in `data/raw/` |

---

*Built with Python + FastAPI + React for academic research. Not a medical diagnostic tool.*
