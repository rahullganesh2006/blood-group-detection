# System Architecture

## Overview

The application follows a three-tier architecture: a React frontend, a FastAPI backend, and a file-based artifact store (trained models + evaluation results).

```mermaid
graph TB
    subgraph Frontend["Frontend (React + Vite + Tailwind)"]
        UI[Pages: Home / Dataset / Predict / Compare / Methodology]
        API_CLIENT[Axios API Client]
        UI --> API_CLIENT
    end

    subgraph Backend["Backend (FastAPI + Uvicorn)"]
        ROUTER[API Routers]
        HEALTH[/api/health]
        DATASET[/api/dataset]
        PREDICT[/api/predict]
        EVAL[/api/evaluation]
        MODELS_EP[/api/models/train]

        ROUTER --> HEALTH
        ROUTER --> DATASET
        ROUTER --> PREDICT
        ROUTER --> EVAL
        ROUTER --> MODELS_EP
    end

    subgraph Services["Services Layer"]
        DS[DatasetService]
        IP[ImageProcessing]
        PS[PredictionService]
        ES[EvaluationService]
    end

    subgraph ML["ML Models"]
        LBP[LBP + SVM]
        HOG[HOG + RF]
        CNN[CNN Keras]
    end

    subgraph Artifacts["Artifact Store (File System)"]
        MODELS_DIR[artifacts/models/]
        RESULTS_DIR[artifacts/results/]
        DATA_DIR[data/raw/]
    end

    API_CLIENT -->|HTTP REST| Backend
    Backend --> Services
    Services --> ML
    ML --> MODELS_DIR
    ES --> RESULTS_DIR
    DS --> DATA_DIR
```

## Data Flow — Training

```mermaid
sequenceDiagram
    participant UI as React Frontend
    participant API as FastAPI
    participant DS as DatasetService
    participant ML as Model (LBP/HOG/CNN)
    participant FS as File System

    UI->>API: POST /api/models/train/lbp_svm
    API->>API: Start background task
    API-->>UI: 200 {status: "running"}
    
    API->>DS: scan_dataset()
    DS->>FS: Read images from data/raw/
    DS-->>API: DatasetReport (valid/invalid)
    
    API->>DS: split_dataset() [stratified 70/15/15]
    DS-->>API: train_recs, val_recs, test_recs
    
    API->>ML: model.train(train_recs, val_recs)
    ML->>ML: Feature extraction + GridSearchCV
    ML->>FS: Save artifacts/models/lbp_svm.pkl
    
    API->>ML: evaluate_model(test_recs)
    ML-->>API: accuracy, macro_f1, confusion_matrix
    API->>FS: Save artifacts/results/lbp_svm_metrics.json
```

## Data Flow — Prediction

```mermaid
sequenceDiagram
    participant UI as React Frontend
    participant API as FastAPI
    participant PS as PredictionService
    participant ML as Trained Model
    participant IP as ImageProcessing

    UI->>API: POST /api/predict (image + model_name)
    API->>API: Validate file size & format
    API->>PS: registry.predict(model_name, bytes)
    PS->>ML: model.is_trained()?
    
    alt Model not trained
        PS-->>API: {error: "Model not trained"}
        API-->>UI: {predicted_label: null, error: "...", disclaimer: "..."}
    else Model ready
        PS->>IP: preprocess_uploaded_bytes()
        IP-->>PS: preprocessed array
        PS->>ML: model.predict(array)
        ML-->>PS: (label, probabilities)
        PS-->>API: {predicted_label, confidence, disclaimer}
        API-->>UI: PredictionResponse
    end
```

## Key Design Decisions

### Leakage Prevention
- All preprocessing transformations (StandardScaler for LBP/HOG) are fitted on training data only
- The test set is never passed to `model.train()` or hyperparameter tuning routines
- Train/val split is used exclusively for model selection; the test set is held out until final evaluation

### Modularity
- `image_processing.py` is the single source of truth for all preprocessing — training and inference use the same functions
- `config.py` centralises all hyperparameters; no magic numbers in model code

### Safety
- No trained model is ever replaced during inference
- Training jobs run as FastAPI `BackgroundTask`; concurrent jobs for the same model are rejected (409 Conflict)
- The prediction service returns structured error responses rather than 500 errors

### Disclaimer Enforcement
- Every prediction response includes `experimental_use_only: true` and a `disclaimer` field
- The frontend displays this disclaimer adjacent to every result
- Results are never presented as medically verified
