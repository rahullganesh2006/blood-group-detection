# Project Workflow

## End-to-End Pipeline

```mermaid
flowchart TD
    A[Raw Fingerprint Dataset] --> B[DatasetService.scan_dataset]
    B --> C{Valid?}
    C -- No --> D[Report errors & warnings\nBlock training]
    C -- Yes --> E[Stratified Split\n70% train / 15% val / 15% test]
    
    E --> F1[LBP Feature Extraction]
    E --> F2[HOG Feature Extraction]
    E --> F3[CNN Image Preprocessing]
    
    F1 --> G1[SVM with GridSearchCV\non train+val]
    F2 --> G2[RandomForest with CV\nn_estimators selection]
    F3 --> G3[CNN Training\nEarlyStopping + ModelCheckpoint]
    
    G1 --> H[Save lbp_svm.pkl]
    G2 --> H2[Save hog_rf.pkl]
    G3 --> H3[Save cnn_model.keras]
    
    H --> I[Evaluate on test set]
    H2 --> I
    H3 --> I
    
    I --> J[Generate metrics JSON\nConfusion matrices\nComparison charts]
    J --> K[Frontend display]
```

## Stage Descriptions

### Stage 1 — Dataset Discovery
The `DatasetService` recursively scans the configured `data/raw/` directory.
It supports:
- **Class-folder datasets**: one subdirectory per label
- **CSV manifests**: `image_path, label` columns

During scanning it:
1. Checks each file against supported extensions
2. Attempts to decode every image (detects corrupt files)
3. Hashes file content to detect exact duplicates
4. Counts images per class and reports imbalance warnings

### Stage 2 — Stratified Splitting
Using `sklearn.model_selection.train_test_split` with `stratify=y`:
- **70%** training
- **15%** validation (used for model selection / hyperparameter tuning)
- **15%** test (held out; evaluated only once per model)

A fixed `random_seed = 42` ensures reproducibility.

### Stage 3 — Preprocessing
All images pass through `image_processing.py`:

**For LBP / HOG:**
1. Load → RGB → Grayscale
2. Resize to 128 × 128 px (`INTER_AREA` downsampling)
3. CLAHE contrast enhancement (clip=2.0, tile=8×8)
4. Optional Gaussian denoising
5. Normalise to [0, 1] float32

**For CNN:**
1. Load → RGB
2. Resize to 128 × 128 px
3. Scale pixels to [0, 1] float32
4. Training-only augmentation via Keras layers (RandomFlip, RandomRotation, RandomZoom)

### Stage 4 — Feature Extraction

**LBP:** `skimage.feature.local_binary_pattern(P=24, R=3.0, method='uniform')`  
Output: 26-bin normalised histogram per image.

**HOG:** `skimage.feature.hog(orientations=9, pixels_per_cell=(8,8), cells_per_block=(2,2), block_norm='L2-Hys')`  
Output: Fixed-length 1-D vector per image (length depends on image size).

### Stage 5 — Training & Hyperparameter Selection

All model selection uses only the training and validation data. The test set is never touched.

**LBP + SVM:**
- `GridSearchCV(C=[0.1, 1, 10], gamma=['scale', 'auto'], cv=5, scoring='f1_macro')`

**HOG + Random Forest:**
- Cross-validated `n_estimators` selection from {50, 100, 200}
- `class_weight='balanced'`

**CNN:**
- Adam optimizer, EarlyStopping (patience=10 on val_accuracy)
- ModelCheckpoint saves best epoch
- ReduceLROnPlateau

### Stage 6 — Evaluation
`evaluation_service.evaluate_model()` runs inference on the test set and computes:
- Accuracy, Macro Precision, Macro Recall, Macro F1
- Per-class Precision, Recall, F1
- Confusion matrix
- Training and inference time

Results are saved as JSON and PNG charts.

### Stage 7 — Comparison
`build_comparison_summary()` loads all available metric files and identifies the best model by macro F1-score. The frontend fetches and displays these results in the Compare page.
