# Model Methodology

## 1. Local Binary Pattern + Support Vector Machine (LBP + SVM)

### Feature Extraction

LBP characterises local image texture by comparing each pixel to its circularly-symmetric neighbourhood.

**Algorithm:**
1. For each pixel at position `(xc, yc)`, sample `P` neighbour pixels on a circle of radius `R`
2. Compare each neighbour intensity to the centre pixel: `1` if neighbour ≥ centre, `0` otherwise
3. Concatenate the binary comparisons into a code
4. For the `uniform` method: codes with at most 2 bitwise transitions are mapped to pattern index 0–P; all others map to index P+1
5. Build a histogram of codes over the image (26 bins for P=24, uniform)
6. Normalise the histogram → fixed-length feature vector

**Parameters used:**
- `P = 24` (circularly-symmetric neighbours)
- `R = 3.0` (radius)
- `method = 'uniform'`
- Feature vector length = `P + 2 = 26`

**Why LBP?** LBP is computationally efficient, invariant to monotonic grey-level changes, and captures fine texture — a property relevant to fingerprint ridge patterns.

### Classifier — SVM with RBF Kernel

The SVM finds the maximum-margin decision boundary in the LBP feature space.

- Kernel: **Radial Basis Function (RBF)** — maps features to infinite-dimensional space
- Multi-class strategy: one-vs-one (sklearn default)
- Class weights: `balanced` to compensate for class imbalance
- `probability=True` enables `predict_proba` for confidence scores

**Hyperparameter tuning:**
```
GridSearchCV(
    param_grid = {"svc__C": [0.1, 1.0, 10.0], "svc__gamma": ["scale", "auto"]},
    cv = StratifiedKFold(n_splits=5),
    scoring = "f1_macro"
)
```
Search is conducted on the combined train+val set using cross-validation. The test set is never used.

---

## 2. Histogram of Oriented Gradients + Random Forest (HOG + RF)

### Feature Extraction

HOG captures edge orientations and their spatial distribution.

**Algorithm:**
1. Compute horizontal and vertical image gradients
2. Divide the image into `pixels_per_cell`-sized cells
3. Within each cell, build an orientation histogram with `orientations` bins
4. Group cells into overlapping `cells_per_block` blocks
5. Normalise histograms within each block (L2-Hys normalisation)
6. Concatenate all block histograms → fixed-length feature vector

**Parameters used:**
- `orientations = 9`
- `pixels_per_cell = (8, 8)`
- `cells_per_block = (2, 2)`
- `block_norm = 'L2-Hys'`

**Why HOG?** HOG captures structural and edge information beyond raw texture, potentially encoding ridge orientation patterns in fingerprints.

### Classifier — Random Forest

An ensemble of decision trees, each trained on a bootstrap sample with random feature subsets.

- `class_weight = 'balanced'`
- `n_jobs = -1` (all CPU cores)
- `n_estimators` selected by 5-fold cross-validation on train+val from {50, 100, 200}
- Prediction confidence: class probability estimates via majority vote across trees

**Advantages:** Random Forest handles high-dimensional HOG features well, is robust to overfitting via bagging, and provides feature importance scores.

---

## 3. Convolutional Neural Network (CNN)

### Architecture

```
Input (128 × 128 × 3)
│
├── RandomFlip (horizontal) — training only
├── RandomRotation (±18°) — training only
├── RandomZoom (±10%) — training only
│
├── Conv2D(32, 3×3, relu) → BatchNormalization → MaxPool(2×2)
├── Conv2D(64, 3×3, relu) → BatchNormalization → MaxPool(2×2)
├── Conv2D(128, 3×3, relu) → BatchNormalization → GlobalAveragePooling2D
│
├── Dense(256, relu)
├── Dropout(0.5)
└── Dense(n_classes, softmax)
```

### Training Strategy

- **Optimizer:** Adam (lr=1e-3)
- **Loss:** Sparse Categorical Crossentropy
- **Augmentation:** Applied via Keras preprocessing layers (only active during training=True forward passes; validation is not augmented)
- **Class weighting:** `weight_i = n_total / (n_classes × count_i)` — balances gradient contribution across imbalanced classes
- **EarlyStopping:** Monitors `val_accuracy`, patience=10, restores best weights
- **ModelCheckpoint:** Saves best epoch's weights based on `val_accuracy`
- **ReduceLROnPlateau:** Halves LR on 5-epoch val_loss plateau

### Why a baseline architecture?
A small CNN avoids the false impression that CNN complexity alone proves a biological relationship. The design is intentionally modest and justified by the CPU-only training environment and the dataset size.

---

## Comparison Summary

| Aspect | LBP + SVM | HOG + RF | CNN |
|---|---|---|---|
| Feature engineering | Manual | Manual | Learned |
| Training speed | Fast | Medium | Slow (CPU) |
| Dataset sensitivity | Medium | Medium | High |
| Interpretability | High | Medium | Low |
| Hyperparameter tuning | GridSearchCV | CV over n_estimators | EarlyStopping |
| Class imbalance | class_weight | class_weight | class_weight |
| Inference speed | Very fast | Very fast | Fast |

---

## Evaluation Protocol

All models are evaluated on the **same held-out test set** using:

| Metric | Formula | Purpose |
|---|---|---|
| Accuracy | correct / total | Overall correctness |
| Macro Precision | mean(precision per class) | Per-class precision, imbalance-aware |
| Macro Recall | mean(recall per class) | Per-class recall, imbalance-aware |
| **Macro F1** | harmonic mean of macro P and R | **Primary metric** — handles class imbalance |
| Confusion matrix | n × n count matrix | Per-class error analysis |
| Training time | wall-clock seconds | Computational cost |
| Inference time | ms per sample | Deployment cost |

**Macro F1 is the primary comparison metric** because it gives equal weight to each class regardless of size, which is appropriate for the imbalanced multi-class setting.
