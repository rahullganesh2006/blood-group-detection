# Limitations

## Scientific Limitations

### 1. No Established Biological Basis

There is no peer-reviewed scientific consensus establishing a direct causal or correlational link between fingerprint ridge patterns (dermatoglyphics) and ABO/Rh blood group. Any classifier achieving above-random performance on a labelled dataset may be exploiting:

- Accidental correlations in the specific dataset used
- Demographic or population-level confounds in the sample
- Imaging artifacts or dataset collection biases
- Spurious patterns unrelated to any biological mechanism

**This project does not claim to establish or validate any biological relationship.** It is a comparative study of machine learning methods on a publicly available labelled dataset.

### 2. Dataset Provenance

The recommended Kaggle dataset (`rajumavinmar/finger-print-based-blood-group-dataset`) has the following known limitations:

- The methodology by which blood-group labels were assigned is not documented in the Kaggle description
- The demographic composition of the donors is unknown
- It is not peer-reviewed or published in a medical journal
- Independent verification of the labels is not possible

### 3. Participant-Level Leakage Risk

Participant identifiers are not available in the public dataset. The train/val/test split is performed at the image level. If multiple fingerprint images from the same person appear in the dataset, those images may appear across splits. This means:

- The test-set results may overestimate generalisation to truly unseen individuals
- The true person-level generalisation performance is unknown

### 4. Small Dataset Effects

With ~6,000 images across 8 classes (~750 per class), the dataset is small for deep learning. This means:

- CNN results are highly sensitive to the random seed and augmentation choices
- Confidence intervals on metrics are wide (not calculated here due to sample-size limitations)
- Results may not generalise to other fingerprint datasets or acquisition devices

### 5. Metric Interpretation

- Macro F1 above the random baseline (12.5% for 8 balanced classes) does not imply a reliable diagnostic capability
- A model can achieve non-trivial macro F1 by learning dataset-specific artifacts
- No statistical significance tests are reported because the sample sizes do not justify the assumptions of standard paired tests

---

## Technical Limitations

### 6. CPU-Only CNN Training

TensorFlow is configured for CPU use. This limits:

- CNN depth (a shallow 3-block architecture is used)
- Training epochs (EarlyStopping compensates)
- Feasibility of transfer learning with larger models (e.g., ResNet50, EfficientNet)

### 7. In-Memory Job Tracking

Training jobs are tracked in a Python dictionary (in-memory). This means:

- Job status is lost on server restart
- No persistent job queue or message broker is used
- Concurrent training of the same model is prevented, but concurrent training of different models is possible and may contend for CPU resources

### 8. Single-Threaded Inference

The prediction service caches models in memory but does not use a proper model server (e.g., TensorFlow Serving, TorchServe). For production use, a proper inference server would be required.

---

## Ethical Limitations

### 9. Biometric Data

Fingerprints are sensitive biometric data. This application:

- Must not be used to process real patient fingerprint data without ethics approval
- Must not upload fingerprint images to external services
- Must not store fingerprint images beyond the local filesystem

### 10. Medical Misuse Prevention

This application explicitly displays disclaimers on every prediction and throughout the UI. However:

- No technical guardrail can fully prevent misuse if a user ignores the disclaimers
- This application must not be deployed in any clinical, hospital, or health screening context

---

## What This Project Does Not Claim

- That fingerprints can reliably determine blood group ❌
- That the observed accuracy scores have clinical significance ❌
- That the dataset labels are independently verified ❌
- That the models generalise to other fingerprint scanners or populations ❌
- That the results are reproducible across different random seeds (they may vary slightly) ❌

## What This Project Does Show

- A complete, working end-to-end ML pipeline implemented in Python ✅
- A meaningful comparison of LBP+SVM, HOG+RF, and CNN using consistent evaluation ✅
- Best practices in train/val/test splitting and leakage prevention ✅
- A professional React + FastAPI application suitable for a final-year demonstration ✅
- Honest reporting of limitations throughout the codebase and documentation ✅
