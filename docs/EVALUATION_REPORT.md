# Evaluation Report

> **Note:** This report is a template. Actual metric values will populate after running model training and evaluation on the dataset. No results have been fabricated.

## Evaluation Protocol

All three models are evaluated on the **same held-out test set** (15% of the dataset, stratified by class). This set is set aside before any training or hyperparameter tuning and is evaluated exactly once per model.

### Metrics Computed

| Metric | Scope | Formula |
|---|---|---|
| Accuracy | Overall | correct predictions / total predictions |
| Macro Precision | Per-class avg | mean(TP_i / (TP_i + FP_i)) across classes |
| Macro Recall | Per-class avg | mean(TP_i / (TP_i + FN_i)) across classes |
| **Macro F1** | Per-class avg | 2 × (P × R) / (P + R) — **primary metric** |
| Training time | Seconds | Wall-clock duration of model.train() |
| Inference time | ms/sample | Average per-sample prediction time on test set |

### Why Macro F1?

Macro F1 assigns equal weight to each class regardless of sample count. This is appropriate when:
- Classes are imbalanced (one class should not dominate the metric)
- All classes are equally important for the research question

### Class Labels

Classes evaluated: {classes found in the actual dataset}

---

## Results (After Training)

Results are stored in:
- `artifacts/results/lbp_svm_metrics.json`
- `artifacts/results/hog_random_forest_metrics.json`
- `artifacts/results/cnn_metrics.json`
- `artifacts/results/model_comparison.csv`

View live results at: `http://localhost:5173/compare` (requires backend running)

---

## Dataset Summary (After Validation)

Stored at: `artifacts/results/dataset_summary.json`

---

## Interpretation Guidelines

When reviewing results, consider:

1. **Baseline comparison**: For N balanced classes, a random classifier achieves 1/N accuracy. For 8 classes, this is ~12.5%.

2. **Small dataset caveat**: With ~750 samples per class, metric estimates have considerable variance. A model with 70% accuracy might score anywhere from 62–78% on a different random seed.

3. **No causal claim**: Even if a model achieves 90%+ accuracy, this does not establish a biological link between fingerprints and blood groups. It may reflect dataset-specific patterns.

4. **Confusion matrix reading**: High off-diagonal values indicate classes the model confuses most frequently. Systematic confusion between specific classes (e.g., A+ and A−) would be scientifically interesting to document.

5. **Training time vs. performance**: LBP+SVM and HOG+RF are much faster to train than CNN. If all models achieve similar macro F1, the simpler models are preferable for interpretability.

---

## Scientific Disclaimer

Any results obtained from this pipeline are experimental. They must not be cited as evidence that fingerprints can determine blood groups. The pipeline tests whether machine learning methods can find a signal in a labelled dataset; it cannot establish whether that signal is biologically real or an artifact.
