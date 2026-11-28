"""
train_all.py — Command-line script to train all three models.

Usage:
    python scripts/train_all.py [--dataset-path PATH] [--model MODEL]

Models: lbp_svm, hog_rf, cnn, all (default)
"""

import argparse
import logging
import sys
import time
from pathlib import Path

# Ensure project root is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend"))

from app.config import settings
from app.services.dataset_service import scan_dataset, split_dataset, save_dataset_summary
from app.services.evaluation_service import evaluate_model, plot_model_comparison_charts

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
logger = logging.getLogger("train_all")


def train_lbp_svm(train_recs, val_recs, test_recs, classes):
    from app.models.lbp_svm import LbpSvmModel
    from app.services.image_processing import preprocess_from_path_lbp_hog

    logger.info("=== Training LBP + SVM ===")
    model = LbpSvmModel()
    config = model.train(train_recs, val_recs)
    model.save()

    def predict_fn(rec):
        img = preprocess_from_path_lbp_hog(rec.path)
        return model.predict(img)

    evaluate_model("lbp_svm", predict_fn, test_recs, classes,
                   config.get("training_time_seconds"))
    logger.info("LBP+SVM done.")


def train_hog_rf(train_recs, val_recs, test_recs, classes):
    from app.models.hog_rf import HogRfModel
    from app.services.image_processing import preprocess_from_path_lbp_hog

    logger.info("=== Training HOG + Random Forest ===")
    model = HogRfModel()
    config = model.train(train_recs, val_recs)
    model.save()

    def predict_fn(rec):
        img = preprocess_from_path_lbp_hog(rec.path)
        return model.predict(img)

    evaluate_model("hog_rf", predict_fn, test_recs, classes,
                   config.get("training_time_seconds"))
    logger.info("HOG+RF done.")


def train_cnn(train_recs, val_recs, test_recs, classes):
    from app.models.cnn_model import CnnModel
    from app.services.image_processing import preprocess_from_path_cnn

    logger.info("=== Training CNN ===")
    model = CnnModel()
    config = model.train(train_recs, val_recs)
    model.save_config()

    def predict_fn(rec):
        img = preprocess_from_path_cnn(rec.path)
        return model.predict(img)

    evaluate_model("cnn", predict_fn, test_recs, classes,
                   config.get("training_time_seconds"))
    logger.info("CNN done.")


def main():
    parser = argparse.ArgumentParser(
        description="Train blood-group classification models on fingerprint data."
    )
    parser.add_argument(
        "--dataset-path", type=str, default=None,
        help="Path to the dataset directory (default: config DATA_DIR)",
    )
    parser.add_argument(
        "--model", type=str, default="all",
        choices=["lbp_svm", "hog_rf", "cnn", "all"],
        help="Which model(s) to train.",
    )
    args = parser.parse_args()

    dataset_path = Path(args.dataset_path) if args.dataset_path else settings.data_dir
    logger.info("Dataset path: %s", dataset_path)

    # Scan and validate
    report = scan_dataset(dataset_path)
    save_dataset_summary(report)
    logger.info("Dataset summary:\n%s", report.to_dict())

    if not report.is_valid:
        logger.error("Dataset validation failed. Aborting.")
        logger.error("Errors: %s", report.errors)
        sys.exit(1)

    classes = sorted(report.class_distribution.keys())
    train_recs, val_recs, test_recs = split_dataset(report)

    model_arg = args.model
    if model_arg in ("lbp_svm", "all"):
        train_lbp_svm(train_recs, val_recs, test_recs, classes)
    if model_arg in ("hog_rf", "all"):
        train_hog_rf(train_recs, val_recs, test_recs, classes)
    if model_arg in ("cnn", "all"):
        train_cnn(train_recs, val_recs, test_recs, classes)

    plot_model_comparison_charts()
    logger.info("All requested models trained and evaluated. "
                "Results saved to artifacts/results/")


if __name__ == "__main__":
    main()
