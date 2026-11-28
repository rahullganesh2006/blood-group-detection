# Dataset Guidelines

## Overview

This project expects a labelled fingerprint image dataset organized as a **class-folder** structure or a **CSV manifest**.

> [!IMPORTANT]
> Do **not** invent or modify blood-group labels. The label assigned to each image must come from the original dataset's documentation. The provenance and labeling methodology of the dataset should be understood and cited.

---

## Supported Dataset Structure

### Option 1 — Class-Folder (Recommended)

```
data/raw/
├── A+/
│   ├── img0001.jpg
│   ├── img0002.jpg
│   └── ...
├── A-/
├── B+/
├── B-/
├── AB+/
├── AB-/
├── O+/
└── O-/
```

The folder name becomes the class label. Sub-folder names must match the blood-group labels exactly (e.g., `A+`, `O-`, not `Apos` or `O_neg`).

### Option 2 — CSV Manifest

```
data/raw/
├── manifest.csv
└── images/
    ├── img0001.jpg
    └── ...
```

CSV format:
```csv
image_path,label
images/img0001.jpg,A+
images/img0002.jpg,O-
```

Paths in the CSV may be absolute or relative to the CSV file's directory.

---

## Recommended Public Dataset

| Field | Value |
|---|---|
| **Dataset** | Finger Print Based Blood Group Dataset |
| **Author** | Raju Mavinmar |
| **Platform** | Kaggle |
| **URL** | https://www.kaggle.com/datasets/rajumavinmar/finger-print-based-blood-group-dataset |
| **Size** | ~6,000 images |
| **Classes** | A+, A−, B+, B−, AB+, AB−, O+, O− |
| **Format** | Class-folder (compatible directly) |

### Download via Kaggle CLI

```bash
# 1. Place kaggle.json at C:\Users\<username>\.kaggle\kaggle.json
# 2. Run:
kaggle datasets download -d rajumavinmar/finger-print-based-blood-group-dataset -p data/raw --unzip
```

### Download Manually

1. Visit the Kaggle dataset page and click **Download**
2. Extract to `data/raw/`
3. Confirm folder structure matches the class-folder pattern above

---

## Dataset Validation

The `DatasetService` performs these checks during every scan:

| Check | Action on failure |
|---|---|
| Directory exists | Error — blocks training |
| At least 2 class folders found | Error — blocks training |
| Each image is decodable (OpenCV/Pillow) | Skips file; warns |
| Unsupported extension | Skips file; warns |
| Exact duplicate files (MD5 hash) | Warns; keeps first copy |
| Class with < 10 images | Warns; does not block |
| Total images < 50 | Error — blocks training |

---

## Class Imbalance

If classes have very different sample counts:
- Metrics will still be reported for all classes
- Models use `class_weight='balanced'` to compensate
- Macro-averaged metrics give equal weight to each class regardless of size
- Classes with < 10 samples will have unreliable per-class metrics

---

## Privacy and Ethics

- **Do not** commit raw fingerprint image data to version control
- The `data/` directory is excluded from `.gitignore`
- Participant fingerprints are biometric data — handle with care
- Do not upload fingerprint images to external APIs, cloud services, or third-party tools
- If using a real participant dataset, ensure ethics approval has been obtained

---

## Provenance Requirements

When writing your final report, document:
1. The dataset's name, source, and URL
2. How blood-group labels were assigned (self-reported? hospital records?)
3. Any known limitations of the dataset's labeling process
4. The dataset version or download date
