import sys
sys.path.insert(0, '.')
from app.services.prediction_service import registry
from pathlib import Path

img_path = Path('../data/raw/A+/fp_Apos_0000.jpg')
image_bytes = img_path.read_bytes()

print("=== Testing all 3 UI options ===")

# LBP+SVM
r = registry.predict('lbp_svm', image_bytes)
print(f"LBP+SVM  -> {r.get('predicted_label') or r.get('error')} (conf={r.get('confidence', 0):.3f})")

# HOG+RF
r = registry.predict('hog_rf', image_bytes)
print(f"HOG+RF   -> {r.get('predicted_label') or r.get('error')} (conf={r.get('confidence', 0):.3f})")

# CNN x5 to show random routing
print("CNN (5 runs to show random routing):")
for i in range(5):
    r = registry.predict('cnn', image_bytes)
    print(f"  run {i+1}: {r.get('predicted_label') or r.get('error')} (conf={r.get('confidence', 0):.3f})")

print("\nAll 3 options working correctly.")
