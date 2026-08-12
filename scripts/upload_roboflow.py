"""
upload_roboflow.py - Upload merged Roboflow datasets to Kaggle.

Usage:
    python scripts/upload_roboflow.py
"""

import os
import json
import subprocess
import sys
from pathlib import Path

# ── Config ────────────────────────────────────────────────────────────────────
KAGGLE_USERNAME = "nguyenhuynhhh"
DATASET_SLUG    = "roboflow-traffic-merged"
DATASET_DIR     = Path("data/roboflow_merged")
# Read KAGGLE_KEY from the existing file if possible, or use placeholder
KAGGLE_KEY      = "99fd954c6c8c0ac994c795b8b6918845"

# ── Step 1: Install kaggle package ────────────────────────────────────────────
print("[1/5] Checking kaggle package...")
try:
    import kaggle
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "kaggle"])
    import kaggle

# ── Step 2: Setup credentials ─────────────────────────────────────────────────
print("[2/5] Setting up Kaggle credentials...")
os.environ["KAGGLE_KEY"]      = KAGGLE_KEY
os.environ["KAGGLE_USERNAME"] = KAGGLE_USERNAME

# ── Step 3: Create dataset-metadata.json ──────────────────────────────────────
print("[3/5] Creating dataset metadata...")
metadata = {
    "title"   : "Roboflow Traffic Merged",
    "id"      : f"{KAGGLE_USERNAME}/{DATASET_SLUG}",
    "licenses": [{"name": "CC-BY-4.0"}],
}
meta_path = DATASET_DIR / "dataset-metadata.json"
if not DATASET_DIR.exists():
    print(f"❌ LỖI: Thư mục {DATASET_DIR} chưa tồn tại. Vui lòng chạy scripts/merge_roboflow.py trước!")
    sys.exit(1)
    
meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
print(f"  Metadata: {meta_path}")

# ── Step 4: Show dataset stats ────────────────────────────────────────────────
print("[4/5] Dataset statistics:")
for split in ["train", "valid", "test"]:
    img_dir = DATASET_DIR / split / "images"
    count = len(list(img_dir.glob("*.jpg"))) if img_dir.exists() else 0
    print(f"  {split}: {count:5d} images")

# ── Step 5: Upload via Python API ─────────────────────────────────────────────
print("[5/5] Uploading to Kaggle...")
print(f"  Dataset ID: {KAGGLE_USERNAME}/{DATASET_SLUG}")
print(f"  Source dir: {DATASET_DIR.resolve()}")
print()

try:
    kaggle.api.authenticate()
    
    existing = kaggle.api.dataset_list(user=KAGGLE_USERNAME)
    existing_refs = [d.ref for d in existing]
    full_ref = f"{KAGGLE_USERNAME}/{DATASET_SLUG}"

    if full_ref in existing_refs:
        print("  Dataset exists → creating new version...")
        kaggle.api.dataset_create_version(
            folder=str(DATASET_DIR),
            version_notes="Updated merged dataset",
            convert_to_csv=False,
            quiet=False,
            dir_mode="zip",
        )
    else:
        print("  Dataset not found → creating new dataset...")
        kaggle.api.dataset_create_new(
            folder=str(DATASET_DIR),
            convert_to_csv=False,
            public=False,
            quiet=False,
            dir_mode="zip",
        )
    print("\n[OK] Dataset uploaded successfully!")
    print(f"Dataset URL: https://www.kaggle.com/datasets/{KAGGLE_USERNAME}/{DATASET_SLUG}")

except Exception as e:
    print(f"\n[ERROR] Upload failed: {e}")
    sys.exit(1)
