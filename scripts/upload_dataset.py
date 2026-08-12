"""
upload_dataset.py - Upload dataset to Kaggle using Python API.

Usage:
    python scripts/upload_dataset.py

IMPORTANT - API Key:
    This script requires a LEGACY Kaggle API key (32-char hex, no KGAT_ prefix).
    Steps to get it:
      1. Go to https://www.kaggle.com/settings
      2. Scroll to "API" section
      3. Click "Create New Token"  (or "Expire API token" first, then create)
      4. Open the downloaded kaggle.json → copy the "key" value
      5. Paste it into KAGGLE_KEY below
"""

import os
import json
import subprocess
import sys
from pathlib import Path

# ── Config ────────────────────────────────────────────────────────────────────
KAGGLE_USERNAME = "nguyenhuynhhh"          # <-- your Kaggle username
DATASET_SLUG    = "bmd45-traffic-subset"
DATASET_DIR     = Path("data/bmd45_subset")
# ⚠️  MUST be a legacy key (32 hex chars), NOT a KGAT_ OAuth token.
#     KGAT_ tokens do NOT support file upload (returns 401).
KAGGLE_KEY      = "99fd954c6c8c0ac994c795b8b6918845"   # <-- paste your key here!

# ── Step 1: Install kaggle package ────────────────────────────────────────────
print("[1/5] Installing kaggle package...")
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "kaggle"])

# ── Validate key format ───────────────────────────────────────────────────────
if KAGGLE_KEY == "YOUR_KAGGLE_KEY_HERE":
    print("\n❌ LỖI: Vui lòng thay 'YOUR_KAGGLE_KEY_HERE' bằng Kaggle Key của bạn (dòng 29).\n")
    sys.exit(1)

if KAGGLE_KEY.startswith("KGAT_"):
    print()
    print("=" * 65)
    print("  ❌  ERROR: KGAT_ token detected!")
    print()
    print("  KGAT_ is an OAuth token — it cannot upload files (401).")
    print("  You need a LEGACY API key instead:")
    print("=" * 65)
    sys.exit(1)

# ── Step 2: Setup credentials ─────────────────────────────────────────────────
print("[2/5] Setting up Kaggle credentials...")
os.environ["KAGGLE_KEY"]      = KAGGLE_KEY
os.environ["KAGGLE_USERNAME"] = KAGGLE_USERNAME

kaggle_dir  = Path.home() / ".kaggle"
kaggle_dir.mkdir(exist_ok=True)
kaggle_json = kaggle_dir / "kaggle.json"
kaggle_json.write_text(json.dumps({"username": KAGGLE_USERNAME, "key": KAGGLE_KEY}), encoding="utf-8")
if os.name != "nt":
    os.chmod(str(kaggle_json), 0o600)
print(f"  Credentials saved to: {kaggle_json}")

# ── Step 3: Create dataset-metadata.json ──────────────────────────────────────
print("[3/5] Creating dataset metadata...")
metadata = {
    "title"   : "BMD45-Traffic-Subset",
    "id"      : f"{KAGGLE_USERNAME}/{DATASET_SLUG}",
    "licenses": [{"name": "CC-BY-4.0"}],
}
meta_path = DATASET_DIR / "dataset-metadata.json"
meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
print(f"  Metadata: {meta_path}")

# ── Step 4: Show dataset stats ────────────────────────────────────────────────
print("[4/5] Dataset statistics:")
img_dir = DATASET_DIR / "BMD-45-Train" / "images_000"
count   = len(list(img_dir.glob("*"))) if img_dir.exists() else 0
print(f"  images_000: {count:5d} images")

# ── Step 5: Upload via Python API ─────────────────────────────────────────────
print("[5/5] Uploading to Kaggle...")
print(f"  Dataset ID: {KAGGLE_USERNAME}/{DATASET_SLUG}")
print(f"  Source dir: {DATASET_DIR.resolve()}")
print()

try:
    # pyrefly: ignore [missing-import]
    import kaggle  # imported AFTER env vars are set
    kaggle.api.authenticate()
    print("  Auth: OK")

    # Check if dataset already exists
    existing = kaggle.api.dataset_list(user=KAGGLE_USERNAME)
    existing_refs = [d.ref for d in existing]
    full_ref = f"{KAGGLE_USERNAME}/{DATASET_SLUG}"

    if full_ref in existing_refs:
        print("  Dataset exists → creating new version...")
        kaggle.api.dataset_create_version(
            folder=str(DATASET_DIR),
            version_notes="Updated dataset",
            convert_to_csv=False,
            quiet=False,
            dir_mode="zip",
        )
        print("[OK] Dataset version created successfully!")
    else:
        print("  Dataset not found → creating new dataset...")
        kaggle.api.dataset_create_new(
            folder=str(DATASET_DIR),
            convert_to_csv=False,
            public=False,   # Private for now
            quiet=False,
            dir_mode="zip",
        )
        print("[OK] Dataset created successfully!")

except Exception as e:
    err = str(e)
    print(f"\n[ERROR] Upload failed: {err}")
    if "401" in err or "Unauthorized" in err:
        print()
        print("  → 401 Unauthorized: your API key is invalid or OAuth-only.")
        print("    Get a legacy key from: https://www.kaggle.com/settings")
    elif "403" in err or "Forbidden" in err:
        print()
        print("  → 403 Forbidden: dataset may be private or key lacks permission.")
    sys.exit(1)

print()
print(f"Dataset URL: https://www.kaggle.com/datasets/{KAGGLE_USERNAME}/{DATASET_SLUG}")
