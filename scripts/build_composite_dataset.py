"""
build_composite_dataset.py
==========================
Tạo 2 bộ dataset riêng biệt cho Staged Training:
  - data/stage1_separate/  : roboflow_merged (giữ nguyên TẤT CẢ label, body-only bbox)
  - data/stage2_composite/ : Day_light + Night_front (composite rider bbox)

Mỗi bộ gom từ TẤT CẢ split gốc vào pool → chia lại 80/10/10.

Cách dùng:
    set PYTHONUTF8=1
    python scripts/build_composite_dataset.py
"""

import shutil
import random
import sys
from pathlib import Path
from collections import defaultdict

# Force UTF-8 output on Windows
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

# ---------------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------------
DATA_DIR = Path("c:/Nguyen/Traffic_Detecion/data")

STAGE1_OUTPUT = DATA_DIR / "stage1_separate"
STAGE2_OUTPUT = DATA_DIR / "stage2_composite"

SPLIT_RATIO = {"train": 0.80, "valid": 0.10, "test": 0.10}
MAX_CAR_ONLY_IMAGES = 15_000
RANDOM_SEED = 42
IMAGE_EXTS = {".jpg", ".jpeg", ".png"}

# ---------------------------------------------------------------------------
# STAGE 1: roboflow_merged (separate labels — giữ nguyên TẤT CẢ class)
# Gốc: 0=person, 1=car, 2=bicycle, 3=motorcycle
# ---------------------------------------------------------------------------
STAGE1_DATASETS = ["roboflow_merged"]
STAGE1_REMAP = {
    0: 0,  # person     -> person
    1: 3,  # car        -> car
    2: 1,  # bicycle    -> bicycle
    3: 2,  # motorcycle -> motorcycle
}

# ---------------------------------------------------------------------------
# STAGE 2: Day_light + Night_front (composite labels)
# Gốc: 0=bicyclist, 1=ele_motorcyclist, 2=pedestrian, 3=tricycle
# ---------------------------------------------------------------------------
STAGE2_DATASETS = ["Day_light", "Night_front"]
STAGE2_REMAP = {
    0: 1,   # bicyclist        -> bicycle (composite bbox)
    1: 2,   # ele_motorcyclist -> motorcycle (composite bbox)
    2: 0,   # pedestrian       -> person
    3: -1,  # tricycle         -> DROP
}

# ---------------------------------------------------------------------------
# HELPERS
# ---------------------------------------------------------------------------

def collect_pool(ds_name: str, remap: dict) -> tuple[list, list]:
    """
    Gom tat ca anh tu moi split cua dataset, ap dung remap.
    Tra ve: (normal_pool, car_only_pool)
    """
    ds_path = DATA_DIR / ds_name
    if not ds_path.exists():
        print(f"  [SKIP] {ds_name} - khong tim thay thu muc.")
        return [], []

    normal_pool: list = []
    car_only_pool: list = []
    skipped = 0

    for split in ["train", "valid", "test"]:
        img_dir = ds_path / split / "images"
        lbl_dir = ds_path / split / "labels"
        if not img_dir.exists() or not lbl_dir.exists():
            continue

        for img_path in sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS):
            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            if not lbl_path.exists():
                skipped += 1
                continue

            raw = [l.strip() for l in lbl_path.read_text(encoding="utf-8").splitlines() if l.strip()]
            new_lines: list[str] = []
            has_non_car = False

            for line in raw:
                parts = line.split()
                if not parts:
                    continue
                orig_id = int(parts[0])
                new_id = remap.get(orig_id, -1)
                if new_id == -1:
                    continue
                new_lines.append(f"{new_id} {' '.join(parts[1:])}")
                if new_id != 3:
                    has_non_car = True

            if not new_lines:
                skipped += 1
                continue

            entry = (img_path, new_lines)
            if has_non_car:
                normal_pool.append(entry)
            else:
                car_only_pool.append(entry)

    total = len(normal_pool) + len(car_only_pool)
    print(f"  -> {ds_name}: {total} anh hop le "
          f"(normal={len(normal_pool)}, car-only={len(car_only_pool)}, skip={skipped})")
    return normal_pool, car_only_pool


def setup_output(output_dir: Path, class_names: list[str]):
    """Tao thu muc output va data.yaml."""
    if output_dir.exists():
        shutil.rmtree(output_dir)
    for split in ["train", "valid", "test"]:
        (output_dir / split / "images").mkdir(parents=True, exist_ok=True)
        (output_dir / split / "labels").mkdir(parents=True, exist_ok=True)

    names_str = str(class_names)
    yaml_text = (
        f"train: train/images\n"
        f"val:   valid/images\n"
        f"test:  test/images\n\n"
        f"nc: {len(class_names)}\n"
        f"names: {names_str}\n"
    )
    (output_dir / "data.yaml").write_text(yaml_text, encoding="utf-8")


def split_and_write(pool: list, output_dir: Path, prefix: str = "ds"):
    """Chia pool theo SPLIT_RATIO roi copy vao output_dir."""
    random.shuffle(pool)
    n = len(pool)
    n_train = int(n * SPLIT_RATIO["train"])
    n_valid = int(n * SPLIT_RATIO["valid"])

    buckets = {
        "train": pool[:n_train],
        "valid": pool[n_train: n_train + n_valid],
        "test":  pool[n_train + n_valid:],
    }

    for split, items in buckets.items():
        for img_path, new_lines in items:
            stem = f"{prefix}_{img_path.stem}"
            out_img = output_dir / split / "images" / f"{stem}{img_path.suffix}"
            out_lbl = output_dir / split / "labels" / f"{stem}.txt"
            shutil.copy2(img_path, out_img)
            out_lbl.write_text("\n".join(new_lines) + "\n", encoding="utf-8")


def print_summary(output_dir: Path, stage_name: str):
    """In thong ke class distribution cho moi split."""
    class_names = {0: "person", 1: "bicycle", 2: "motorcycle", 3: "car"}
    print(f"\n{'='*60}")
    print(f"  {stage_name}: {output_dir}")
    print(f"{'='*60}")

    for split in ["train", "valid", "test"]:
        img_dir = output_dir / split / "images"
        lbl_dir = output_dir / split / "labels"
        if not img_dir.exists():
            continue

        img_count = len(list(img_dir.iterdir()))
        counts: dict[int, int] = defaultdict(int)
        for lbl in lbl_dir.iterdir():
            for line in lbl.read_text(encoding="utf-8").splitlines():
                parts = line.split()
                if parts:
                    counts[int(parts[0])] += 1

        total_boxes = sum(counts.values())
        print(f"\n  [{split}]  {img_count} anh  |  {total_boxes} boxes")
        for cid in sorted(counts):
            print(f"    class {cid} ({class_names.get(cid, '?'):<12}): {counts[cid]:>7}")


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    random.seed(RANDOM_SEED)

    # ==================== STAGE 1 ====================
    print("\n" + "=" * 60)
    print("  STAGE 1: Separate labels (roboflow_merged)")
    print("=" * 60)

    setup_output(STAGE1_OUTPUT, ["person", "bicycle", "motorcycle", "car"])

    s1_normal: list = []
    s1_car_only: list = []

    for ds in STAGE1_DATASETS:
        n, c = collect_pool(ds, STAGE1_REMAP)
        s1_normal.extend(n)
        s1_car_only.extend(c)

    # Capping car-only
    random.shuffle(s1_car_only)
    kept_car = s1_car_only[:MAX_CAR_ONLY_IMAGES]
    print(f"\n  Car-only: giu {len(kept_car)} / {len(s1_car_only)} anh (cap={MAX_CAR_ONLY_IMAGES})")

    s1_pool = s1_normal + kept_car
    print(f"  Stage 1 pool: {len(s1_pool)} anh")

    split_and_write(s1_pool, STAGE1_OUTPUT, prefix="s1")
    print_summary(STAGE1_OUTPUT, "STAGE 1 SUMMARY")

    # ==================== STAGE 2 ====================
    print("\n" + "=" * 60)
    print("  STAGE 2: Composite labels (Day_light + Night_front)")
    print("=" * 60)

    setup_output(STAGE2_OUTPUT, ["person", "bicycle", "motorcycle", "car"])

    s2_normal: list = []
    s2_car_only: list = []  # should be empty for composite datasets

    for ds in STAGE2_DATASETS:
        n, c = collect_pool(ds, STAGE2_REMAP)
        s2_normal.extend(n)
        s2_car_only.extend(c)

    s2_pool = s2_normal + s2_car_only
    print(f"\n  Stage 2 pool: {len(s2_pool)} anh")

    split_and_write(s2_pool, STAGE2_OUTPUT, prefix="s2")
    print_summary(STAGE2_OUTPUT, "STAGE 2 SUMMARY")

    print(f"\n{'='*60}")
    print(f"  HOAN THANH!")
    print(f"  Stage 1: {STAGE1_OUTPUT}")
    print(f"  Stage 2: {STAGE2_OUTPUT}")
    print(f"{'='*60}")
