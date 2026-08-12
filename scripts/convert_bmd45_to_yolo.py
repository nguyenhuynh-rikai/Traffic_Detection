"""
convert_bmd45_to_yolo.py - Chuyển đổi COCO JSON annotation của BMD-45 subset sang chuẩn YOLO (0: person, 1: car, 2: bicycle, 3: motorcycle).

Cách dùng:
    python scripts/convert_bmd45_to_yolo.py
"""

import os
import json
import shutil
import random
from pathlib import Path
from tqdm import tqdm

# ── Config ────────────────────────────────────────────────────────────────────
BASE_DIR = Path(r"C:\Nguyen\Traffic_Detecion\data\bmd45_subset")
COCO_JSON_PATH = BASE_DIR / "BMD-45-Train" / "_annotations.coco.json"
IMAGES_DIR = BASE_DIR / "BMD-45-Train" / "images_000"
OUTPUT_DIR = BASE_DIR / "bmd45_yolo"

# Split ratios
TRAIN_RATIO = 0.8
VALID_RATIO = 0.1
TEST_RATIO  = 0.1
RANDOM_SEED = 42

# Target project classes:
# 0: person, 1: car, 2: bicycle, 3: motorcycle
TARGET_CLASSES = ['person', 'car', 'bicycle', 'motorcycle']

# Map từ BMD-45 category_id (hoặc category_name) sang Target Class ID
# BMD-45 original categories:
#  0: Hatchback        -> 1 (car)
#  1: Sedan            -> 1 (car)
#  2: SUV              -> 1 (car)
#  3: MUV              -> 1 (car)
#  4: Bus              -> 1 (car)
#  5: Truck            -> 1 (car)
#  6: Three-wheeler    -> 3 (motorcycle)  (hoặc 1 nếu gom xe 3 bánh vào car)
#  7: Two-wheeler      -> 3 (motorcycle)
#  8: LCV              -> 1 (car)
#  9: Mini-bus         -> 1 (car)
# 10: Tempo-traveller  -> 1 (car)
# 11: Bicycle          -> 2 (bicycle)
# 12: Van              -> 1 (car)

BMD45_CATEGORY_MAP = {
    0: 1,   # Hatchback -> car
    1: 1,   # Sedan -> car
    2: 1,   # SUV -> car
    3: 1,   # MUV -> car
    4: 1,   # Bus -> car
    5: 1,   # Truck -> car
    6: 3,   # Three-wheeler -> motorcycle
    7: 3,   # Two-wheeler -> motorcycle
    8: 1,   # LCV -> car
    9: 1,   # Mini-bus -> car
    10: 1,  # Tempo-traveller -> car
    11: 2,  # Bicycle -> bicycle
    12: 1,  # Van -> car
}

def coco_to_yolo_bbox(bbox, img_width, img_height):
    """
    Chuyển COCO bbox [x_min, y_min, w, h] sang YOLO [x_center, y_center, w, h] (normalized).
    """
    x_min, y_min, w, h = bbox
    if w <= 0 or h <= 0:
        return None
    
    x_center = (x_min + w / 2.0) / img_width
    y_center = (y_min + h / 2.0) / img_height
    norm_w = w / img_width
    norm_h = h / img_height

    # Clamp values về [0.0, 1.0]
    x_center = max(0.0, min(1.0, x_center))
    y_center = max(0.0, min(1.0, y_center))
    norm_w = max(0.0, min(1.0, norm_w))
    norm_h = max(0.0, min(1.0, norm_h))

    return x_center, y_center, norm_w, norm_h

def main():
    print("=" * 60)
    print("  BMD-45 Subset COCO -> YOLO Converter")
    print("=" * 60)

    if not COCO_JSON_PATH.exists():
        print(f"[ERROR] Khong tim thay file JSON: {COCO_JSON_PATH}")
        return

    if not IMAGES_DIR.exists():
        print(f"[ERROR] Khong tim thay thu muc anh: {IMAGES_DIR}")
        return

    print(f"[1/4] Doc file JSON annotations ({COCO_JSON_PATH.name})...")
    with open(COCO_JSON_PATH, "r", encoding="utf-8") as f:
        coco_data = json.load(f)

    # Categories info
    categories = {cat['id']: cat['name'] for cat in coco_data.get('categories', [])}
    print("  BMD-45 Categories tim thay trong JSON:")
    for cat_id, cat_name in categories.items():
        mapped_cls = BMD45_CATEGORY_MAP.get(cat_id, -1)
        mapped_name = TARGET_CLASSES[mapped_cls] if mapped_cls != -1 else "IGNORE"
        print(f"    - ID {cat_id:2d}: {cat_name:<16} -> Target Cls {mapped_cls} ({mapped_name})")

    # Map image_id -> list annotations
    img_annotations = {}
    for ann in coco_data.get('annotations', []):
        img_id = ann['image_id']
        if img_id not in img_annotations:
            img_annotations[img_id] = []
        img_annotations[img_id].append(ann)

    # Filter images co ton tai trong folder images_000
    valid_images = []
    for img_info in coco_data.get('images', []):
        rel_path = img_info['file_name']  # e.g., 'images_000/41.png'
        filename = Path(rel_path).name
        full_img_path = IMAGES_DIR / filename
        if full_img_path.exists():
            valid_images.append((full_img_path, img_info))

    print(f"\n[2/4] Tim thay {len(valid_images)} anh thuc te trong {IMAGES_DIR.name}")

    if not valid_images:
        print("[ERROR] Khong co anh hop le nao de chuyen doi!")
        return

    # Split train / valid / test
    random.seed(RANDOM_SEED)
    random.shuffle(valid_images)

    total_imgs = len(valid_images)
    n_train = int(total_imgs * TRAIN_RATIO)
    n_valid = int(total_imgs * VALID_RATIO)

    train_imgs = valid_images[:n_train]
    valid_imgs = valid_images[n_train:n_train + n_valid]
    test_imgs  = valid_images[n_train + n_valid:]

    splits = {
        'train': train_imgs,
        'valid': valid_imgs,
        'test': test_imgs
    }

    # Reset output directory
    if OUTPUT_DIR.exists():
        print(f"\n[INFO] Xoa du lieu YOLO cu tai {OUTPUT_DIR}...")
        def handle_remove_readonly(func, path, exc_info):
            import stat
            try:
                os.chmod(path, stat.S_IWRITE)
                func(path)
            except Exception:
                pass
        try:
            shutil.rmtree(OUTPUT_DIR, onexc=handle_remove_readonly)
        except Exception as e:
            print(f"[WARN] Khong the xoa toan bo thu muc cu ({e}). Se ghi đè cac file hien co.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("\n[3/4] Chuyen doi va tao thu muc YOLO...")
    stats = {
        'split_count': {},
        'class_count': {cls_name: 0 for cls_name in TARGET_CLASSES}
    }

    for split_name, img_list in splits.items():
        out_img_dir = OUTPUT_DIR / split_name / "images"
        out_lbl_dir = OUTPUT_DIR / split_name / "labels"
        out_img_dir.mkdir(parents=True, exist_ok=True)
        out_lbl_dir.mkdir(parents=True, exist_ok=True)

        stats['split_count'][split_name] = len(img_list)

        for img_path, img_info in tqdm(img_list, desc=f"  Processing {split_name:<5}"):
            img_w = img_info['width']
            img_h = img_info['height']
            img_id = img_info['id']

            # Copy image file
            dst_img_path = out_img_dir / img_path.name
            shutil.copy2(img_path, dst_img_path)

            # Convert labels
            anns = img_annotations.get(img_id, [])
            yolo_lines = []

            for ann in anns:
                cat_id = ann['category_id']
                if cat_id not in BMD45_CATEGORY_MAP:
                    continue

                target_cls = BMD45_CATEGORY_MAP[cat_id]
                if target_cls == -1:
                    continue

                bbox = ann.get('bbox', [])
                if len(bbox) != 4:
                    continue

                yolo_bbox = coco_to_yolo_bbox(bbox, img_w, img_h)
                if yolo_bbox is None:
                    continue

                xc, yc, w, h = yolo_bbox
                yolo_lines.append(f"{target_cls} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}\n")
                stats['class_count'][TARGET_CLASSES[target_cls]] += 1

            # Save label file
            dst_lbl_path = out_lbl_dir / f"{img_path.stem}.txt"
            with open(dst_lbl_path, "w", encoding="utf-8") as f:
                f.writelines(yolo_lines)

    # [4/4] Write data.yaml
    yaml_content = f"""# YOLO Dataset config for BMD-45 Subset
path: {OUTPUT_DIR.resolve().as_posix()}
train: train/images
val: valid/images
test: test/images

nc: {len(TARGET_CLASSES)}
names: {TARGET_CLASSES}
"""
    yaml_path = OUTPUT_DIR / "data.yaml"
    yaml_path.write_text(yaml_content, encoding="utf-8")

    print("\n" + "=" * 60)
    print("  [SUCCESS] Chuyen doi BMD-45 Subset sang YOLO thanh cong!")
    print("=" * 60)
    print(f"Output Path: {OUTPUT_DIR}")
    print("\nPhan bo anh theo Split:")
    for split_name, count in stats['split_count'].items():
        print(f"  - {split_name:<5}: {count:5d} anh")

    print("\nSo luong Bounding Box theo Class:")
    for cls_name, count in stats['class_count'].items():
        print(f"  - {cls_name:<10}: {count:6d} boxes")

if __name__ == "__main__":
    main()
