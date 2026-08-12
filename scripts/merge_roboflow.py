import os
import shutil
from pathlib import Path
from tqdm import tqdm

# ─── Config ────────────────────────────────────────────────────────────────
BASE_DIR = Path(r"C:\Nguyen\Traffic_Detecion\data")
OUTPUT_DIR = BASE_DIR / "roboflow_merged"

# Target classes for our YOLO26 training
# 0: person, 1: car, 2: bicycle, 3: motorcycle
TARGET_CLASSES = ['person', 'car', 'bicycle', 'motorcycle']

# Mapping rules per dataset
DATASETS = {
    "Street View": {
        # Original: ['bicycle', 'bus', 'car', 'motorbike', 'person', 'truck']
        0: 2,  # bicycle -> bicycle
        1: 1,  # bus -> car (khách yêu cầu xe tải/bus gom vào car)
        2: 1,  # car -> car
        3: 3,  # motorbike -> motorcycle
        4: 0,  # person -> person
        5: 1,  # truck -> car
    },
    "Traffic Accident Detection": {
        # Original: ['accident', 'bicycle', 'bus', 'car', 'motorcycle', 'person', 'truck']
        0: -1, # accident -> ignore
        1: 2,  # bicycle -> bicycle
        2: 1,  # bus -> car
        3: 1,  # car -> car
        4: 3,  # motorcycle -> motorcycle
        5: 0,  # person -> person
        6: 1,  # truck -> car
    },
    "Traffic Detection": {
        # Original: ['bicycle', 'bus', 'car', 'motorbike', 'person']
        0: 2,  # bicycle -> bicycle
        1: 1,  # bus -> car
        2: 1,  # car -> car
        3: 3,  # motorbike -> motorcycle
        4: 0,  # person -> person
    },
    "bmd45_subset/bmd45_yolo": {
        # Normalized YOLO format: ['person', 'car', 'bicycle', 'motorcycle']
        0: 0,  # person -> person
        1: 1,  # car -> car
        2: 2,  # bicycle -> bicycle
        3: 3,  # motorcycle -> motorcycle
    }
}


def process_dataset(ds_name, mapping):
    print(f"\n[INFO] Processing {ds_name}...")
    ds_path = BASE_DIR / ds_name
    if not ds_path.exists():
        print(f"[WARN] {ds_name} not found, skipping.")
        return

    for split in ['train', 'valid', 'test']:
        img_dir = ds_path / split / "images"
        lbl_dir = ds_path / split / "labels"
        
        if not img_dir.exists() or not lbl_dir.exists():
            continue
            
        out_img_dir = OUTPUT_DIR / split / "images"
        out_lbl_dir = OUTPUT_DIR / split / "labels"
        out_img_dir.mkdir(parents=True, exist_ok=True)
        out_lbl_dir.mkdir(parents=True, exist_ok=True)
        
        images = [p for p in img_dir.iterdir() if p.suffix.lower() in ['.jpg', '.jpeg', '.png']]
        for img_path in tqdm(images, desc=f"{split}"):
            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            if not lbl_path.exists():
                continue
            
            # Read and remap labels
            new_lines = []
            with open(lbl_path, "r") as f:
                lines = f.readlines()
                for line in lines:
                    parts = line.strip().split()
                    if len(parts) == 5:
                        cls_id = int(parts[0])
                        if cls_id in mapping and mapping[cls_id] != -1:
                            new_cls = mapping[cls_id]
                            new_lines.append(f"{new_cls} {' '.join(parts[1:])}\n")
            
            # Nếu ảnh có label hợp lệ (sau khi filter/remap) thì mới copy
            if new_lines:
                # Tránh trùng tên bằng cách thêm prefix tên dataset
                prefix = ds_name.replace(" ", "")[:5]
                new_img_name = f"{prefix}_{img_path.name}"
                new_lbl_name = f"{prefix}_{lbl_path.name}"
                
                shutil.copy(img_path, out_img_dir / new_img_name)
                with open(out_lbl_dir / new_lbl_name, "w") as f:
                    f.writelines(new_lines)


def main():
    print("Clearing old merged data...")
    if OUTPUT_DIR.exists():
        shutil.rmtree(OUTPUT_DIR)
    
    for ds_name, mapping in DATASETS.items():
        process_dataset(ds_name, mapping)
        
    # Tạo data.yaml cho thư mục merged
    yaml_content = f"""train: train/images
val: valid/images
test: test/images

nc: 4
names: {TARGET_CLASSES}
"""
    with open(OUTPUT_DIR / "data.yaml", "w") as f:
        f.write(yaml_content)
    
    print("\n[SUCCESS] Merged datasets successfully to:", OUTPUT_DIR)

if __name__ == "__main__":
    main()
