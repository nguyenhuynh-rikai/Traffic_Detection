import os
from huggingface_hub import snapshot_download
import subprocess

# Lấy token từ môi trường hoặc nhập vào (ví dụ: os.getenv("HF_TOKEN"))
HF_TOKEN = os.getenv("HF_TOKEN", "YOUR_HF_TOKEN_HERE") 

if HF_TOKEN == "YOUR_HF_TOKEN_HERE" or not HF_TOKEN:
    print("LOI: Vui long dat bien moi truong HF_TOKEN hoac nhap token HuggingFace cua ban.")
    exit(1)

print("Bat dau tai BMD-45 subset (Batch 01)...")
snapshot_download(
    repo_id="iisc-aim/BMD-45",
    repo_type="dataset",
    local_dir=r"C:/Nguyen/Traffic_Detecion/data/bmd45_subset",
    allow_patterns=[
        "BMD-45-Train/images_000/*",          # Chỉ lấy 1 folder ảnh (~5K ảnh)
        "BMD-45-Train/_annotations.coco.json",# File COCO JSON chứa toàn bộ label
    ],
    # ⚠️ Rất quan trọng: KHÔNG xóa allow_patterns, nếu không sẽ tải toàn bộ 153GB
    token=HF_TOKEN,
)

print("\nTai xong! Kiem tra dung luong thu muc:")
try:
    result = subprocess.run(
        ["powershell", "-Command",
         r"[math]::Round((Get-ChildItem 'C:/Nguyen/Traffic_Detecion/data/bmd45_subset' -Recurse | Measure-Object -Property Length -Sum).Sum / 1MB, 2)"],
        capture_output=True, text=True
    )
    print(f"Dung luong: {result.stdout.strip()} MB")
except Exception as e:
    print("Không thể tính dung lượng tự động, nhưng tải đã hoàn tất.")
