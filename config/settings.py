import os

# ─── Class Mapping ─────────────────────────────────────────────────────────────
# COCO pretrained class IDs (80 classes). Chỉ giữ 6 class có liên quan giao thông.
# Bus (5) và truck (7) được detect riêng rồi remap → "car" ở tầng output.
COCO_CLASS_MAP = {
    0:  "person",
    1:  "bicycle",
    2:  "car",
    3:  "motorcycle",
    5:  "bus",    # → sẽ được remap thành "car"
    7:  "truck",  # → sẽ được remap thành "car"
}

# Detect 6 class này từ COCO pretrained (80 classes)
COCO_FILTER_IDS = [0, 1, 2, 3, 5, 7]

# Remap bus/truck → car ở output (gộp vào "car" khi hiển thị)
REMAP_TO_CAR = {"bus", "truck"}

# ─── Model ─────────────────────────────────────────────────────────────
MODEL_PATH = "C:/Nguyen/Traffic_Detecion/model/yolo26n_visdrone_v2.pt"   # COCO pretrained — detect tốt hơn fine-tuned hiện tại
INPUT_SIZE = 640            # imgsz: 416=nhanh/yếu, 640=cân bằng, 960=chậm/tốt nhất
IOU_THRESHOLD = 0.45        # NMS IoU threshold

# --- Confidence threshold ---
# Global: dùng cho tất cả class nếu không có per-class override
CONFIDENCE_THRESHOLD = 0.20

# Per-class override: set None để dùng CONFIDENCE_THRESHOLD
# - person: 0.15 vì hay bỏ sót người đi bộ (model yếu class này)
# - car: 0.25 để lọc false positive
PER_CLASS_CONFIDENCE = {
    "person":     0.15,   # Thấp hơn → detect được người đi bộ xa hơn
    "bicycle":    0.20,
    "motorcycle": 0.20,
    "car":        0.25,   # Cao hơn → giảm false positive xe
}

# --- FPS và hiệu suất (CPU-only) ---
# FRAME_SKIP=1: detect mọi frame (chậm nhất)
# FRAME_SKIP=2: detect 1 frame, hiển thị 2 frame (FPS tăng ~80%)
# FRAME_SKIP=3: detect 1 frame, hiển thị 3 frame (FPS tăng ~160%)
FRAME_SKIP = 3            # Chạy tốt trên CPU không có GPU

# ─── Visualization ─────────────────────────────────────────────────────────────
# Màu BGR (OpenCV convention) — khớp với ảnh mẫu khách hàng
CLASS_COLORS = {
    "person":     (255, 255, 0),   # Cyan   (BGR: B=255, G=255, R=0)
    "bicycle":    (0,   255, 255), # Yellow (BGR: B=0,   G=255, R=255)
    "motorcycle": (0,   255, 0),   # Green  (BGR: B=0,   G=255, R=0)
    "car":        (0,   0,   255), # Red    (BGR: B=0,   G=0,   R=255)
}
# UI label: hiển thị "bike" thay "motorcycle" nếu muốn
CLASS_DISPLAY_NAMES = {
    "person":     "person",
    "bicycle":    "bicycle",
    "motorcycle": "bike",   # Đổi thành "bike" nếu khách hàng yêu cầu
    "car":        "car",
}
SHOW_BOTTOM_CENTER_MARKER = True  # Cross marker tại đáy bbox → Phase 2 line crossing
BBOX_THICKNESS = 2
FONT_SCALE = 0.6
FONT_THICKNESS = 2

# Crossline editor/output. Coordinates are normalized, so one config works at
# the preview and original video resolutions.
CROSSLINE_CONFIG = r"C:\Nguyen\Traffic_Detecion\config\crosslines.json"
SHOW_CROSSLINES = True
SHOW_COUNT_PANEL = True

# Temporary detection association for the crossline PoC. ByteTrack will replace
# this matcher when Phase 2 tracking is integrated.
COUNTER_MAX_MATCH_DISTANCE_PX = 120
COUNTER_MAX_MISSED_UPDATES = 5
COUNTER_LINE_DEADBAND_PX = 4
COUNTER_MINIMUM_MOTION_PX = 3

# ─── Video I/O ─────────────────────────────────────────────────────────────────
VIDEO_INPUT  = r"C:\Nguyen\Traffic_Detecion\data\test\YTDown.com_YouTube_4K-camera-example-for-Traffic-Monitoring_Media_cJatWBDNabE_001_720p.mp4"
VIDEO_OUTPUT = r"C:\Nguyen\Traffic_Detecion\outputs\result2.mp4"
SAVE_OUTPUT  = True    # False = chỉ hiển thị, không lưu
SHOW_WINDOW  = True    # False = headless mode (production)

# ─── Screenshot ────────────────────────────────────────────────────────────────
SCREENSHOT_INTERVAL_SEC = 10  # Chụp ảnh mỗi 10 giây (video time). Đặt = 0 để tắt.
SCREENSHOT_DIR = r"C:\Nguyen\Traffic_Detecion\outputs\screenshots"
