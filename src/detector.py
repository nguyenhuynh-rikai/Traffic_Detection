from dataclasses import dataclass
from typing import Optional
import numpy as np
from ultralytics import YOLO

from config.settings import COCO_CLASS_MAP, COCO_FILTER_IDS, CONFIDENCE_THRESHOLD, PER_CLASS_CONFIDENCE, REMAP_TO_CAR
from src.class_names import normalize_class_name


@dataclass
class Detection:
    """
    Standardized detection output.
    
    Đây là interface chung — Phase 2 ByteTrack nhận List[Detection]
    mà không cần biết bên trong dùng YOLO nào.
    """
    bbox: np.ndarray      # [x1, y1, x2, y2] absolute pixels
    confidence: float
    class_id: int
    class_name: str
    bottom_center: tuple  # (x, y) — anchor point cho Phase 2 line crossing
                          # = ((x1+x2)/2, y2) — đáy giữa bbox như ảnh mẫu KH


class Detector:
    """
    YOLO26n inference wrapper.
    
    Output chuẩn hóa thành List[Detection] — interface không đổi
    dù thay model (YOLO26n → YOLO26s → fine-tuned).
    """

    def __init__(
        self,
        model_path: str,
        conf_thresh: float,
        input_size: int,
        class_filter: Optional[list] = None,
    ):
        self.model = YOLO(model_path)
        self.conf_thresh = conf_thresh
        self.input_size = input_size
        # None = không filter (fine-tuned model chỉ có đúng 4 class)
        self.class_filter = class_filter if class_filter is not None else COCO_FILTER_IDS
        # Dùng tên class từ model (chính xác nhất) thay vì COCO_CLASS_MAP
        self.class_names = self.model.names  # dict {0: 'person', 1: 'car', ...}
        canonical_names = {
            class_id: normalize_class_name(class_name)
            for class_id, class_name in self.class_names.items()
        }
        mapping_text = ", ".join(
            f"{class_id}:{self.class_names[class_id]}->{canonical_names[class_id]}"
            for class_id in sorted(canonical_names)
        )
        print(f"[INFO] Model class mapping: {mapping_text}")
        # Per-class confidence map: class_name -> threshold
        self.per_class_conf = PER_CLASS_CONFIDENCE

    def detect(self, frame: np.ndarray) -> list[Detection]:
        """
        Chạy inference trên 1 frame.
        
        Args:
            frame: BGR numpy array từ OpenCV
        Returns:
            List[Detection] — danh sách các detection trong frame
        """
        kwargs = dict(
            imgsz=self.input_size,
            conf=self.conf_thresh,
            verbose=False,
        )
        # Chỉ truyền classes filter khi thực sự cần (COCO pretrained 80 class)
        if self.class_filter is not None:
            kwargs["classes"] = self.class_filter
        results = self.model(frame, **kwargs)
        return self._parse_results(results[0])

    def _parse_results(self, result) -> list[Detection]:
        detections = []
        for box in result.boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            # Dùng model.names trước (chính xác), fallback về COCO_CLASS_MAP
            raw_class_name = self.class_names.get(cls_id) or COCO_CLASS_MAP.get(cls_id, f"cls_{cls_id}")
            class_name = normalize_class_name(raw_class_name)

            # Remap bus/truck → car ở tầng output
            if class_name in REMAP_TO_CAR:
                class_name = "car"
                cls_id = 2  # COCO car id

            # Per-class confidence filter (sau khi remap)
            threshold = self.per_class_conf.get(class_name, self.conf_thresh)
            if conf < threshold:
                continue
            detections.append(Detection(
                bbox=np.array([x1, y1, x2, y2]),
                confidence=conf,
                class_id=cls_id,
                class_name=class_name,
                bottom_center=((x1 + x2) // 2, y2),  # Đáy giữa bbox
            ))
        return detections
