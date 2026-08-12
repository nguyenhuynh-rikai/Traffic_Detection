import cv2
import numpy as np
from collections import defaultdict, deque
from typing import TYPE_CHECKING
from config.settings import (
    CLASS_COLORS, CLASS_DISPLAY_NAMES,
    SHOW_BOTTOM_CENTER_MARKER,
    SHOW_CROSSLINES,
    SHOW_COUNT_PANEL,
    BBOX_THICKNESS, FONT_SCALE, FONT_THICKNESS,
)
from src.crossline import Crossline, draw_crosslines
from src.class_names import normalize_class_name

if TYPE_CHECKING:
    from src.detector import Detection


# ─── Trail config ───────────────────────────────────────────────────────────────
TRAIL_MAX_LEN  = 40    # Số frame giữ lại lịch sử (= ~2-3 giây ở 15fps)
TRAIL_MATCH_PX = 80    # Khoảng cách pixel tối đa để match detection giữa 2 frame
TRAIL_THICKNESS = 2


class Visualizer:
    """
    Vẽ bbox + label + confidence + trajectory trail + FPS.

    Trail là đường quỹ đạo di chuyển của từng object:
    - Phase 1: dùng nearest-neighbor matching giữa frame liên tiếp (không cần tracker)
    - Phase 2: thay bằng track_id từ ByteTrack → chính xác hơn, không nhảy trail
    """

    def __init__(self, crosslines: list[Crossline] | None = None):
        self._trails: dict[int, deque] = {}
        self._trail_colors: dict[int, tuple] = {}
        self._trail_classes: dict[int, str] = {}  # trail_id → class_name
        self._next_id = 0
        self._prev_points: dict[int, tuple] = {}  # id → (cx, y2)
        self._crosslines = crosslines or []

    def draw(
        self,
        frame: np.ndarray,
        detections: list["Detection"],
        fps: float,
        counts: dict[str, dict[str, int]] | None = None,
    ) -> np.ndarray:
        h, w = frame.shape[:2]
        frame = frame.copy()

        if SHOW_CROSSLINES:
            draw_crosslines(frame, self._crosslines)

        # ── Match detections với trails hiện có (nearest neighbor) ──────────────
        current_points = {
            i: (
                (int(d.bbox[0]) + int(d.bbox[2])) // 2,  # cx
                int(d.bbox[3]),                            # y2
                normalize_class_name(d.class_name),        # cần để match đúng class
            )
            for i, d in enumerate(detections)
        }
        matched_ids: dict[int, int] = {}   # det_idx → trail_id
        used_trail_ids: set[int] = set()

        for det_idx, (cx, y2, cls_name) in current_points.items():
            best_id, best_dist = None, TRAIL_MATCH_PX
            for trail_id, prev_pt in self._prev_points.items():
                if trail_id in used_trail_ids:
                    continue
                # Chỉ match cùng class — tránh trail nhảy giữa xe khác loại
                if self._trail_classes.get(trail_id) != cls_name:
                    continue
                dist = np.hypot(cx - prev_pt[0], y2 - prev_pt[1])
                if dist < best_dist:
                    best_dist = dist
                    best_id = trail_id
            if best_id is not None:
                matched_ids[det_idx] = best_id
                used_trail_ids.add(best_id)
            else:
                # Detection mới chưa có trail → tạo trail mới
                new_id = self._next_id
                self._next_id += 1
                matched_ids[det_idx] = new_id
                self._trails[new_id] = deque(maxlen=TRAIL_MAX_LEN)
                canonical_name = normalize_class_name(detections[det_idx].class_name)
                color = CLASS_COLORS.get(canonical_name, (255, 255, 255))
                self._trail_colors[new_id] = color
                self._trail_classes[new_id] = cls_name

        # Xóa trail của object không còn trong frame (timeout)
        active_trail_ids = set(matched_ids.values())
        for old_id in list(self._trails.keys()):
            if old_id not in active_trail_ids:
                del self._trails[old_id]
                self._trail_colors.pop(old_id, None)
                self._trail_classes.pop(old_id, None)

        # ── Cập nhật trail points & vẽ ─────────────────────────────────────────
        new_prev_points: dict[int, tuple] = {}

        for det_idx, det in enumerate(detections):
            trail_id = matched_ids[det_idx]
            canonical_name = normalize_class_name(det.class_name)
            color = CLASS_COLORS.get(canonical_name, (255, 255, 255))
            x1, y1, x2, y2 = int(det.bbox[0]), int(det.bbox[1]), int(det.bbox[2]), int(det.bbox[3])
            cx = (x1 + x2) // 2

            # Thêm điểm hiện tại vào trail
            self._trails[trail_id].append((cx, y2))
            new_prev_points[trail_id] = (cx, y2)

            # 1. Bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, BBOX_THICKNESS)

            # 2. Label + confidence
            display_name = CLASS_DISPLAY_NAMES.get(canonical_name, canonical_name)
            label = f"{display_name} {det.confidence:.2f}"
            (lw, lh), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, FONT_SCALE, FONT_THICKNESS
            )
            label_y_top = max(0, y1 - lh - baseline - 4)
            label_y_bot = max(lh + baseline + 4, y1)
            cv2.rectangle(frame, (x1, label_y_top), (x1 + lw, label_y_bot), color, -1)
            cv2.putText(
                frame, label, (x1, label_y_bot - baseline - 2),
                cv2.FONT_HERSHEY_SIMPLEX, FONT_SCALE, (0, 0, 0), FONT_THICKNESS
            )

            # 3. Trajectory trail — "sợi chỉ" theo dấu lịch sử di chuyển
            if SHOW_BOTTOM_CENTER_MARKER:
                pts = list(self._trails[trail_id])
                if len(pts) >= 2:
                    for i in range(1, len(pts)):
                        # Độ mờ dần về phía đuôi trail (alpha giảm dần)
                        alpha = i / len(pts)
                        faded = tuple(int(c * alpha) for c in color)
                        cv2.line(frame, pts[i - 1], pts[i], faded, thickness=TRAIL_THICKNESS)

                # Tick tại bottom_center hiện tại (điểm neo Phase 2)
                cv2.circle(frame, (cx, y2), 3, color, -1)

        self._prev_points = new_prev_points

        if SHOW_COUNT_PANEL:
            self._draw_count_panel(frame, fps, counts or {})
        else:
            cv2.putText(
                frame, f"FPS: {fps:.1f}",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (0, 255, 0), 2,
            )

        return frame

    @staticmethod
    def _draw_count_panel(
        frame: np.ndarray,
        fps: float,
        counts: dict[str, dict[str, int]],
    ) -> None:
        rows = [
            ("FPS", f"{fps:.1f}", (0, 255, 0)),
            ("Person In/Out", _format_counts(counts, "person"), CLASS_COLORS["person"]),
            ("Bicycle In/Out", _format_counts(counts, "bicycle"), CLASS_COLORS["bicycle"]),
            ("Bike In/Out", _format_counts(counts, "motorcycle"), CLASS_COLORS["motorcycle"]),
            ("Car In/Out", _format_counts(counts, "car"), CLASS_COLORS["car"]),
        ]
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.58
        thickness = 1
        line_height = 25
        panel_width = min(300, frame.shape[1] - 16)
        panel_height = 14 + line_height * len(rows)

        overlay = frame.copy()
        cv2.rectangle(overlay, (8, 8), (8 + panel_width, 8 + panel_height), (10, 10, 10), -1)
        cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)
        cv2.rectangle(frame, (8, 8), (8 + panel_width, 8 + panel_height), (220, 220, 220), 1)

        for index, (label, value, color) in enumerate(rows):
            y = 31 + index * line_height
            text = f"{label}: {value}"
            cv2.putText(frame, text, (17, y), font, scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
            cv2.putText(frame, text, (17, y), font, scale, color, thickness, cv2.LINE_AA)


def _format_counts(counts: dict[str, dict[str, int]], class_name: str) -> str:
    class_counts = counts.get(class_name, {})
    return f"{class_counts.get('in', 0)}/{class_counts.get('out', 0)}"
