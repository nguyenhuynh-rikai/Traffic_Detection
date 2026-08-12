from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import cv2
import numpy as np


Point = tuple[float, float]


@dataclass
class Crossline:
    """A directed boundary separating the OUT and IN sides of a frame."""

    line_id: str
    name: str
    start: Point
    end: Point
    in_side: int = 1
    enabled: bool = True

    def __post_init__(self) -> None:
        self.start = _validate_point(self.start, "start")
        self.end = _validate_point(self.end, "end")
        if self.start == self.end:
            raise ValueError("Crossline start and end points must be different")
        if self.in_side not in (-1, 1):
            raise ValueError("in_side must be either -1 or 1")

    def flipped(self) -> "Crossline":
        return Crossline(
            line_id=self.line_id,
            name=self.name,
            start=self.start,
            end=self.end,
            in_side=-self.in_side,
            enabled=self.enabled,
        )

    def pixel_points(self, frame_shape: Sequence[int]) -> tuple[tuple[int, int], tuple[int, int]]:
        height, width = int(frame_shape[0]), int(frame_shape[1])
        start = (round(self.start[0] * (width - 1)), round(self.start[1] * (height - 1)))
        end = (round(self.end[0] * (width - 1)), round(self.end[1] * (height - 1)))
        return start, end

    def signed_distance_to_in(self, point: tuple[int, int], frame_shape: Sequence[int]) -> float:
        """Return signed pixel distance: positive is IN, negative is OUT."""

        start, end = self.pixel_points(frame_shape)
        dx = end[0] - start[0]
        dy = end[1] - start[1]
        length = math.hypot(dx, dy)
        if length == 0:
            return 0.0
        cross = dx * (point[1] - start[1]) - dy * (point[0] - start[0])
        return self.in_side * cross / length

    def region(
        self,
        point: tuple[int, int],
        frame_shape: Sequence[int],
        threshold_px: float = 2.0,
    ) -> int:
        """Return 1 for IN, -1 for OUT, and 0 inside the line deadband."""

        distance = self.signed_distance_to_in(point, frame_shape)
        if distance > threshold_px:
            return 1
        if distance < -threshold_px:
            return -1
        return 0

    def to_dict(self) -> dict:
        return {
            "id": self.line_id,
            "name": self.name,
            "start": list(self.start),
            "end": list(self.end),
            "in_side": self.in_side,
            "enabled": self.enabled,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Crossline":
        return cls(
            line_id=str(data["id"]),
            name=str(data.get("name", data["id"])),
            start=tuple(data["start"]),
            end=tuple(data["end"]),
            in_side=int(data.get("in_side", 1)),
            enabled=bool(data.get("enabled", True)),
        )


def load_crosslines(path: str | Path) -> list[Crossline]:
    config_path = Path(path)
    if not config_path.exists():
        return []

    with config_path.open("r", encoding="utf-8") as config_file:
        payload = json.load(config_file)

    if int(payload.get("version", 1)) != 1:
        raise ValueError(f"Unsupported crossline config version: {payload.get('version')}")
    return [Crossline.from_dict(item) for item in payload.get("lines", [])]


def save_crosslines(path: str | Path, crosslines: Iterable[Crossline]) -> None:
    config_path = Path(path)
    config_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": 1,
        "lines": [line.to_dict() for line in crosslines],
    }
    with config_path.open("w", encoding="utf-8") as config_file:
        json.dump(payload, config_file, indent=2, ensure_ascii=True)
        config_file.write("\n")


def draw_crosslines(
    frame: np.ndarray,
    crosslines: Iterable[Crossline],
    selected_id: str | None = None,
) -> np.ndarray:
    for line in crosslines:
        if not line.enabled:
            continue
        start, end = line.pixel_points(frame.shape)
        selected = line.line_id == selected_id
        color = (0, 255, 255) if selected else (0, 165, 255)
        thickness = 3 if selected else 2

        cv2.line(frame, start, end, color, thickness, cv2.LINE_AA)
        cv2.circle(frame, start, 5, color, -1, cv2.LINE_AA)
        cv2.circle(frame, end, 5, color, -1, cv2.LINE_AA)

        midpoint = ((start[0] + end[0]) / 2.0, (start[1] + end[1]) / 2.0)
        dx = end[0] - start[0]
        dy = end[1] - start[1]
        length = max(math.hypot(dx, dy), 1.0)
        normal = (-dy / length * line.in_side, dx / length * line.in_side)
        arrow_half_length = min(42.0, max(24.0, length * 0.12))
        tail = (
            round(midpoint[0] - normal[0] * arrow_half_length),
            round(midpoint[1] - normal[1] * arrow_half_length),
        )
        head = (
            round(midpoint[0] + normal[0] * arrow_half_length),
            round(midpoint[1] + normal[1] * arrow_half_length),
        )
        cv2.arrowedLine(frame, tail, head, (0, 255, 0), 3, cv2.LINE_AA, tipLength=0.28)

        _draw_label(frame, "OUT", tail, (30, 30, 220))
        _draw_label(frame, "IN", head, (0, 150, 0))
        _draw_label(frame, line.name, (start[0] + 8, start[1] - 8), color)

    return frame


def point_to_segment_distance(
    point: tuple[int, int],
    start: tuple[int, int],
    end: tuple[int, int],
) -> float:
    px, py = point
    x1, y1 = start
    x2, y2 = end
    dx = x2 - x1
    dy = y2 - y1
    length_squared = dx * dx + dy * dy
    if length_squared == 0:
        return math.hypot(px - x1, py - y1)
    t = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / length_squared))
    nearest_x = x1 + t * dx
    nearest_y = y1 + t * dy
    return math.hypot(px - nearest_x, py - nearest_y)


def segments_intersect(
    first_start: tuple[int, int],
    first_end: tuple[int, int],
    second_start: tuple[int, int],
    second_end: tuple[int, int],
) -> bool:
    """Return True when two closed line segments intersect."""

    def orientation(a: tuple[int, int], b: tuple[int, int], c: tuple[int, int]) -> int:
        value = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        if value > 0:
            return 1
        if value < 0:
            return -1
        return 0

    def on_segment(a: tuple[int, int], b: tuple[int, int], point: tuple[int, int]) -> bool:
        return (
            min(a[0], b[0]) <= point[0] <= max(a[0], b[0])
            and min(a[1], b[1]) <= point[1] <= max(a[1], b[1])
        )

    o1 = orientation(first_start, first_end, second_start)
    o2 = orientation(first_start, first_end, second_end)
    o3 = orientation(second_start, second_end, first_start)
    o4 = orientation(second_start, second_end, first_end)

    if o1 != o2 and o3 != o4:
        return True
    if o1 == 0 and on_segment(first_start, first_end, second_start):
        return True
    if o2 == 0 and on_segment(first_start, first_end, second_end):
        return True
    if o3 == 0 and on_segment(second_start, second_end, first_start):
        return True
    if o4 == 0 and on_segment(second_start, second_end, first_end):
        return True
    return False


def _validate_point(point: Sequence[float], field_name: str) -> Point:
    if len(point) != 2:
        raise ValueError(f"{field_name} must contain exactly two coordinates")
    x, y = float(point[0]), float(point[1])
    if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
        raise ValueError(f"{field_name} coordinates must be normalized to [0, 1]")
    return x, y


def _draw_label(
    frame: np.ndarray,
    text: str,
    origin: tuple[int, int],
    color: tuple[int, int, int],
) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.5
    thickness = 1
    (width, height), baseline = cv2.getTextSize(text, font, scale, thickness)
    x = max(0, min(origin[0], frame.shape[1] - width - 6))
    y = max(height + 5, min(origin[1], frame.shape[0] - baseline - 4))
    cv2.rectangle(frame, (x - 3, y - height - 3), (x + width + 3, y + baseline + 2), color, -1)
    cv2.putText(frame, text, (x, y), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)
