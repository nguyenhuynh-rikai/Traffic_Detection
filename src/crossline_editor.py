from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from src.crossline import (
    Crossline,
    draw_crosslines,
    load_crosslines,
    point_to_segment_distance,
    save_crosslines,
)


WINDOW_NAME = "Crossline Editor"
MAX_PREVIEW_WIDTH = 1280
MAX_PREVIEW_HEIGHT = 760
SELECT_DISTANCE_PX = 14.0
MIN_LINE_LENGTH_PX = 20.0


class CrosslineEditor:
    def __init__(self, frame: np.ndarray, config_path: str | Path):
        self.config_path = Path(config_path)
        self.base_frame = _resize_for_preview(frame)
        self.lines = load_crosslines(self.config_path)
        self.pending_start: tuple[int, int] | None = None
        self.mouse_position: tuple[int, int] | None = None
        self.selected_id = self.lines[-1].line_id if self.lines else None
        self.force_new_line = False
        self.saved = False

    def run(self) -> list[Crossline]:
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(WINDOW_NAME, self._on_mouse)

        while True:
            cv2.imshow(WINDOW_NAME, self._render())
            key = cv2.waitKey(20) & 0xFF
            if key in (ord("s"), 13):
                save_crosslines(self.config_path, self.lines)
                self.saved = True
                break
            if key in (ord("q"), 27):
                break
            if key == ord("f"):
                self._flip_selected()
            elif key in (ord("d"), 8, 127):
                self._delete_selected()
            elif key == ord("n"):
                self.pending_start = None
                self.selected_id = None
                self.force_new_line = True

        cv2.destroyWindow(WINDOW_NAME)
        return self.lines

    def _on_mouse(self, event: int, x: int, y: int, _flags: int, _param) -> None:
        point = (x, y)
        if event == cv2.EVENT_MOUSEMOVE:
            self.mouse_position = point
            return
        if event == cv2.EVENT_RBUTTONDOWN:
            self.pending_start = None
            self.force_new_line = False
            return
        if event != cv2.EVENT_LBUTTONDOWN:
            return

        if self.pending_start is None:
            if not self.force_new_line:
                selected = self._find_line(point)
                if selected is not None:
                    self.selected_id = selected.line_id
                    return
            self.pending_start = point
            self.selected_id = None
            self.force_new_line = False
            return

        if np.hypot(point[0] - self.pending_start[0], point[1] - self.pending_start[1]) < MIN_LINE_LENGTH_PX:
            return

        line_number = self._next_line_number()
        height, width = self.base_frame.shape[:2]
        line = Crossline(
            line_id=f"line_{line_number}",
            name=f"Line {line_number}",
            start=(self.pending_start[0] / (width - 1), self.pending_start[1] / (height - 1)),
            end=(point[0] / (width - 1), point[1] / (height - 1)),
        )
        self.lines.append(line)
        self.selected_id = line.line_id
        self.pending_start = None

    def _find_line(self, point: tuple[int, int]) -> Crossline | None:
        for line in reversed(self.lines):
            start, end = line.pixel_points(self.base_frame.shape)
            if point_to_segment_distance(point, start, end) <= SELECT_DISTANCE_PX:
                return line
        return None

    def _flip_selected(self) -> None:
        for index, line in enumerate(self.lines):
            if line.line_id == self.selected_id:
                self.lines[index] = line.flipped()
                return

    def _delete_selected(self) -> None:
        if self.selected_id is None:
            self.pending_start = None
            return
        self.lines = [line for line in self.lines if line.line_id != self.selected_id]
        self.selected_id = self.lines[-1].line_id if self.lines else None

    def _next_line_number(self) -> int:
        used_ids = {line.line_id for line in self.lines}
        number = 1
        while f"line_{number}" in used_ids:
            number += 1
        return number

    def _render(self) -> np.ndarray:
        canvas = self.base_frame.copy()
        draw_crosslines(canvas, self.lines, selected_id=self.selected_id)

        if self.pending_start is not None:
            cv2.circle(canvas, self.pending_start, 6, (255, 255, 0), -1, cv2.LINE_AA)
            if self.mouse_position is not None:
                cv2.line(canvas, self.pending_start, self.mouse_position, (255, 255, 0), 2, cv2.LINE_AA)

        controls = [
            "Left click: select line or set 2 points",
            "F: flip IN/OUT    D: delete    N: new line",
            "Right click: cancel point    S/Enter: save    Q/Esc: quit",
        ]
        _draw_controls(canvas, controls)
        return canvas


def open_video_frame(video_path: str | Path, frame_number: int = 0) -> np.ndarray:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")
    try:
        if frame_number > 0:
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
        ok, frame = capture.read()
        if not ok:
            raise ValueError(f"Cannot read frame {frame_number} from video: {video_path}")
        return frame
    finally:
        capture.release()


def run_crossline_editor(
    video_path: str | Path,
    config_path: str | Path,
    frame_number: int = 0,
) -> list[Crossline]:
    frame = open_video_frame(video_path, frame_number)
    editor = CrosslineEditor(frame, config_path)
    lines = editor.run()
    if editor.saved:
        print(f"[INFO] Saved {len(lines)} crossline(s) to {config_path}")
    else:
        print("[INFO] Closed without saving")
    return lines


def _resize_for_preview(frame: np.ndarray) -> np.ndarray:
    height, width = frame.shape[:2]
    scale = min(1.0, MAX_PREVIEW_WIDTH / width, MAX_PREVIEW_HEIGHT / height)
    if scale == 1.0:
        return frame.copy()
    return cv2.resize(frame, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA)


def _draw_controls(frame: np.ndarray, lines: list[str]) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.55
    line_height = 24
    box_height = line_height * len(lines) + 12
    overlay = frame.copy()
    cv2.rectangle(overlay, (8, 8), (600, 8 + box_height), (15, 15, 15), -1)
    cv2.addWeighted(overlay, 0.78, frame, 0.22, 0, frame)
    for index, text in enumerate(lines):
        y = 30 + index * line_height
        cv2.putText(frame, text, (18, y), font, font_scale, (240, 240, 240), 1, cv2.LINE_AA)
