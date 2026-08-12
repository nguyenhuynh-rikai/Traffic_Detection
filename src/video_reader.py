import cv2
from typing import Generator
import numpy as np


class VideoReader:
    """
    Abstract video input — hỗ trợ file path và RTSP URL.
    
    Dùng __iter__ pattern để:
    - Stream từng frame, không load hết vào RAM
    - Phase 2: dễ thay bằng RTSP reader có buffer + reconnect logic
    """

    def __init__(self, source: str):
        """
        Args:
            source: Đường dẫn file video (.mp4, .avi...) hoặc rtsp://...
        """
        self.source = source
        self.cap = cv2.VideoCapture(source)
        if not self.cap.isOpened():
            raise FileNotFoundError(f"Không mở được video: {source}")

    @property
    def fps(self) -> float:
        return self.cap.get(cv2.CAP_PROP_FPS)

    @property
    def resolution(self) -> tuple[int, int]:
        w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        return w, h

    @property
    def total_frames(self) -> int:
        return int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))

    def __iter__(self) -> Generator[np.ndarray, None, None]:
        while self.cap.isOpened():
            ret, frame = self.cap.read()
            if not ret:
                break
            yield frame

    def release(self):
        self.cap.release()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.release()
