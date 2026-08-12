import time
import os
import cv2
from config import settings
from config.settings import FRAME_SKIP
from src.video_reader import VideoReader
from src.detector import Detector
from src.visualizer import Visualizer
from src.crossline import load_crosslines
from src.counter import DetectionCrosslineCounter


class DetectionPipeline:
    """
    Orchestrator: reader → detector → visualizer → output
    
    Phase 2 chỉ cần thêm 2 dòng giữa detector và visualizer:
        tracked  = self.tracker.update(detections)   # ByteTrack
        counts   = self.counter.update(tracked)      # LineCounter
    Không đổi gì ở reader hay visualizer.
    """

    def __init__(self):
        self.reader = VideoReader(settings.VIDEO_INPUT)
        # Prefix screenshot bằng tên video — tránh trộn lẫn nhiều lần chạy khác video
        import pathlib
        self._video_stem = pathlib.Path(settings.VIDEO_INPUT).stem[:30]  # tối đa 30 ký tự
        self.detector = Detector(
            model_path=settings.MODEL_PATH,
            conf_thresh=settings.CONFIDENCE_THRESHOLD,
            input_size=settings.INPUT_SIZE,
            class_filter=settings.COCO_FILTER_IDS,
        )
        self.crosslines = load_crosslines(settings.CROSSLINE_CONFIG)
        self.counter = DetectionCrosslineCounter(
            self.crosslines,
            max_match_distance_px=settings.COUNTER_MAX_MATCH_DISTANCE_PX,
            max_missed_updates=settings.COUNTER_MAX_MISSED_UPDATES,
            deadband_px=settings.COUNTER_LINE_DEADBAND_PX,
            minimum_motion_px=settings.COUNTER_MINIMUM_MOTION_PX,
        )
        self.visualizer = Visualizer(self.crosslines)

        # Placeholder Phase 2 (chưa implement):
        # self.tracker = ByteTrackWrapper(...)
        # self.counter = LineCounter(...)

        # Video writer
        self._writer = None
        if settings.SAVE_OUTPUT:
            os.makedirs(os.path.dirname(settings.VIDEO_OUTPUT), exist_ok=True)
            w, h = self.reader.resolution
            self._writer = cv2.VideoWriter(
                settings.VIDEO_OUTPUT,
                cv2.VideoWriter_fourcc(*"mp4v"),
                self.reader.fps,
                (w, h),
            )

        # Thư mục chứa screenshot
        if settings.SCREENSHOT_INTERVAL_SEC > 0:
            os.makedirs(settings.SCREENSHOT_DIR, exist_ok=True)

    def run(self):
        print(f"[INFO] Video: {settings.VIDEO_INPUT}")
        print(f"[INFO] Resolution: {self.reader.resolution}, FPS: {self.reader.fps:.1f}")
        print(f"[INFO] Model: {settings.MODEL_PATH}, imgsz={settings.INPUT_SIZE}")
        print(f"[INFO] Crosslines: {len(self.crosslines)} ({settings.CROSSLINE_CONFIG})")
        print("[INFO] Nhấn 'q' để thoát (nếu có cửa sổ)")

        fps_smooth = 0.0  # exponential smoothing
        ALPHA = 0.1        # smoothing factor: 0.1 = responsive; 0.02 = stable display
        fps_history = []
        frame_count = 0
        last_detections = []   # cache để reuse khi skip frame

        skip = max(1, FRAME_SKIP)  # đảm bảo >= 1
        
        screenshot_interval = 0
        if settings.SCREENSHOT_INTERVAL_SEC > 0:
            screenshot_interval = int(self.reader.fps * settings.SCREENSHOT_INTERVAL_SEC)
            print(f"[INFO] Tự động chụp screenshot mỗi {settings.SCREENSHOT_INTERVAL_SEC}s ({screenshot_interval} frames)")

        try:
            for frame in self.reader:
                # ── Step 1: Detect (chỉ chạy inference mỗi `skip` frames) ────────
                t0 = time.perf_counter()
                is_inference_frame = (frame_count % skip == 0)
                if is_inference_frame:
                    last_detections = self.detector.detect(frame)
                    crossing_events = self.counter.update(
                        last_detections,
                        frame.shape,
                        frame_count,
                    )
                    for event in crossing_events:
                        print(
                            f"[COUNT] frame={event.frame_number} line={event.line_id} "
                            f"class={event.class_name} direction={event.direction.upper()}"
                        )
                    cycle_ms = (time.perf_counter() - t0) * 1000
                    # FPS = 1 inference cycle / total cycle time
                    raw_fps = (1000.0 / cycle_ms) if cycle_ms > 0 else 0.0
                    fps_smooth = ALPHA * raw_fps + (1 - ALPHA) * fps_smooth
                    fps_history.append(raw_fps)
                detections = last_detections

                # ── Step 2: Track (Phase 2) ──────────────────────────────
                # tracked = self.tracker.update(detections)

                # ── Step 3: Count (Phase 2) ──────────────────────────────
                # counts = self.counter.update(tracked)

                # ── Step 4: Visualize + Output (chỉ trên inference frame) ────────
                # Skip display/write trên frame giữa — giải phóng CPU cho YOLO
                if is_inference_frame:
                    annotated = self.visualizer.draw(
                        frame,
                        detections,
                        fps_smooth,
                        counts=self.counter.counts,
                    )

                    if settings.SHOW_WINDOW:
                        cv2.imshow("Traffic Detection", annotated)
                        if cv2.waitKey(1) & 0xFF == ord("q"):
                            break

                    if self._writer:
                        self._writer.write(annotated)

                    # ── Step 5: Screenshot (Optional) ─────────────────────────
                    if screenshot_interval > 0 and frame_count % screenshot_interval == 0:
                        shot_path = os.path.join(
                            settings.SCREENSHOT_DIR,
                            f"{self._video_stem}_f{frame_count:06d}.jpg"
                        )
                        cv2.imwrite(shot_path, annotated)
                else:
                    # Frame skip: chỉ check phím 'q', không render/write
                    if settings.SHOW_WINDOW and cv2.waitKey(1) & 0xFF == ord("q"):
                        break

                frame_count += 1

        finally:
            self.reader.release()
            if self._writer:
                self._writer.release()
            cv2.destroyAllWindows()

            if fps_history:
                # Cắt bỏ 5 frame đầu tiên do warmup model (GPU/CPU cache)
                valid_fps = fps_history[5:] if len(fps_history) > 10 else fps_history
                avg_fps = sum(valid_fps) / len(valid_fps)
                print(f"\n[RESULT] Avg FPS: {avg_fps:.1f} | "
                      f"Min: {min(valid_fps):.1f} | "
                      f"Max: {max(valid_fps):.1f}")
                print(f"[RESULT] Total frames: {len(fps_history)}")
