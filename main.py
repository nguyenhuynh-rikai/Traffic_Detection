import argparse
import os
import sys
sys.path.insert(0, os.path.dirname(__file__))

from config import settings
from src.crossline_editor import run_crossline_editor


def main():
    parser = argparse.ArgumentParser(description="Realtime traffic detection")
    parser.add_argument(
        "--draw-crosslines",
        action="store_true",
        help="Open the crossline editor instead of running detection",
    )
    parser.add_argument("--frame", type=int, default=0, help="Video frame used by the crossline editor")
    args = parser.parse_args()

    if args.draw_crosslines:
        run_crossline_editor(settings.VIDEO_INPUT, settings.CROSSLINE_CONFIG, args.frame)
        return

    # Keep the lightweight crossline editor usable without loading the YOLO stack.
    from src.pipeline import DetectionPipeline

    pipeline = DetectionPipeline()
    pipeline.run()


if __name__ == "__main__":
    main()
