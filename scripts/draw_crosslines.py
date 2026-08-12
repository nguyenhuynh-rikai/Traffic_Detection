import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from config import settings
from src.crossline_editor import run_crossline_editor


def main() -> None:
    parser = argparse.ArgumentParser(description="Draw and configure traffic counting crosslines")
    parser.add_argument("--video", default=settings.VIDEO_INPUT, help="Video used as the editor background")
    parser.add_argument("--frame", type=int, default=0, help="Background frame number")
    parser.add_argument("--config", default=settings.CROSSLINE_CONFIG, help="Output JSON config path")
    args = parser.parse_args()
    run_crossline_editor(args.video, args.config, args.frame)


if __name__ == "__main__":
    main()
