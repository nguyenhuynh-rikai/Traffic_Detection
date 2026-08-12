"""Sample traceable evaluation frames from one or more videos."""

from __future__ import annotations

import argparse
import csv
import hashlib
import re
from pathlib import Path

import cv2


MANIFEST_FIELDS = [
    "sample_id",
    "split",
    "source_id",
    "source_video",
    "frame_index",
    "timestamp_sec",
    "image_path",
    "width",
    "height",
    "sha256",
    "annotation_status",
    "contains_person",
    "contains_bicycle",
    "contains_motorcycle",
    "contains_car",
    "contains_rider",
    "difficulty",
    "notes",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", nargs="+", required=True, type=Path)
    parser.add_argument("--output-root", type=Path, default=Path("data/evaluation"))
    parser.add_argument("--split", choices=("dev", "holdout"), required=True)
    parser.add_argument("--sample-count", type=int, default=30)
    parser.add_argument("--start-sec", type=float, default=0.0)
    parser.add_argument("--end-sec", type=float)
    parser.add_argument(
        "--source-id",
        help="Custom source ID; allowed only when exactly one input video is provided.",
    )
    return parser.parse_args()


def clean_source_id(path: Path) -> str:
    value = re.sub(r"[^a-zA-Z0-9_-]+", "_", path.stem).strip("_").lower()
    return value or "video"


def evenly_spaced_indices(start: int, end: int, count: int) -> list[int]:
    if count <= 0:
        raise ValueError("sample-count must be greater than zero")
    if end < start:
        raise ValueError("end time must be greater than start time")
    if count == 1 or start == end:
        return [start]
    indices = {
        round(start + index * (end - start) / (count - 1))
        for index in range(count)
    }
    return sorted(indices)


def load_manifest(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_manifest(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_source(
    existing_rows: list[dict[str, str]], source_id: str, source_video: str, split: str
) -> None:
    for row in existing_rows:
        if row["source_id"] != source_id:
            continue
        if row["source_video"] != source_video:
            raise ValueError(f"source_id '{source_id}' already refers to another video")
        if row["split"] != split:
            raise ValueError(
                f"source_id '{source_id}' already belongs to split '{row['split']}'"
            )


def sample_video(
    video_path: Path,
    source_id: str,
    output_root: Path,
    split: str,
    sample_count: int,
    start_sec: float,
    end_sec: float | None,
) -> list[dict[str, str]]:
    video_path = video_path.resolve()
    if not video_path.exists():
        raise FileNotFoundError(video_path)

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    fps = capture.get(cv2.CAP_PROP_FPS)
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if fps <= 0 or frame_count <= 0:
        capture.release()
        raise RuntimeError(f"Invalid video metadata: {video_path}")

    start_frame = max(0, round(start_sec * fps))
    requested_end = frame_count - 1 if end_sec is None else round(end_sec * fps)
    end_frame = min(frame_count - 1, requested_end)
    frame_indices = evenly_spaced_indices(start_frame, end_frame, sample_count)

    frame_dir = output_root / "frames" / split / source_id
    frame_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, str]] = []

    for frame_index in frame_indices:
        capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ok, frame = capture.read()
        if not ok:
            capture.release()
            raise RuntimeError(f"Cannot read frame {frame_index} from {video_path}")

        sample_id = f"{source_id}_f{frame_index:06d}"
        image_path = frame_dir / f"{sample_id}.jpg"
        if not cv2.imwrite(str(image_path), frame, [cv2.IMWRITE_JPEG_QUALITY, 95]):
            capture.release()
            raise RuntimeError(f"Cannot write image: {image_path}")

        height, width = frame.shape[:2]
        rows.append(
            {
                "sample_id": sample_id,
                "split": split,
                "source_id": source_id,
                "source_video": str(video_path),
                "frame_index": str(frame_index),
                "timestamp_sec": f"{frame_index / fps:.3f}",
                "image_path": image_path.relative_to(output_root).as_posix(),
                "width": str(width),
                "height": str(height),
                "sha256": file_sha256(image_path),
                "annotation_status": "pending",
                "contains_person": "",
                "contains_bicycle": "",
                "contains_motorcycle": "",
                "contains_car": "",
                "contains_rider": "",
                "difficulty": "",
                "notes": "",
            }
        )

    capture.release()
    return rows


def main() -> None:
    args = parse_args()
    if args.source_id and len(args.input) != 1:
        raise ValueError("--source-id can only be used with one input video")

    output_root = args.output_root.resolve()
    manifest_path = output_root / "manifest.csv"
    existing_rows = load_manifest(manifest_path)
    rows_by_id = {row["sample_id"]: row for row in existing_rows}

    added = 0
    for video_path in args.input:
        source_id = args.source_id or clean_source_id(video_path)
        source_video = str(video_path.resolve())
        validate_source(existing_rows, source_id, source_video, args.split)
        sampled_rows = sample_video(
            video_path=video_path,
            source_id=source_id,
            output_root=output_root,
            split=args.split,
            sample_count=args.sample_count,
            start_sec=args.start_sec,
            end_sec=args.end_sec,
        )
        for row in sampled_rows:
            rows_by_id[row["sample_id"]] = row
        added += len(sampled_rows)
        print(f"Sampled {len(sampled_rows)} frames from {video_path} as {source_id}")

    final_rows = sorted(
        rows_by_id.values(),
        key=lambda row: (row["split"], row["source_id"], int(row["frame_index"])),
    )
    write_manifest(manifest_path, final_rows)
    print(f"Manifest: {manifest_path}")
    print(f"Rows written: {len(final_rows)} ({added} sampled this run)")


if __name__ == "__main__":
    main()
