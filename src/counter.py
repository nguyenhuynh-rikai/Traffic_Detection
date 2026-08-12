from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Iterable, Sequence

import numpy as np

from src.crossline import Crossline, segments_intersect
from src.class_names import PROJECT_CLASS_NAMES, normalize_class_name


COUNT_CLASSES = PROJECT_CLASS_NAMES


@dataclass(frozen=True)
class CrossingEvent:
    frame_number: int
    line_id: str
    temporary_track_id: int
    class_name: str
    direction: str


@dataclass
class _TemporaryTrack:
    track_id: int
    class_name: str
    point: tuple[int, int]
    bbox: np.ndarray
    last_update: int
    velocity: tuple[float, float] = (0.0, 0.0)
    stable_regions: dict[str, int] = field(default_factory=dict)
    stable_points: dict[str, tuple[int, int]] = field(default_factory=dict)
    counted_directions: set[tuple[str, str]] = field(default_factory=set)


@dataclass(frozen=True)
class _CountableDetection:
    bbox: np.ndarray
    class_name: str
    bottom_center: tuple[int, int]


class DetectionCrosslineCounter:
    """PoC line counter using short-lived nearest-neighbour associations.

    This is intentionally lighter than ByteTrack. It is suitable for validating
    the UI and crossing geometry, but crowded scenes can still cause ID switches.
    """

    def __init__(
        self,
        crosslines: Iterable[Crossline],
        max_match_distance_px: float = 120.0,
        max_missed_updates: int = 5,
        deadband_px: float = 4.0,
        minimum_motion_px: float = 3.0,
    ):
        self.crosslines = [line for line in crosslines if line.enabled]
        self.max_match_distance_px = max_match_distance_px
        self.max_missed_updates = max_missed_updates
        self.deadband_px = deadband_px
        self.minimum_motion_px = minimum_motion_px

        self._tracks: dict[int, _TemporaryTrack] = {}
        self._next_track_id = 1
        self._update_number = 0
        self._counts = self._empty_counts()
        self._line_counts = {
            line.line_id: self._empty_counts()
            for line in self.crosslines
        }

    def update(
        self,
        detections: Sequence,
        frame_shape: Sequence[int],
        frame_number: int,
    ) -> list[CrossingEvent]:
        self._update_number += 1
        active_detections = []
        for detection in detections:
            canonical_name = normalize_class_name(detection.class_name)
            if canonical_name not in COUNT_CLASSES:
                continue
            active_detections.append(_CountableDetection(
                bbox=np.asarray(detection.bbox),
                class_name=canonical_name,
                bottom_center=_bottom_center(detection),
            ))
        matches, unmatched_detection_indices = self._match(active_detections)
        events: list[CrossingEvent] = []

        for detection_index, track_id in matches.items():
            detection = active_detections[detection_index]
            events.extend(self._update_track(self._tracks[track_id], detection, frame_shape, frame_number))

        for detection_index in unmatched_detection_indices:
            self._create_track(active_detections[detection_index], frame_shape)

        stale_ids = [
            track_id
            for track_id, track in self._tracks.items()
            if self._update_number - track.last_update > self.max_missed_updates
        ]
        for track_id in stale_ids:
            del self._tracks[track_id]

        return events

    @property
    def counts(self) -> dict[str, dict[str, int]]:
        return {
            class_name: directions.copy()
            for class_name, directions in self._counts.items()
        }

    @property
    def line_counts(self) -> dict[str, dict[str, dict[str, int]]]:
        return {
            line_id: {
                class_name: directions.copy()
                for class_name, directions in counts.items()
            }
            for line_id, counts in self._line_counts.items()
        }

    def _match(self, detections: Sequence) -> tuple[dict[int, int], set[int]]:
        candidates: list[tuple[float, int, int]] = []
        for detection_index, detection in enumerate(detections):
            point = _bottom_center(detection)
            for track_id, track in self._tracks.items():
                if track.class_name != detection.class_name:
                    continue
                missed_updates = self._update_number - track.last_update
                if missed_updates > self.max_missed_updates:
                    continue
                predicted = (
                    track.point[0] + track.velocity[0] * missed_updates,
                    track.point[1] + track.velocity[1] * missed_updates,
                )
                distance = math.hypot(point[0] - predicted[0], point[1] - predicted[1])
                box_width = max(float(detection.bbox[2] - detection.bbox[0]), 1.0)
                match_limit = max(self.max_match_distance_px, box_width * 1.25)
                if distance <= match_limit:
                    candidates.append((distance, detection_index, track_id))

        matches: dict[int, int] = {}
        used_track_ids: set[int] = set()
        for _distance, detection_index, track_id in sorted(candidates):
            if detection_index in matches or track_id in used_track_ids:
                continue
            matches[detection_index] = track_id
            used_track_ids.add(track_id)

        return matches, set(range(len(detections))) - set(matches)

    def _create_track(self, detection, frame_shape: Sequence[int]) -> None:
        point = _bottom_center(detection)
        track = _TemporaryTrack(
            track_id=self._next_track_id,
            class_name=detection.class_name,
            point=point,
            bbox=np.asarray(detection.bbox).copy(),
            last_update=self._update_number,
        )
        self._next_track_id += 1

        for line in self.crosslines:
            region = line.region(point, frame_shape, self.deadband_px)
            if region != 0:
                track.stable_regions[line.line_id] = region
                track.stable_points[line.line_id] = point
        self._tracks[track.track_id] = track

    def _update_track(
        self,
        track: _TemporaryTrack,
        detection,
        frame_shape: Sequence[int],
        frame_number: int,
    ) -> list[CrossingEvent]:
        current_point = _bottom_center(detection)
        elapsed_updates = max(1, self._update_number - track.last_update)
        measured_velocity = (
            (current_point[0] - track.point[0]) / elapsed_updates,
            (current_point[1] - track.point[1]) / elapsed_updates,
        )
        track.velocity = (
            0.6 * measured_velocity[0] + 0.4 * track.velocity[0],
            0.6 * measured_velocity[1] + 0.4 * track.velocity[1],
        )

        events: list[CrossingEvent] = []
        for line in self.crosslines:
            current_region = line.region(current_point, frame_shape, self.deadband_px)
            if current_region == 0:
                continue

            previous_region = track.stable_regions.get(line.line_id)
            previous_point = track.stable_points.get(line.line_id)
            if previous_region is not None and previous_region != current_region and previous_point is not None:
                line_start, line_end = line.pixel_points(frame_shape)
                motion = math.hypot(
                    current_point[0] - previous_point[0],
                    current_point[1] - previous_point[1],
                )
                if motion >= self.minimum_motion_px and segments_intersect(
                    previous_point,
                    current_point,
                    line_start,
                    line_end,
                ):
                    direction = "in" if current_region == 1 else "out"
                    count_key = (line.line_id, direction)
                    if count_key not in track.counted_directions:
                        track.counted_directions.add(count_key)
                        self._counts[track.class_name][direction] += 1
                        self._line_counts[line.line_id][track.class_name][direction] += 1
                        events.append(CrossingEvent(
                            frame_number=frame_number,
                            line_id=line.line_id,
                            temporary_track_id=track.track_id,
                            class_name=track.class_name,
                            direction=direction,
                        ))

            track.stable_regions[line.line_id] = current_region
            track.stable_points[line.line_id] = current_point

        track.point = current_point
        track.bbox = np.asarray(detection.bbox).copy()
        track.last_update = self._update_number
        return events

    @staticmethod
    def _empty_counts() -> dict[str, dict[str, int]]:
        return defaultdict(lambda: {"in": 0, "out": 0}, {
            class_name: {"in": 0, "out": 0}
            for class_name in COUNT_CLASSES
        })


def _bottom_center(detection) -> tuple[int, int]:
    if hasattr(detection, "bottom_center"):
        return int(detection.bottom_center[0]), int(detection.bottom_center[1])
    x1, _y1, x2, y2 = detection.bbox
    return int((x1 + x2) / 2), int(y2)
