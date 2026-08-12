import unittest
from dataclasses import dataclass

import numpy as np

from src.counter import DetectionCrosslineCounter
from src.crossline import Crossline


@dataclass
class FakeDetection:
    bbox: np.ndarray
    class_name: str
    bottom_center: tuple[int, int]


def detection(x: int, bottom_y: int, class_name: str = "car") -> FakeDetection:
    return FakeDetection(
        bbox=np.array([x - 10, bottom_y - 20, x + 10, bottom_y]),
        class_name=class_name,
        bottom_center=(x, bottom_y),
    )


class DetectionCrosslineCounterTest(unittest.TestCase):
    def setUp(self):
        line = Crossline("line_1", "Gate", (0.2, 0.5), (0.8, 0.5))
        self.counter = DetectionCrosslineCounter(
            [line],
            max_match_distance_px=100,
            deadband_px=2,
        )
        self.frame_shape = (101, 201, 3)

    def test_counts_out_to_in_using_bottom_center(self):
        self.counter.update([detection(100, 40)], self.frame_shape, 0)
        events = self.counter.update([detection(100, 60)], self.frame_shape, 1)

        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].direction, "in")
        self.assertEqual(self.counter.counts["car"], {"in": 1, "out": 0})

    def test_counts_in_to_out(self):
        self.counter.update([detection(100, 60)], self.frame_shape, 0)
        events = self.counter.update([detection(100, 40)], self.frame_shape, 1)

        self.assertEqual(events[0].direction, "out")
        self.assertEqual(self.counter.counts["car"], {"in": 0, "out": 1})

    def test_does_not_count_crossing_outside_finite_line(self):
        self.counter.update([detection(10, 40)], self.frame_shape, 0)
        events = self.counter.update([detection(10, 60)], self.frame_shape, 1)

        self.assertEqual(events, [])
        self.assertEqual(self.counter.counts["car"], {"in": 0, "out": 0})

    def test_does_not_double_count_while_remaining_on_same_side(self):
        self.counter.update([detection(100, 40)], self.frame_shape, 0)
        self.counter.update([detection(100, 60)], self.frame_shape, 1)
        self.counter.update([detection(100, 65)], self.frame_shape, 2)

        self.assertEqual(self.counter.counts["car"], {"in": 1, "out": 0})

    def test_counts_classes_separately(self):
        self.counter.update([detection(80, 40, "person"), detection(120, 40, "car")], self.frame_shape, 0)
        self.counter.update([detection(80, 60, "person"), detection(120, 60, "car")], self.frame_shape, 1)

        self.assertEqual(self.counter.counts["person"]["in"], 1)
        self.assertEqual(self.counter.counts["car"]["in"], 1)

    def test_motorbike_model_alias_counts_as_motorcycle(self):
        self.counter.update([detection(100, 40, "motorbike")], self.frame_shape, 0)
        events = self.counter.update([detection(100, 60, "motorbike")], self.frame_shape, 1)

        self.assertEqual(events[0].class_name, "motorcycle")
        self.assertEqual(self.counter.counts["motorcycle"], {"in": 1, "out": 0})

    def test_bike_ui_alias_counts_as_motorcycle(self):
        self.counter.update([detection(100, 40, "bike")], self.frame_shape, 0)
        self.counter.update([detection(100, 60, "bike")], self.frame_shape, 1)

        self.assertEqual(self.counter.counts["motorcycle"], {"in": 1, "out": 0})


if __name__ == "__main__":
    unittest.main()
