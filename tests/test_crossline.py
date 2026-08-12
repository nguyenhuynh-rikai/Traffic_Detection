import json
import tempfile
import unittest
from pathlib import Path

from src.crossline import Crossline, load_crosslines, save_crosslines


class CrosslineTest(unittest.TestCase):
    def setUp(self):
        self.line = Crossline(
            line_id="line_1",
            name="Gate 1",
            start=(0.1, 0.5),
            end=(0.9, 0.5),
        )
        self.frame_shape = (101, 201, 3)

    def test_default_in_side_is_below_horizontal_line(self):
        self.assertEqual(self.line.region((100, 80), self.frame_shape), 1)
        self.assertEqual(self.line.region((100, 20), self.frame_shape), -1)

    def test_flip_swaps_in_and_out(self):
        flipped = self.line.flipped()
        self.assertEqual(flipped.region((100, 80), self.frame_shape), -1)
        self.assertEqual(flipped.region((100, 20), self.frame_shape), 1)

    def test_deadband_ignores_points_on_line(self):
        self.assertEqual(self.line.region((100, 50), self.frame_shape), 0)

    def test_config_round_trip(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "crosslines.json"
            save_crosslines(path, [self.line])
            loaded = load_crosslines(path)

        self.assertEqual(loaded, [self.line])

    def test_rejects_unknown_config_version(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "crosslines.json"
            path.write_text(json.dumps({"version": 2, "lines": []}), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_crosslines(path)


if __name__ == "__main__":
    unittest.main()
