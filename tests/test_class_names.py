import unittest

from src.class_names import normalize_class_name


class ClassNameNormalizationTest(unittest.TestCase):
    def test_motorbike_and_bike_are_motorcycle(self):
        self.assertEqual(normalize_class_name("motorbike"), "motorcycle")
        self.assertEqual(normalize_class_name("bike"), "motorcycle")
        self.assertEqual(normalize_class_name("Motor Bike"), "motorcycle")

    def test_bicycle_remains_separate(self):
        self.assertEqual(normalize_class_name("bicycle"), "bicycle")
        self.assertEqual(normalize_class_name("bicyclist"), "bicycle")


if __name__ == "__main__":
    unittest.main()
