from __future__ import annotations


PROJECT_CLASS_NAMES = ("person", "bicycle", "motorcycle", "car")


_CLASS_ALIASES = {
    "person": "person",
    "pedestrian": "person",
    "bicycle": "bicycle",
    "bicyclist": "bicycle",
    "cyclist": "bicycle",
    "motorcycle": "motorcycle",
    "motorbike": "motorcycle",
    "motor_bike": "motorcycle",
    "bike": "motorcycle",
    "ele_motorcyclist": "motorcycle",
    "electric_motorcycle": "motorcycle",
    "car": "car",
}


def normalize_class_name(class_name: str) -> str:
    """Map model/UI aliases to the project's four internal class names."""

    normalized = str(class_name).strip().lower().replace("-", "_").replace(" ", "_")
    return _CLASS_ALIASES.get(normalized, normalized)
