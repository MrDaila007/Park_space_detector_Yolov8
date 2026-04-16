"""Unit tests for parking_detector helpers (no GUI / video loop)."""

import json
from pathlib import Path

import numpy as np

import parking_detector as pd


class TestFormatTime:
    def test_seconds(self):
        assert pd.format_time(45) == "45s"

    def test_minutes(self):
        assert pd.format_time(150) == "2.5m"

    def test_hours(self):
        assert pd.format_time(3600) == "1.0h"

    def test_days_with_hours(self):
        assert pd.format_time(90000).startswith("1d")


class TestPointInPolygon:
    def test_inside_unit_square(self):
        square = [(0, 0), (10, 0), (10, 10), (0, 10)]
        assert pd.point_in_polygon((5, 5), square) is True

    def test_outside(self):
        square = [(0, 0), (10, 0), (10, 10), (0, 10)]
        assert pd.point_in_polygon((50, 50), square) is False


class TestParkingPersistence:
    def test_save_load_roundtrip(self, tmp_path: Path):
        path = tmp_path / "spaces.json"
        data = [[(0, 0), (1, 0), (1, 1), (0, 1)]]
        pd.save_parking_spaces(data, str(path))
        # JSON stores coordinates as lists, not tuples
        expected = json.loads(json.dumps(data))
        assert pd.load_parking_spaces(str(path)) == expected

    def test_load_missing_returns_empty(self, tmp_path: Path):
        assert pd.load_parking_spaces(str(tmp_path / "nope.json")) == []


class TestLoadConfig:
    def test_creates_defaults(self, tmp_path: Path):
        cfg_path = tmp_path / "settings.json"
        cfg = pd.load_config(str(cfg_path))
        assert cfg["universal_detection"] is True
        assert cfg["occupancy_threshold"] == 0.6
        assert cfg_path.exists()


class TestCheckFrequentDetections:
    def test_threshold_met(self):
        t0 = 1000.0
        assert pd.check_frequent_detections(0, t0, threshold=3, window=10.0) is False
        assert pd.check_frequent_detections(0, t0 + 0.1, threshold=3, window=10.0) is False
        assert pd.check_frequent_detections(0, t0 + 0.2, threshold=3, window=10.0) is True


class TestGetDevice:
    def test_force_cpu(self):
        cfg = {"force_cpu": True, "device": "auto"}
        assert pd.get_device(cfg) == "cpu"


class TestCheckParkingSpaces:
    def test_no_spaces_empty_result(self):
        states = pd.check_parking_spaces(
            [],
            [],
            [2],
            0.6,
            0.3,
            True,
            {},
            3.0,
            {},
            {},
            10,
            10.0,
        )
        assert states == []

    def test_no_detections_marks_free(self):
        space = [(0, 0), (100, 0), (100, 100), (0, 100)]
        states = pd.check_parking_spaces(
            [space],
            np.zeros((0, 6), dtype=np.float32),
            [2],
            0.6,
            0.3,
            True,
            {},
            3.0,
            {},
            {},
            10,
            10.0,
        )
        assert states == ["free"]

    def test_full_overlap_occupied(self):
        space = [(0, 0), (100, 0), (100, 100), (0, 100)]
        # x1,y1,x2,y2,conf,cls — car class 2
        dets = np.array([[0, 0, 100, 100, 0.9, 2.0]], dtype=np.float32)
        states = pd.check_parking_spaces(
            [space],
            dets,
            [2],
            0.6,
            0.3,
            True,
            {},
            3.0,
            {},
            {},
            10,
            10.0,
        )
        assert states == ["occupied"]

    def test_filtered_mode_ignores_other_classes(self):
        space = [(0, 0), (100, 0), (100, 100), (0, 100)]
        dets = np.array([[0, 0, 100, 100, 0.9, 5.0]], dtype=np.float32)  # class 5, not in tracked
        states = pd.check_parking_spaces(
            [space],
            dets,
            [2],
            0.6,
            0.3,
            False,
            {},
            3.0,
            {},
            {},
            10,
            10.0,
        )
        assert states == ["free"]


def test_main_module_guard():
    """Importing the module must not start OpenCV windows or load video."""
    assert hasattr(pd, "main")
    assert pd.__name__ == "parking_detector"
