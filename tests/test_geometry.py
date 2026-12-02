import json
import warnings
from pathlib import Path

import cv2
import pytest

from parking_geometry import (
    ParkingSpaceValidationError,
    PolygonIntersectionError,
    calculate_max_overlap,
    filter_valid_parking_spaces,
    validate_parking_space,
)


VALID_SPACE = [(0, 0), (10, 0), (10, 10), (0, 10)]
DETECTION = [(0, 0, 10, 10, 0.9, 2)]


def test_valid_parking_space():
    assert validate_parking_space(VALID_SPACE) is None


def test_nonconvex_parking_space():
    polygon = [(0, 0), (10, 0), (3, 3), (0, 10)]

    with pytest.raises(ParkingSpaceValidationError, match="strictly convex"):
        validate_parking_space(polygon)


def test_self_intersecting_parking_space():
    polygon = [(0, 0), (10, 10), (0, 10), (10, 0)]

    with pytest.raises(ParkingSpaceValidationError, match="self-intersect"):
        validate_parking_space(polygon)


def test_degenerate_parking_space():
    polygon = [(0, 0), (1, 0), (2, 0), (3, 0)]

    with pytest.raises(ParkingSpaceValidationError, match="non-zero area"):
        validate_parking_space(polygon)


def test_empty_parking_space():
    with pytest.raises(ParkingSpaceValidationError, match="exactly four vertices"):
        validate_parking_space([])


def test_nonnumeric_parking_space():
    polygon = [(0, 0), (10, 0), ("invalid", 10), (0, 10)]

    with pytest.raises(ParkingSpaceValidationError, match="real numbers"):
        validate_parking_space(polygon)


def test_filter_valid_parking_spaces_warns_and_keeps_valid_spaces():
    second_valid_space = [[20, 20], [20, 30], [30, 30], [30, 20]]
    spaces = [
        VALID_SPACE,
        [(0, 0), (10, 10), (0, 10), (10, 0)],
        [],
        second_valid_space,
    ]

    with pytest.warns(UserWarning) as caught_warnings:
        filtered = filter_valid_parking_spaces(spaces)

    assert filtered == [VALID_SPACE, second_valid_space]
    assert len(caught_warnings) == 2
    assert "parking space 1" in str(caught_warnings[0].message)
    assert "parking space 2" in str(caught_warnings[1].message)


def test_all_saved_parking_spaces_are_valid():
    data_path = Path(__file__).parents[1] / "data" / "parking_spaces.json"
    spaces = json.loads(data_path.read_text(encoding="utf-8"))

    assert len(spaces) == 38
    for index, space in enumerate(spaces):
        try:
            validate_parking_space(space)
        except ParkingSpaceValidationError as exc:
            pytest.fail(f"Saved parking space {index} is invalid: {exc}")

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert filter_valid_parking_spaces(spaces) == spaces


def test_intersection_error_has_context(monkeypatch):
    def fail_intersection(*args):
        raise cv2.error("OpenCV failure")

    monkeypatch.setattr(cv2, "intersectConvexConvex", fail_intersection)

    with pytest.raises(PolygonIntersectionError, match="class 2") as error:
        calculate_max_overlap(VALID_SPACE, DETECTION, [2], True)

    assert isinstance(error.value.__cause__, cv2.error)


@pytest.mark.parametrize("exception_type", [KeyboardInterrupt, SystemExit])
def test_intersection_does_not_swallow_system_exceptions(monkeypatch, exception_type):
    def interrupt(*args):
        raise exception_type

    monkeypatch.setattr(cv2, "intersectConvexConvex", interrupt)

    with pytest.raises(exception_type):
        calculate_max_overlap(VALID_SPACE, DETECTION, [2], True)
