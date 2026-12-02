import warnings
from numbers import Real

import cv2
import numpy as np


class ParkingSpaceValidationError(ValueError):
    """Raised when a parking space is not a valid convex quadrilateral."""


class PolygonIntersectionError(RuntimeError):
    """Raised when OpenCV cannot intersect a parking space and a detection."""


def _cross_product(first, second, third):
    return (second[0] - first[0]) * (third[1] - first[1]) - (
        second[1] - first[1]
    ) * (third[0] - first[0])


def _segments_intersect(first_start, first_end, second_start, second_end):
    first_side = _cross_product(first_start, first_end, second_start)
    second_side = _cross_product(first_start, first_end, second_end)
    third_side = _cross_product(second_start, second_end, first_start)
    fourth_side = _cross_product(second_start, second_end, first_end)

    return (
        ((first_side > 0 and second_side < 0) or (first_side < 0 and second_side > 0))
        and ((third_side > 0 and fourth_side < 0) or (third_side < 0 and fourth_side > 0))
    )


def _has_self_intersections(points):
    for first_index in range(4):
        first_end = (first_index + 1) % 4
        for second_index in range(first_index + 1, 4):
            second_end = (second_index + 1) % 4
            if first_index == second_end or first_end == second_index:
                continue
            if _segments_intersect(
                points[first_index],
                points[first_end],
                points[second_index],
                points[second_end],
            ):
                return True
    return False


def validate_parking_space(polygon):
    """Raise ParkingSpaceValidationError unless polygon is a convex quadrilateral."""
    try:
        raw_points = np.asarray(polygon)
    except (TypeError, ValueError) as exc:
        raise ParkingSpaceValidationError(
            "Parking space must contain exactly four vertices with two coordinates each."
        ) from exc

    if raw_points.shape != (4, 2):
        raise ParkingSpaceValidationError(
            "Parking space must contain exactly four vertices with two coordinates each."
        )

    if any(
        isinstance(coordinate, (bool, np.bool_)) or not isinstance(coordinate, Real)
        for vertex in raw_points
        for coordinate in vertex
    ):
        raise ParkingSpaceValidationError("Parking space coordinates must be real numbers.")

    try:
        points = raw_points.astype(np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ParkingSpaceValidationError(
            "Parking space coordinates must be finite real numbers."
        ) from exc

    if not np.isfinite(points).all():
        raise ParkingSpaceValidationError("Parking space coordinates must be finite real numbers.")

    if _has_self_intersections(points):
        raise ParkingSpaceValidationError("Parking space polygon must not self-intersect.")

    x_coordinates = points[:, 0]
    y_coordinates = points[:, 1]
    signed_double_area = np.dot(x_coordinates, np.roll(y_coordinates, -1)) - np.dot(
        y_coordinates, np.roll(x_coordinates, -1)
    )
    if signed_double_area == 0:
        raise ParkingSpaceValidationError("Parking space polygon must have non-zero area.")

    turns = [
        _cross_product(points[index], points[(index + 1) % 4], points[(index + 2) % 4])
        for index in range(4)
    ]
    if any(turn == 0 for turn in turns) or not (
        all(turn > 0 for turn in turns) or all(turn < 0 for turn in turns)
    ):
        raise ParkingSpaceValidationError("Parking space polygon must be strictly convex.")


def filter_valid_parking_spaces(parking_spaces):
    """Return valid spaces, warning about and omitting each invalid space."""
    valid_spaces = []
    for index, space in enumerate(parking_spaces):
        try:
            validate_parking_space(space)
        except ParkingSpaceValidationError as exc:
            warnings.warn(
                f"Skipping invalid parking space {index}: {exc}",
                UserWarning,
                stacklevel=2,
            )
        else:
            valid_spaces.append(space)
    return valid_spaces


def point_in_polygon(point, polygon):
    """Return True if point lies inside polygon (ray casting)."""
    x, y = point
    n = len(polygon)
    inside = False

    p1x, p1y = polygon[0]
    for i in range(1, n + 1):
        p2x, p2y = polygon[i % n]
        if y > min(p1y, p2y):
            if y <= max(p1y, p2y):
                if x <= max(p1x, p2x):
                    if p1y != p2y:
                        xinters = (y - p1y) * (p2x - p1x) / (p2y - p1y) + p1x
                    if p1x == p2x or x <= xinters:
                        inside = not inside
        p1x, p1y = p2x, p2y
    return inside


def calculate_max_overlap(space, detections, tracked_objects, universal_detection):
    validate_parking_space(space)
    pts = np.array(space, np.int32).reshape((-1, 1, 2))
    space_area = cv2.contourArea(pts)
    max_overlap_ratio = 0.0
    best_object_class = None

    for det in detections:
        x1, y1, x2, y2, conf, cls = det
        if not universal_detection and int(cls) not in tracked_objects:
            continue

        try:
            obj_rect = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]])
            overlap, _ = cv2.intersectConvexConvex(pts, obj_rect)
        except (cv2.error, TypeError, ValueError) as exc:
            raise PolygonIntersectionError(
                f"Could not intersect parking space with detection rectangle for class {cls}."
            ) from exc

        overlap_ratio = overlap / space_area if space_area > 0 else 0
        if overlap_ratio > max_overlap_ratio:
            max_overlap_ratio = overlap_ratio
            best_object_class = int(cls)

    return max_overlap_ratio, best_object_class
