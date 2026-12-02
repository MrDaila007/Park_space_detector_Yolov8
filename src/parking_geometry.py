import cv2
import numpy as np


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
    pts = np.array(space, np.int32).reshape((-1, 1, 2))
    space_area = cv2.contourArea(pts)
    max_overlap_ratio = 0.0
    best_object_class = None

    for det in detections:
        x1, y1, x2, y2, conf, cls = det
        if not universal_detection and int(cls) not in tracked_objects:
            continue

        obj_rect = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]])
        try:
            overlap, _ = cv2.intersectConvexConvex(pts, obj_rect)
            overlap_ratio = overlap / space_area if space_area > 0 else 0
            if overlap_ratio > max_overlap_ratio:
                max_overlap_ratio = overlap_ratio
                best_object_class = int(cls)
        except:
            continue

    return max_overlap_ratio, best_object_class
