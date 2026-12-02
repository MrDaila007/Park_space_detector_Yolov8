import cv2
import numpy as np

from parking_interaction import InteractionController
from parking_state import ParkingStateManager


class FakeClock:
    def __init__(self, value=1000.0):
        self.value = value

    def __call__(self):
        return self.value


def check_state(manager, space, detections, space_ids=None):
    return manager.check_parking_spaces(
        [space],
        detections,
        [2],
        0.6,
        0.3,
        True,
        manager.uncertainty_tracking,
        3.0,
        manager.free_time_tracking,
        manager.occupied_time_tracking,
        10,
        10.0,
        space_ids,
    )


def test_partial_overlap_is_uncertain():
    manager = ParkingStateManager()
    space = [(0, 0), (100, 0), (100, 100), (0, 100)]
    detections = np.array([[50, 0, 150, 100, 0.9, 2]], dtype=np.float32)

    assert check_state(manager, space, detections) == ["uncertain"]
    assert manager.uncertainty_tracking[0]["object_class"] == 2


def test_occupied_to_free_resets_occupied_timer():
    clock = FakeClock()
    manager = ParkingStateManager(clock=clock)
    space = [(0, 0), (100, 0), (100, 100), (0, 100)]
    detections = np.array([[0, 0, 100, 100, 0.9, 2]], dtype=np.float32)

    assert check_state(manager, space, detections) == ["occupied"]
    clock.value += 5
    assert check_state(manager, space, []) == ["free"]
    assert manager.occupied_time_tracking == {}
    assert manager.free_time_tracking[0]["free_start_time"] == 1005


def test_state_accepts_stable_space_ids():
    manager = ParkingStateManager()
    space = [(0, 0), (100, 0), (100, 100), (0, 100)]

    assert check_state(manager, space, [], ["zone-a"]) == ["free"]
    assert list(manager.free_time_tracking) == ["zone-a"]


def test_controller_creates_space_after_four_points():
    controller = InteractionController()
    points = [(0, 0), (100, 0), (100, 100), (0, 100)]

    for x, y in points:
        controller.draw_parking_space(cv2.EVENT_LBUTTONDOWN, x, y, 0, {})

    assert controller.parking_spaces == [points]
    assert controller.current_parking_space == []


def test_controller_deletes_selected_space():
    first = [(0, 0), (10, 0), (10, 10), (0, 10)]
    second = [(20, 20), (30, 20), (30, 30), (20, 30)]
    controller = InteractionController([first, second])
    controller.toggle_mode("delete")

    controller.draw_parking_space(cv2.EVENT_LBUTTONDOWN, 25, 25, 0, {})

    assert controller.parking_spaces == [first]
