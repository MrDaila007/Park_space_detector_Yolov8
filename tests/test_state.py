import time

import numpy as np
import pytest

from parking_state import ParkingStateManager


SPACE = [(0, 0), (100, 0), (100, 100), (0, 100)]
PARTIAL = np.array([[50, 0, 150, 100, 0.9, 2]], dtype=np.float32)
OCCUPIED = np.array([[0, 0, 100, 100, 0.9, 2]], dtype=np.float32)


class FakeClock:
    def __init__(self, value=1000.0):
        self.value = value

    def __call__(self):
        return self.value

    def advance(self, seconds):
        self.value += seconds


def check_state(
    manager,
    detections=PARTIAL,
    space_ids=("space",),
    frequent_threshold=2,
    frequent_window=10.0,
    uncertainty_time_threshold=3.0,
    external_tracking=None,
):
    if isinstance(space_ids, (str, int)):
        space_ids = [space_ids]
    if external_tracking is None:
        external_tracking = (
            manager.uncertainty_tracking,
            manager.free_time_tracking,
            manager.occupied_time_tracking,
        )
    uncertainty_tracking, free_time_tracking, occupied_time_tracking = external_tracking

    return manager.check_parking_spaces(
        [SPACE] * len(space_ids),
        detections,
        [2],
        0.6,
        0.3,
        True,
        uncertainty_tracking,
        uncertainty_time_threshold,
        free_time_tracking,
        occupied_time_tracking,
        frequent_threshold,
        frequent_window,
        space_ids,
    )


def test_default_clock_is_monotonic():
    assert ParkingStateManager().clock is time.monotonic


@pytest.mark.parametrize("frame_interval,frame_count", [(1.0, 3), (0.1, 30)])
def test_continuous_partial_is_one_hit_at_any_fps(frame_interval, frame_count):
    clock = FakeClock()
    manager = ParkingStateManager(clock=clock)
    states = check_state(manager, uncertainty_time_threshold=100.0)

    for _ in range(frame_count):
        clock.advance(frame_interval)
        states += check_state(manager, uncertainty_time_threshold=100.0)

    assert set(states) == {"uncertain"}
    assert manager.detection_history["space"] == [1000.0]


def test_repeated_partial_entries_create_hits_and_history_survives_exits():
    clock = FakeClock()
    manager = ParkingStateManager(clock=clock)

    assert check_state(manager, frequent_threshold=3) == ["uncertain"]
    clock.advance(1)
    assert check_state(manager, [], frequent_threshold=3) == ["free"]
    assert manager.detection_history["space"] == [1000.0]

    clock.advance(1)
    assert check_state(manager, frequent_threshold=3) == ["uncertain"]
    clock.advance(1)
    assert check_state(manager, OCCUPIED, frequent_threshold=3) == ["occupied"]
    assert manager.detection_history["space"] == [1000.0, 1002.0]

    clock.advance(1)
    assert check_state(manager, frequent_threshold=3) == ["frequent_detection"]
    clock.advance(0.1)
    assert check_state(manager, frequent_threshold=3) == ["frequent_detection"]
    assert manager.detection_history["space"] == [1000.0, 1002.0, 1004.0]


def test_frequent_events_expire_at_sliding_window_boundary():
    clock = FakeClock()
    manager = ParkingStateManager(clock=clock)

    check_state(manager, uncertainty_time_threshold=100.0)
    clock.advance(1)
    check_state(manager, [], uncertainty_time_threshold=100.0)
    clock.advance(4)
    assert check_state(manager, uncertainty_time_threshold=100.0) == [
        "frequent_detection"
    ]

    clock.advance(5)
    assert check_state(manager, uncertainty_time_threshold=100.0) == ["uncertain"]
    assert manager.detection_history["space"] == [1005.0]

    clock.advance(5)
    assert check_state(manager, uncertainty_time_threshold=100.0) == ["uncertain"]
    assert manager.detection_history["space"] == []

    clock.advance(1)
    assert check_state(manager, [], uncertainty_time_threshold=100.0) == ["free"]
    assert manager.detection_history["space"] == []


def test_uncertainty_dwell_survives_uncertain_occupied_and_frequent_states():
    clock = FakeClock()
    manager = ParkingStateManager(clock=clock)

    assert check_state(manager) == ["uncertain"]
    first_start = manager.uncertainty_tracking["space"]["start_time"]
    clock.advance(3)
    assert check_state(manager) == ["uncertain_occupied"]
    assert manager.uncertainty_tracking["space"]["start_time"] == first_start

    clock.advance(1)
    check_state(manager, [])
    clock.advance(1)
    assert check_state(manager) == ["frequent_detection"]
    second_start = manager.uncertainty_tracking["space"]["start_time"]
    assert second_start == 1005.0

    clock.advance(3)
    assert check_state(manager) == ["frequent_detection"]
    assert manager.uncertainty_tracking["space"]["start_time"] == second_start

    clock.advance(2)
    assert check_state(manager) == ["uncertain_occupied"]
    assert manager.uncertainty_tracking["space"]["start_time"] == second_start


def test_free_and_occupied_timers_accumulate_and_reset_on_transitions():
    clock = FakeClock()
    manager = ParkingStateManager(clock=clock)

    check_state(manager, [])
    clock.advance(2)
    check_state(manager, [])
    assert manager.free_time_tracking["space"] == {
        "free_start_time": 1002.0,
        "total_free_time": 2.0,
    }

    clock.advance(2)
    check_state(manager, uncertainty_time_threshold=100.0)
    assert "space" not in manager.free_time_tracking

    clock.advance(1)
    check_state(manager, OCCUPIED)
    clock.advance(3)
    check_state(manager, OCCUPIED)
    assert manager.occupied_time_tracking["space"] == {
        "occupied_start_time": 1008.0,
        "total_occupied_time": 3.0,
    }

    clock.advance(1)
    check_state(manager, [])
    assert "space" not in manager.occupied_time_tracking
    clock.advance(2)
    check_state(manager, [])
    assert manager.free_time_tracking["space"] == {
        "free_start_time": 1011.0,
        "total_free_time": 2.0,
    }

    clock.advance(1)
    check_state(manager, OCCUPIED)
    assert manager.occupied_time_tracking["space"] == {
        "occupied_start_time": 1012.0,
        "total_occupied_time": 0.0,
    }


def test_remove_space_clears_only_selected_id_including_external_tracking():
    clock = FakeClock()
    manager = ParkingStateManager(clock=clock)
    external_tracking = ({}, {}, {})
    space_ids = ["zone-a", "6f2f66d4-ef8f-4e8f-9623-e39b52c73842"]

    check_state(manager, space_ids=space_ids, external_tracking=external_tracking)
    clock.advance(1)
    check_state(manager, [], space_ids, external_tracking=external_tracking)
    clock.advance(1)
    check_state(manager, space_ids=space_ids, external_tracking=external_tracking)
    clock.advance(1)
    check_state(
        manager,
        OCCUPIED,
        space_ids[-1],
        external_tracking=external_tracking,
    )

    manager.remove_space("zone-a")

    for tracking in (
        *external_tracking,
        manager.detection_history,
        manager.frequent_detection_tracking,
    ):
        assert "zone-a" not in tracking
    assert space_ids[-1] in external_tracking[2]
    assert manager.detection_history[space_ids[-1]] == [1000.0, 1002.0]
    assert "zone-a" not in manager.uncertainty_tracking
