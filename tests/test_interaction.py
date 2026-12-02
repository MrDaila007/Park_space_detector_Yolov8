import json
import uuid

import cv2
import pytest

from parking_interaction import InteractionController, detection_style


def click(controller, x, y, detections=None):
    param = {} if detections is None else {"detections": detections}
    controller.draw_parking_space(cv2.EVENT_LBUTTONDOWN, x, y, 0, param)


def square(left, top, size=10):
    return [
        [left, top],
        [left + size, top],
        [left + size, top + size],
        [left, top + size],
    ]


def assert_uuid(space_id):
    assert str(uuid.UUID(space_id)) == space_id


def test_raw_json_points_are_loaded_with_uuids():
    raw_spaces = [square(0, 0), square(20, 20)]

    controller = InteractionController(raw_spaces)

    assert controller.parking_spaces == raw_spaces
    assert len(controller.spaces) == 2
    assert len(set(controller.space_ids)) == 2
    for space_id in controller.space_ids:
        assert_uuid(space_id)


def test_creation_assigns_uuid_after_four_points():
    controller = InteractionController()
    points = [(0, 0), (10, 0), (10, 10), (0, 10)]

    for x, y in points[:3]:
        click(controller, x, y)
    assert controller.parking_spaces == []

    click(controller, *points[3])

    assert controller.parking_spaces == [points]
    assert len(controller.space_ids) == 1
    assert_uuid(controller.space_ids[0])
    assert controller.current_parking_space == []


def test_edit_replaces_points_only_after_four_new_corners():
    original = square(0, 0)
    replacement = [(100, 100), (110, 100), (110, 110), (100, 110)]
    controller = InteractionController([original])
    space_id = controller.space_ids[0]
    controller.toggle_mode("edit")
    click(controller, 5, 5)

    assert controller.editing_space_id == space_id
    assert controller.editing_space_index == 0
    assert controller.current_parking_space == []
    assert controller.parking_spaces == [original]

    for x, y in replacement[:3]:
        click(controller, x, y)
        assert controller.parking_spaces == [original]
        assert controller.space_ids == [space_id]

    click(controller, *replacement[3])

    assert controller.parking_spaces == [replacement]
    assert controller.space_ids == [space_id]
    assert controller.editing_space_id is None
    assert controller.editing_space_index == -1
    assert controller.current_parking_space == []


@pytest.mark.parametrize("cancellation", ["toggle", "reset"])
def test_edit_cancellation_preserves_original_space(cancellation):
    original = square(0, 0)
    controller = InteractionController([original])
    space_id = controller.space_ids[0]
    controller.toggle_mode("edit")
    click(controller, 5, 5)
    click(controller, 100, 100)

    if cancellation == "toggle":
        controller.toggle_mode("edit")
    else:
        controller.reset_modes()

    assert controller.parking_spaces == [original]
    assert controller.space_ids == [space_id]
    assert controller.editing_space_id is None
    assert controller.editing_space_index == -1
    assert controller.current_parking_space == []


@pytest.mark.parametrize("deleted_index", [0, 1, 2])
def test_deletion_preserves_other_space_ids(deleted_index):
    raw_spaces = [square(0, 0), square(20, 20), square(40, 40)]
    controller = InteractionController(raw_spaces)
    original_ids = controller.space_ids
    controller.toggle_mode("delete")
    left, top = raw_spaces[deleted_index][0]

    click(controller, left + 5, top + 5)

    expected_ids = original_ids[:deleted_index] + original_ids[deleted_index + 1 :]
    expected_spaces = raw_spaces[:deleted_index] + raw_spaces[deleted_index + 1 :]
    assert controller.space_ids == expected_ids
    assert controller.parking_spaces == expected_spaces


def test_points_survive_json_round_trip():
    controller = InteractionController([square(0, 0), square(20, 20)])

    serialized = json.dumps(controller.parking_spaces)
    restored = InteractionController(json.loads(serialized))

    assert json.loads(json.dumps(restored.parking_spaces)) == json.loads(serialized)
    assert len(restored.space_ids) == 2
    for space_id in restored.space_ids:
        assert_uuid(space_id)


def test_debug_clicks_do_not_duplicate_tracked_classes():
    controller = InteractionController(tracked_objects=[])
    controller.toggle_mode("debug")
    detections = [
        [0, 0, 10, 10, 0.9, 2],
        [0, 0, 10, 10, 0.8, 2],
    ]

    click(controller, 5, 5, detections)
    click(controller, 5, 5, detections)

    assert controller.tracked_objects == [2]


def test_detection_style_preserves_confidence_and_converts_coordinates():
    detection = [1.9, 2.9, 30.2, 40.8, 0.876, 2.0]

    coordinates, label, color = detection_style(detection, {2: "car"}, [2])

    assert coordinates == (1, 2, 30, 40)
    assert all(type(value) is int for value in coordinates)
    assert label == "car 0.88"
    assert color == (255, 255, 0)


def test_invalid_new_space_is_rejected():
    controller = InteractionController()
    self_intersecting = [(0, 0), (10, 10), (0, 10), (10, 0)]

    with pytest.warns(UserWarning, match="Invalid parking space"):
        for x, y in self_intersecting:
            click(controller, x, y)

    assert controller.parking_spaces == []
    assert controller.current_parking_space == []


def test_invalid_edit_preserves_original_space():
    original = square(0, 0)
    controller = InteractionController([original])
    space_id = controller.space_ids[0]
    controller.toggle_mode("edit")
    click(controller, 5, 5)

    with pytest.warns(UserWarning, match="Invalid parking space"):
        for point in [(100, 100), (110, 110), (100, 110), (110, 100)]:
            click(controller, *point)

    assert controller.parking_spaces == [original]
    assert controller.space_ids == [space_id]
    assert controller.editing_space_id is None
