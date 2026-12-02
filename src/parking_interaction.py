from dataclasses import dataclass
import uuid
import warnings

import cv2

from parking_geometry import ParkingSpaceValidationError, point_in_polygon, validate_parking_space


@dataclass
class ParkingSpace:
    id: str
    points: list


def _valid_new_points(points):
    try:
        validate_parking_space(points)
    except ParkingSpaceValidationError as exc:
        warnings.warn(f"Invalid parking space: {exc}", UserWarning, stacklevel=3)
        return False
    return True


class InteractionController:
    def __init__(self, parking_spaces=None, tracked_objects=None):
        raw_spaces = parking_spaces if parking_spaces is not None else []
        self.spaces = [
            ParkingSpace(id=str(uuid.uuid4()), points=points.copy())
            for points in raw_spaces
        ]
        self.tracked_objects = tracked_objects if tracked_objects is not None else [2, 67]
        self.debug_mode = False
        self.edit_mode = False
        self.delete_mode = False
        self.current_parking_space = []
        self.drawing = False
        self.editing_space_index = -1
        self.editing_space_id = None

    @property
    def parking_spaces(self):
        return [space.points for space in self.spaces]

    @property
    def space_ids(self):
        return [space.id for space in self.spaces]

    def draw_parking_space(self, event, x, y, flags, param):
        if self.debug_mode:
            if event == cv2.EVENT_LBUTTONDOWN:
                for det in param.get("detections", []):
                    x1, y1, x2, y2, conf, cls = det
                    if x1 <= x <= x2 and y1 <= y <= y2:
                        class_id = int(cls)
                        if class_id not in self.tracked_objects:
                            self.tracked_objects.append(class_id)
                            print(f"Added class {class_id} to tracked objects")
                return
        elif self.delete_mode:
            if event == cv2.EVENT_LBUTTONDOWN:
                for space in self.spaces:
                    if len(space.points) == 4 and point_in_polygon((x, y), space.points):
                        self.spaces = [item for item in self.spaces if item.id != space.id]
                        print(f"Space {space.id} removed")
                        break
        elif self.edit_mode:
            if event == cv2.EVENT_LBUTTONDOWN:
                if self.editing_space_id is None:
                    for i, space in enumerate(self.spaces):
                        if len(space.points) == 4 and point_in_polygon((x, y), space.points):
                            self.editing_space_index = i
                            self.editing_space_id = space.id
                            self.current_parking_space = []
                            print(f"Editing space {space.id}")
                            break
                else:
                    if len(self.current_parking_space) < 4:
                        self.current_parking_space.append((x, y))
                    if len(self.current_parking_space) == 4:
                        space = next(
                            item for item in self.spaces if item.id == self.editing_space_id
                        )
                        if _valid_new_points(self.current_parking_space):
                            space.points = self.current_parking_space.copy()
                            print(f"Space {space.id} updated")
                        self.current_parking_space = []
                        self.editing_space_index = -1
                        self.editing_space_id = None
        else:
            if event == cv2.EVENT_LBUTTONDOWN:
                if len(self.current_parking_space) < 4:
                    self.current_parking_space.append((x, y))
                if len(self.current_parking_space) == 4:
                    if _valid_new_points(self.current_parking_space):
                        space = ParkingSpace(
                            id=str(uuid.uuid4()), points=self.current_parking_space.copy()
                        )
                        self.spaces.append(space)
                        print(f"Space {space.id} created")
                    self.current_parking_space = []

    def toggle_mode(self, mode):
        attribute = f"{mode}_mode"
        enabled = not getattr(self, attribute)
        self.debug_mode = mode == "debug" and enabled
        self.edit_mode = mode == "edit" and enabled
        self.delete_mode = mode == "delete" and enabled
        self.editing_space_index = -1
        self.editing_space_id = None
        self.current_parking_space = []
        return enabled

    def reset_modes(self):
        self.debug_mode = False
        self.edit_mode = False
        self.delete_mode = False
        self.editing_space_index = -1
        self.editing_space_id = None
        self.current_parking_space = []


def detection_style(det, model_names, tracked_objects):
    x1, y1, x2, y2 = (int(value) for value in det[:4])
    conf = float(det[4])
    cls = int(det[5])
    label = f"{model_names[cls]} {conf:.2f}"
    color = (255, 255, 0) if cls in tracked_objects else (0, 255, 255)
    return (x1, y1, x2, y2), label, color


default_controller = InteractionController()


def draw_parking_space(event, x, y, flags, param):
    return default_controller.draw_parking_space(event, x, y, flags, param)
