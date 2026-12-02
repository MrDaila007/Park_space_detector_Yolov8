from dataclasses import dataclass

import cv2

from parking_geometry import point_in_polygon


@dataclass
class ParkingSpace:
    id: str
    points: list


class InteractionController:
    def __init__(self, parking_spaces=None, tracked_objects=None):
        self.parking_spaces = parking_spaces if parking_spaces is not None else []
        self.tracked_objects = tracked_objects if tracked_objects is not None else [2, 67]
        self.debug_mode = False
        self.edit_mode = False
        self.delete_mode = False
        self.current_parking_space = []
        self.drawing = False
        self.editing_space_index = -1

    def draw_parking_space(self, event, x, y, flags, param):
        if self.debug_mode:
            if event == cv2.EVENT_LBUTTONDOWN:
                for det in param.get("detections", []):
                    x1, y1, x2, y2, conf, cls = det
                    if x1 <= x <= x2 and y1 <= y <= y2:
                        self.tracked_objects.append(int(cls))
                        print(f"Added class {int(cls)} to tracked objects")
                return
        elif self.delete_mode:
            if event == cv2.EVENT_LBUTTONDOWN:
                for i, space in enumerate(self.parking_spaces):
                    if len(space) == 4 and point_in_polygon((x, y), space):
                        del self.parking_spaces[i]
                        print(f"Space {i} removed")
                        break
        elif self.edit_mode:
            if event == cv2.EVENT_LBUTTONDOWN:
                if self.editing_space_index == -1:
                    for i, space in enumerate(self.parking_spaces):
                        if len(space) == 4 and point_in_polygon((x, y), space):
                            self.editing_space_index = i
                            self.current_parking_space = space.copy()
                            print(f"Editing space {i}")
                            break
                else:
                    if len(self.current_parking_space) < 4:
                        self.current_parking_space.append((x, y))
                    if len(self.current_parking_space) == 4:
                        self.parking_spaces[self.editing_space_index] = self.current_parking_space.copy()
                        print(f"Space {self.editing_space_index} updated")
                        self.current_parking_space = []
                        self.editing_space_index = -1
        else:
            if event == cv2.EVENT_LBUTTONDOWN:
                if len(self.current_parking_space) < 4:
                    self.current_parking_space.append((x, y))
                if len(self.current_parking_space) == 4:
                    self.parking_spaces.append(self.current_parking_space)
                    print(f"Space {len(self.parking_spaces) - 1} created")
                    self.current_parking_space = []

    def toggle_mode(self, mode):
        attribute = f"{mode}_mode"
        enabled = not getattr(self, attribute)
        self.debug_mode = mode == "debug" and enabled
        self.edit_mode = mode == "edit" and enabled
        self.delete_mode = mode == "delete" and enabled
        self.editing_space_index = -1
        self.current_parking_space = []
        return enabled

    def reset_modes(self):
        self.debug_mode = False
        self.edit_mode = False
        self.delete_mode = False
        self.editing_space_index = -1
        self.current_parking_space = []


def detection_style(det, model_names, tracked_objects):
    x1, y1, x2, y2, conf, cls = map(int, det[:6])
    label = f"{model_names[cls]} {conf:.2f}"
    color = (255, 255, 0) if cls in tracked_objects else (0, 255, 255)
    return (x1, y1, x2, y2), label, color


default_controller = InteractionController()


def draw_parking_space(event, x, y, flags, param):
    return default_controller.draw_parking_space(event, x, y, flags, param)
