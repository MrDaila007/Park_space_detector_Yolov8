import os

import cv2
import numpy as np

from parking_config import get_device, load_config, load_parking_spaces, save_config, save_parking_spaces
from parking_geometry import point_in_polygon
from parking_interaction import InteractionController, detection_style, draw_parking_space
from parking_state import (
    ParkingStateManager,
    check_frequent_detections,
    check_parking_spaces,
    detection_history,
    format_time,
    free_time_tracking,
    frequent_detection_tracking,
    occupied_time_tracking,
    uncertainty_tracking,
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG_DIR = os.path.join(BASE_DIR, "config")
DATA_DIR = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "models")

os.makedirs(CONFIG_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

PARKING_FILE = os.path.join(DATA_DIR, "parking_spaces.json")
CONFIG_FILE = os.path.join(CONFIG_DIR, "settings.json")
MODEL_FILE = os.path.join(MODELS_DIR, "yolov8n.pt")


def main():
    config = load_config(CONFIG_FILE)
    universal_detection = config.get("universal_detection", True)
    occupancy_threshold = config.get("occupancy_threshold", 0.6)
    uncertainty_threshold = config.get("uncertainty_threshold", 0.3)
    uncertainty_time_threshold = config.get("uncertainty_time_threshold", 3.0)
    frequent_detection_threshold = config.get("frequent_detection_threshold", 10)
    frequent_detection_window = config.get("frequent_detection_window", 10.0)
    tracked_objects = config.get("tracked_objects", [2, 67])

    device = get_device(config)

    from ultralytics import YOLO

    model = YOLO(MODEL_FILE, verbose=False)
    model.to(device)

    parking_spaces = load_parking_spaces(PARKING_FILE)
    controller = InteractionController(parking_spaces, tracked_objects)
    state_manager = ParkingStateManager()

    video_path = "/path/to/your/video.mp4"
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print("Failed to open video stream.")
        exit(1)

    cv2.namedWindow("Parking Detection")
    cv2.setMouseCallback("Parking Detection", controller.draw_parking_space)

    while True:
        ret, frame = cap.read()
        if not ret:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            continue

        results = model(frame, verbose=False)
        detections = results[0].boxes.data.cpu().numpy() if results[0].boxes else []
        space_states = []

        if controller.debug_mode:
            for det in detections:
                (x1, y1, x2, y2), label, color = detection_style(
                    det, model.names, controller.tracked_objects
                )
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        if not controller.debug_mode:
            space_states = state_manager.check_parking_spaces(
                controller.parking_spaces,
                detections,
                controller.tracked_objects,
                occupancy_threshold,
                uncertainty_threshold,
                universal_detection,
                state_manager.uncertainty_tracking,
                uncertainty_time_threshold,
                state_manager.free_time_tracking,
                state_manager.occupied_time_tracking,
                frequent_detection_threshold,
                frequent_detection_window,
            )

            for i, space in enumerate(controller.parking_spaces):
                if len(space) == 4:
                    pts = np.array(space, np.int32).reshape((-1, 1, 2))

                    if controller.edit_mode and i == controller.editing_space_index:
                        color = (255, 0, 255)
                        label = "EDITING"
                    elif controller.delete_mode:
                        color = (0, 165, 255)
                        label = "DELETE"
                    else:
                        if space_states[i] == "occupied":
                            color = (0, 0, 255)
                            if i in state_manager.occupied_time_tracking:
                                current_occupied_time = state_manager.clock() - state_manager.occupied_time_tracking[i]["occupied_start_time"]
                                total_occupied_time = state_manager.occupied_time_tracking[i]["total_occupied_time"] + current_occupied_time
                                label = f"Occupied ({format_time(total_occupied_time)})"
                            else:
                                label = "Occupied"
                        elif space_states[i] == "frequent_detection":
                            color = (255, 0, 255)
                            if i in state_manager.detection_history:
                                detections_count = len(state_manager.detection_history[i])
                                label = f"Frequent ({detections_count})"
                            else:
                                label = "Frequent Detection"
                        elif space_states[i] == "uncertain_occupied":
                            color = (0, 100, 255)
                            label = "Probably Occupied"
                        elif space_states[i] == "uncertain":
                            color = (0, 255, 255)
                            if i in state_manager.uncertainty_tracking:
                                time_in_uncertainty = state_manager.clock() - state_manager.uncertainty_tracking[i]["start_time"]
                                label = f"Uncertain ({time_in_uncertainty:.1f}s)"
                            else:
                                label = "Uncertain"
                        else:
                            color = (0, 255, 0)
                            if i in state_manager.free_time_tracking:
                                current_free_time = state_manager.clock() - state_manager.free_time_tracking[i]["free_start_time"]
                                total_free_time = state_manager.free_time_tracking[i]["total_free_time"] + current_free_time
                                label = f"Free ({format_time(total_free_time)})"
                            else:
                                label = "Free"

                    cv2.polylines(frame, [pts], isClosed=True, color=color, thickness=2)
                    cv2.putText(
                        frame,
                        label,
                        (space[0][0], space[0][1] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        color,
                        2,
                    )

        if controller.edit_mode and controller.current_parking_space:
            for i, point in enumerate(controller.current_parking_space):
                cv2.circle(frame, point, 5, (255, 0, 255), -1)
                cv2.putText(
                    frame,
                    str(i + 1),
                    (point[0] + 10, point[1] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 0, 255),
                    2,
                )
            if len(controller.current_parking_space) > 1:
                pts = np.array(controller.current_parking_space, np.int32).reshape((-1, 1, 2))
                cv2.polylines(frame, [pts], isClosed=False, color=(255, 0, 255), thickness=2)

        if (
            not controller.debug_mode
            and not controller.edit_mode
            and not controller.delete_mode
            and controller.current_parking_space
        ):
            for i, point in enumerate(controller.current_parking_space):
                cv2.circle(frame, point, 5, (0, 255, 255), -1)
                cv2.putText(
                    frame,
                    str(i + 1),
                    (point[0] + 10, point[1] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 255),
                    2,
                )
            if len(controller.current_parking_space) > 1:
                pts = np.array(controller.current_parking_space, np.int32).reshape((-1, 1, 2))
                cv2.polylines(frame, [pts], isClosed=False, color=(0, 255, 255), thickness=2)

        info_text = []
        if controller.debug_mode:
            info_text.append("DEBUG MODE - Click on objects to track")
        elif controller.edit_mode:
            info_text.append("EDIT MODE - Click on parking space to edit")
            if controller.editing_space_index != -1:
                info_text.append(f"Editing space {controller.editing_space_index}")
        elif controller.delete_mode:
            info_text.append("DELETE MODE - Click on parking space to delete")
        else:
            info_text.append("NORMAL MODE - Click to create parking spaces")

        detection_mode = "Universal (All Objects)" if universal_detection else "Cars Only"
        info_text.append(f"Detection: {detection_mode}")
        info_text.append(f"Device: {device.upper()}")
        info_text.append(f"Occupancy threshold: {occupancy_threshold * 100:.0f}%")
        info_text.append(f"Uncertainty threshold: {uncertainty_threshold * 100:.0f}%")

        if not controller.debug_mode and space_states:
            occupied_count = sum(1 for state in space_states if state == "occupied")
            uncertain_count = sum(1 for state in space_states if state in ["uncertain", "uncertain_occupied"])
            frequent_count = sum(1 for state in space_states if state == "frequent_detection")
            free_count = sum(1 for state in space_states if state == "free")
            info_text.append(
                f"Spaces: {occupied_count} occupied, {uncertain_count} uncertain, "
                f"{frequent_count} frequent, {free_count} free"
            )

            current_time = state_manager.clock()
            free_times = []
            occupied_times = []

            for space_idx, tracking_data in state_manager.free_time_tracking.items():
                if space_idx < len(space_states) and space_states[space_idx] == "free":
                    current_free_time = current_time - tracking_data["free_start_time"]
                    free_times.append(tracking_data["total_free_time"] + current_free_time)

            for space_idx, tracking_data in state_manager.occupied_time_tracking.items():
                if space_idx < len(space_states) and space_states[space_idx] == "occupied":
                    current_occupied_time = current_time - tracking_data["occupied_start_time"]
                    occupied_times.append(tracking_data["total_occupied_time"] + current_occupied_time)

            if free_times:
                avg_formatted = format_time(sum(free_times) / len(free_times))
                max_formatted = format_time(max(free_times))
                info_text.append(f"Free: avg {avg_formatted}, max {max_formatted}")

            if occupied_times:
                avg_formatted = format_time(sum(occupied_times) / len(occupied_times))
                max_formatted = format_time(max(occupied_times))
                info_text.append(f"Occupied: avg {avg_formatted}, max {max_formatted}")
        else:
            info_text.append(f"Total spaces: {len(controller.parking_spaces)}")

        info_text.append("Keys: D=Debug, E=Edit, R=Delete, U=Universal, S=Save, C=Clear, Q=Quit")

        for i, text in enumerate(info_text):
            cv2.putText(
                frame,
                text,
                (10, 30 + i * 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
            )
            cv2.putText(
                frame,
                text,
                (10, 30 + i * 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 0),
                1,
            )

        cv2.imshow("Parking Detection", frame)
        cv2.setMouseCallback(
            "Parking Detection",
            controller.draw_parking_space,
            param={"detections": detections},
        )

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            print("Exiting...")
            break
        if key == ord("d"):
            enabled = controller.toggle_mode("debug")
            print(f"Debug: {'ON' if enabled else 'OFF'}")
        elif key == ord("e"):
            enabled = controller.toggle_mode("edit")
            print(f"Edit: {'ON' if enabled else 'OFF'}")
        elif key == ord("r"):
            enabled = controller.toggle_mode("delete")
            print(f"Delete: {'ON' if enabled else 'OFF'}")
        elif key == ord("s"):
            save_parking_spaces(controller.parking_spaces, PARKING_FILE)
            print("Saved")
        elif key == ord("u"):
            universal_detection = not universal_detection
            state_manager.clear()
            print(f"Detection: {'Universal' if universal_detection else 'Cars only'}")
        elif key == ord("c"):
            controller.reset_modes()
            state_manager.clear()
            print("Reset")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
