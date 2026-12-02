import argparse
import os
import sys
import time
from urllib.parse import urlsplit

import cv2
import numpy as np

from parking_config import (
    ConfigError,
    get_device,
    load_config,
    load_parking_spaces,
    save_config,
    save_parking_spaces,
)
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


NETWORK_SCHEMES = frozenset({"http", "https", "rtsp", "rtmp", "tcp", "udp"})
DEFAULT_RECONNECT_ATTEMPTS = 3
DEFAULT_RECONNECT_BACKOFF = 1.0


class VideoReader:
    def __init__(
        self,
        source,
        capture_factory=None,
        sleep=time.sleep,
        reconnect_attempts=DEFAULT_RECONNECT_ATTEMPTS,
        reconnect_backoff=DEFAULT_RECONNECT_BACKOFF,
    ):
        self.source = source
        self.capture_factory = capture_factory or cv2.VideoCapture
        self.sleep = sleep
        self.reconnect_attempts = reconnect_attempts
        self.reconnect_backoff = reconnect_backoff
        self.cap = None
        self.is_stream = isinstance(source, int) or urlsplit(str(source)).scheme.lower() in NETWORK_SCHEMES

    def _replace_capture(self):
        self.close()
        self.cap = self.capture_factory(self.source)

    def _reconnect(self, read_frame):
        for attempt in range(self.reconnect_attempts):
            self.sleep(self.reconnect_backoff * (2**attempt))
            self._replace_capture()
            if not self.cap.isOpened():
                continue
            if not read_frame:
                return True, None
            ret, frame = self.cap.read()
            if ret:
                return True, frame
        return False, None

    def open(self):
        self._replace_capture()
        if self.cap.isOpened():
            return True
        if not self.is_stream:
            return False
        return self._reconnect(read_frame=False)[0]

    def read(self):
        if self.cap is None:
            raise RuntimeError("Video source is not open")
        ret, frame = self.cap.read()
        if ret:
            return True, frame
        if not self.is_stream:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            return False, None
        return self._reconnect(read_frame=True)

    def close(self):
        if self.cap is not None:
            self.cap.release()
            self.cap = None


def parse_video_source(value):
    if isinstance(value, bool):
        raise ConfigError("video source must be a file, URL, or non-negative camera index")
    if isinstance(value, int):
        if value < 0:
            raise ConfigError("camera index must be non-negative")
        return value
    if not isinstance(value, str) or not value.strip():
        raise ConfigError("video source must be a file, URL, or non-negative camera index")
    value = value.strip()
    if value.isdecimal():
        return int(value)
    return value


def build_argument_parser():
    parser = argparse.ArgumentParser(description="YOLOv8 parking space detector")
    parser.add_argument("--video", help="video file, stream URL, or camera index (for example, 0)")
    parser.add_argument("--config", default=CONFIG_FILE, help=f"settings JSON (default: {CONFIG_FILE})")
    parser.add_argument("--model", help=f"YOLO weights (default: {MODEL_FILE})")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), help="inference device")
    return parser


def main(argv=None):
    parser = build_argument_parser()
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config)
        source_value = args.video if args.video is not None else config.get("video")
        if source_value is None:
            parser.error("no video source: pass --video or set \"video\" in the config")
        video_source = parse_video_source(source_value)
    except (ConfigError, OSError) as exc:
        parser.error(str(exc))

    config["video"] = video_source
    config["model"] = args.model or config.get("model") or MODEL_FILE
    if args.device is not None:
        config["device"] = args.device
        config["force_cpu"] = args.device == "cpu"

    universal_detection = config["universal_detection"]
    occupancy_threshold = config["occupancy_threshold"]
    uncertainty_threshold = config["uncertainty_threshold"]
    confidence_threshold = config["confidence_threshold"]
    uncertainty_time_threshold = config["uncertainty_time_threshold"]
    frequent_detection_threshold = config["frequent_detection_threshold"]
    frequent_detection_window = config["frequent_detection_window"]
    tracked_objects = config["tracked_objects"]

    reader = None
    try:
        device = get_device(config)

        from ultralytics import YOLO

        model = YOLO(config["model"], verbose=False)
        model.to(device)

        parking_spaces = load_parking_spaces(PARKING_FILE)
        controller = InteractionController(parking_spaces, tracked_objects)
        state_manager = ParkingStateManager()

        def handle_mouse(event, x, y, flags, param):
            previous_ids = set(controller.space_ids)
            controller.draw_parking_space(event, x, y, flags, param)
            for removed_id in previous_ids.difference(controller.space_ids):
                state_manager.remove_space(removed_id)

        reader = VideoReader(video_source)
        if not reader.open():
            print(f"Failed to open video source: {video_source}", file=sys.stderr)
            return 1

        cv2.namedWindow("Parking Detection")
        cv2.setMouseCallback("Parking Detection", handle_mouse)

        while True:
            ret, frame = reader.read()
            if not ret:
                if reader.is_stream:
                    print(f"Video stream unavailable after reconnect attempts: {video_source}", file=sys.stderr)
                    return 1
                continue

            results = model(frame, verbose=False, conf=confidence_threshold)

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
                    controller.space_ids,
                )

                for i, space in enumerate(controller.parking_spaces):
                    space_id = controller.space_ids[i]
                    if len(space) == 4:
                        pts = np.array(space, np.int32).reshape((-1, 1, 2))

                        if controller.edit_mode and space_id == controller.editing_space_id:
                            color = (255, 0, 255)
                            label = "EDITING"
                        elif controller.delete_mode:
                            color = (0, 165, 255)
                            label = "DELETE"
                        else:
                            if space_states[i] == "occupied":
                                color = (0, 0, 255)
                                if space_id in state_manager.occupied_time_tracking:
                                    current_occupied_time = state_manager.clock() - state_manager.occupied_time_tracking[space_id]["occupied_start_time"]
                                    total_occupied_time = state_manager.occupied_time_tracking[space_id]["total_occupied_time"] + current_occupied_time
                                    label = f"Occupied ({format_time(total_occupied_time)})"
                                else:
                                    label = "Occupied"
                            elif space_states[i] == "frequent_detection":
                                color = (255, 0, 255)
                                if space_id in state_manager.detection_history:
                                    detections_count = len(state_manager.detection_history[space_id])
                                    label = f"Frequent ({detections_count})"
                                else:
                                    label = "Frequent Detection"
                            elif space_states[i] == "uncertain_occupied":
                                color = (0, 100, 255)
                                label = "Probably Occupied"
                            elif space_states[i] == "uncertain":
                                color = (0, 255, 255)
                                if space_id in state_manager.uncertainty_tracking:
                                    time_in_uncertainty = state_manager.clock() - state_manager.uncertainty_tracking[space_id]["start_time"]
                                    label = f"Uncertain ({time_in_uncertainty:.1f}s)"
                                else:
                                    label = "Uncertain"
                            else:
                                color = (0, 255, 0)
                                if space_id in state_manager.free_time_tracking:
                                    current_free_time = state_manager.clock() - state_manager.free_time_tracking[space_id]["free_start_time"]
                                    total_free_time = state_manager.free_time_tracking[space_id]["total_free_time"] + current_free_time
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
                states_by_id = dict(zip(controller.space_ids, space_states))
                free_times = []
                occupied_times = []

                for space_id, tracking_data in state_manager.free_time_tracking.items():
                    if states_by_id.get(space_id) == "free":
                        current_free_time = current_time - tracking_data["free_start_time"]
                        free_times.append(tracking_data["total_free_time"] + current_free_time)

                for space_id, tracking_data in state_manager.occupied_time_tracking.items():
                    if states_by_id.get(space_id) == "occupied":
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
                handle_mouse,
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
                config["tracked_objects"] = list(controller.tracked_objects)
                config["universal_detection"] = universal_detection
                save_config(config, args.config)
                save_parking_spaces(controller.parking_spaces, PARKING_FILE)
                print("Saved config and parking spaces")
            elif key == ord("u"):
                universal_detection = not universal_detection
                state_manager.clear()
                print(f"Detection: {'Universal' if universal_detection else 'Cars only'}")
            elif key == ord("c"):
                controller.reset_modes()
                state_manager.clear()
                print("Reset")

        return 0
    except Exception as exc:
        print(f"Runtime error: {exc}", file=sys.stderr)
        return 1
    finally:
        if reader is not None:
            reader.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    raise SystemExit(main())
