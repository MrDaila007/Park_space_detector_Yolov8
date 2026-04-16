import cv2
import numpy as np
import json
import time
import os
import torch
from ultralytics import YOLO

# Path configuration
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # Parent of src/
CONFIG_DIR = os.path.join(BASE_DIR, "config")
DATA_DIR = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "models")

# Create directories if missing
os.makedirs(CONFIG_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

# Configuration file paths
PARKING_FILE = os.path.join(DATA_DIR, "parking_spaces.json")
CONFIG_FILE = os.path.join(CONFIG_DIR, "settings.json")
MODEL_FILE = os.path.join(MODELS_DIR, "yolov8n.pt")

def get_device(config):
    """
    Resolve the compute device for the YOLO model from config.
    Returns 'cuda' when available, otherwise 'cpu'.
    """
    force_cpu = config.get("force_cpu", False)
    device_setting = config.get("device", "auto")

    # Force CPU
    if force_cpu:
        print("🔧 Forcing CPU (force_cpu=true)")
        return 'cpu'

    # Explicit device
    if device_setting in ['cuda', 'cpu']:
        if device_setting == 'cuda' and not torch.cuda.is_available():
            print("⚠️ CUDA requested but not available. Falling back to CPU.")
            return 'cpu'
        print(f"🔧 Using device: {device_setting.upper()} (device setting)")
        return device_setting

    # Auto-detect
    if torch.cuda.is_available():
        try:
            # Verify CUDA actually works
            test_tensor = torch.tensor([1.0]).cuda()
            del test_tensor
            return 'cuda'
        except Exception:
            print("⚠️ CUDA detected but not working. Falling back to CPU.")
            return 'cpu'
    else:
        print("ℹ️ CUDA not available. Using CPU.")
        return 'cpu'

# Debug mode flag
debug_mode = False
# Parking space edit mode
edit_mode = False
# Parking space delete mode
delete_mode = False
# Universal detection (all object classes)
universal_detection = True
# Occupancy threshold (intersection ratio 0.0–1.0)
occupancy_threshold = 0.6
# Uncertainty band threshold (between occupied and free)
uncertainty_threshold = 0.3
# Seconds in uncertainty before treating as probably occupied
uncertainty_time_threshold = 3.0

# Frequent-detection settings
frequent_detection_threshold = 10  # Number of hits
frequent_detection_window = 10.0   # Time window in seconds

# COCO class IDs to consider (cars-only mode)
tracked_objects = [2, 67]  # 2=car, 67=cell phone
# Manual parking polygon drawing
parking_spaces = []
current_parking_space = []
drawing = False
# Index of space being edited
editing_space_index = -1

# Tracks time spent in uncertain overlap state
# Format: {space_index: {'start_time': timestamp, 'last_area': float}}
uncertainty_tracking = {}

# Tracks cumulative free time per space
# Format: {space_index: {'free_start_time': timestamp, 'total_free_time': float}}
free_time_tracking = {}

# Tracks cumulative occupied time per space
# Format: {space_index: {'occupied_start_time': timestamp, 'total_occupied_time': float}}
occupied_time_tracking = {}

# Recent detection timestamps per space (frequent hits)
# Format: {space_index: [timestamps]}
detection_history = {}

# Frequent-detection state per space
# Format: {space_index: {'frequent_detection': bool, 'last_check': timestamp}}
frequent_detection_tracking = {}

def format_time(seconds):
    """
    Format a duration for display (seconds, minutes, hours, days).
    :param seconds: duration in seconds
    :return: formatted string
    """
    if seconds < 60:
        return f"{seconds:.0f}s"
    elif seconds < 3600:  # Under one hour
        minutes = seconds / 60
        return f"{minutes:.1f}m"
    elif seconds < 86400:  # Under one day
        hours = seconds / 3600
        return f"{hours:.1f}h"
    else:  # One day or more
        days = int(seconds // 86400)
        remaining_hours = (seconds % 86400) / 3600
        if remaining_hours > 0:
            return f"{days}d {remaining_hours:.1f}h"
        else:
            return f"{days}d"

def save_parking_spaces(spaces, file):
    with open(file, "w") as f:
        json.dump(spaces, f)

def load_parking_spaces(file):
    try:
        with open(file, "r") as f:
            return json.load(f)
    except FileNotFoundError:
        return []

def save_config(config, file):
    with open(file, "w") as f:
        json.dump(config, f, indent=2)

def load_config(file):
    default_config = {
        "universal_detection": True,
        "occupancy_threshold": 0.6,
        "uncertainty_threshold": 0.3,
        "uncertainty_time_threshold": 3.0,
        "frequent_detection_threshold": 10,
        "frequent_detection_window": 10.0,
        "tracked_objects": [2, 67]
    }
    try:
        with open(file, "r") as f:
            return json.load(f)
    except FileNotFoundError:
        save_config(default_config, file)
        return default_config

def check_frequent_detections(space_idx, current_time, threshold, window):
    """
    Return True if a space has enough detections inside the time window.
    :param space_idx: parking space index
    :param current_time: current timestamp
    :param threshold: minimum number of hits
    :param window: sliding window length in seconds
    :return: True when frequent detections are detected
    """
    if space_idx not in detection_history:
        detection_history[space_idx] = []

    # Append current time
    detection_history[space_idx].append(current_time)

    # Drop timestamps outside the window
    cutoff_time = current_time - window
    detection_history[space_idx] = [t for t in detection_history[space_idx] if t > cutoff_time]

    # Count hits in window
    return len(detection_history[space_idx]) >= threshold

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

def draw_parking_space(event, x, y, flags, param):
    global drawing, current_parking_space, parking_spaces, tracked_objects, debug_mode, edit_mode, delete_mode, editing_space_index

    if debug_mode:
        # Click detections to add their class IDs to the tracker list
        if event == cv2.EVENT_LBUTTONDOWN:
            for det in param.get('detections', []):
                x1, y1, x2, y2, conf, cls = det
                if x1 <= x <= x2 and y1 <= y <= y2:
                    tracked_objects.append(int(cls))
                    print(f"Added class {int(cls)} to tracked objects")
            return
    elif delete_mode:
        if event == cv2.EVENT_LBUTTONDOWN:
            for i, space in enumerate(parking_spaces):
                if len(space) == 4 and point_in_polygon((x, y), space):
                    del parking_spaces[i]
                    print(f"Space {i} removed")
                    break
    elif edit_mode:
        if event == cv2.EVENT_LBUTTONDOWN:
            if editing_space_index == -1:
                # Pick a space to edit
                for i, space in enumerate(parking_spaces):
                    if len(space) == 4 and point_in_polygon((x, y), space):
                        editing_space_index = i
                        current_parking_space = space.copy()
                        print(f"Editing space {i}")
                        break
            else:
                # Redefine corners for the selected space
                if len(current_parking_space) < 4:
                    current_parking_space.append((x, y))
                if len(current_parking_space) == 4:
                    parking_spaces[editing_space_index] = current_parking_space.copy()
                    print(f"Space {editing_space_index} updated")
                    current_parking_space = []
                    editing_space_index = -1
    else:
        # Default: define new parking polygons
        if event == cv2.EVENT_LBUTTONDOWN:
            if len(current_parking_space) < 4:
                current_parking_space.append((x, y))
            if len(current_parking_space) == 4:
                parking_spaces.append(current_parking_space)
                print(f"Space {len(parking_spaces)-1} created")
                current_parking_space = []


def check_parking_spaces(parking_spaces, detections, tracked_objects, threshold, uncertainty_threshold, universal_detection, uncertainty_tracking, uncertainty_time_threshold, free_time_tracking, occupied_time_tracking, frequent_detection_threshold, frequent_detection_window):
    """
    Classify each parking space using overlap ratios, uncertainty timing, and frequent hits.
    :param parking_spaces: list of spaces, each a list of 4 corner points
    :param detections: detections as [x1, y1, x2, y2, conf, cls]
    :param tracked_objects: class IDs used when universal_detection is False
    :param threshold: occupied overlap ratio (0.0–1.0)
    :param uncertainty_threshold: lower bound for uncertain overlap (0.0–1.0)
    :param universal_detection: if True, use all classes; else filter by tracked_objects
    :param uncertainty_tracking: dict tracking uncertain state per space
    :param uncertainty_time_threshold: seconds before uncertain_occupied
    :param free_time_tracking: dict tracking free durations
    :param occupied_time_tracking: dict tracking occupied durations
    :param frequent_detection_threshold: hit count for frequent_detection
    :param frequent_detection_window: window length in seconds
    :return: list of states ('occupied', 'free', 'uncertain', 'frequent_detection', etc.)
    """
    current_time = time.time()
    states = []

    for space_idx, space in enumerate(parking_spaces):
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
                # Skip on intersection errors
                continue

        if max_overlap_ratio >= threshold:
            state = 'occupied'
            if space_idx in uncertainty_tracking:
                del uncertainty_tracking[space_idx]
            if space_idx in free_time_tracking:
                del free_time_tracking[space_idx]
            if space_idx in detection_history:
                del detection_history[space_idx]

            if space_idx not in occupied_time_tracking:
                occupied_time_tracking[space_idx] = {
                    'occupied_start_time': current_time,
                    'total_occupied_time': 0.0
                }
            else:
                time_since_last_update = current_time - occupied_time_tracking[space_idx]['occupied_start_time']
                occupied_time_tracking[space_idx]['total_occupied_time'] += time_since_last_update
                occupied_time_tracking[space_idx]['occupied_start_time'] = current_time
        elif max_overlap_ratio >= uncertainty_threshold:
            has_frequent_detections = check_frequent_detections(space_idx, current_time, frequent_detection_threshold, frequent_detection_window)

            if space_idx not in uncertainty_tracking:
                uncertainty_tracking[space_idx] = {
                    'start_time': current_time,
                    'last_area': max_overlap_ratio,
                    'object_class': best_object_class
                }
                state = 'uncertain'
            else:
                uncertainty_tracking[space_idx]['last_area'] = max_overlap_ratio
                uncertainty_tracking[space_idx]['object_class'] = best_object_class

                time_in_uncertainty = current_time - uncertainty_tracking[space_idx]['start_time']
                if time_in_uncertainty >= uncertainty_time_threshold:
                    state = 'uncertain_occupied'
                else:
                    state = 'uncertain'

            if has_frequent_detections:
                state = 'frequent_detection'

            if space_idx in free_time_tracking:
                del free_time_tracking[space_idx]
            if space_idx in occupied_time_tracking:
                del occupied_time_tracking[space_idx]
        else:
            state = 'free'
            if space_idx in uncertainty_tracking:
                del uncertainty_tracking[space_idx]
            if space_idx in occupied_time_tracking:
                del occupied_time_tracking[space_idx]
            if space_idx in detection_history:
                del detection_history[space_idx]

            if space_idx not in free_time_tracking:
                free_time_tracking[space_idx] = {
                    'free_start_time': current_time,
                    'total_free_time': 0.0
                }
            else:
                time_since_last_update = current_time - free_time_tracking[space_idx]['free_start_time']
                free_time_tracking[space_idx]['total_free_time'] += time_since_last_update
                free_time_tracking[space_idx]['free_start_time'] = current_time

        states.append(state)

    return states


def main():
    global debug_mode, edit_mode, delete_mode, editing_space_index, current_parking_space
    global parking_spaces, tracked_objects, universal_detection
    global occupancy_threshold, uncertainty_threshold, uncertainty_time_threshold
    global frequent_detection_threshold, frequent_detection_window

    config = load_config(CONFIG_FILE)
    universal_detection = config.get("universal_detection", True)
    occupancy_threshold = config.get("occupancy_threshold", 0.6)
    uncertainty_threshold = config.get("uncertainty_threshold", 0.3)
    uncertainty_time_threshold = config.get("uncertainty_time_threshold", 3.0)
    frequent_detection_threshold = config.get("frequent_detection_threshold", 10)
    frequent_detection_window = config.get("frequent_detection_window", 10.0)
    tracked_objects = config.get("tracked_objects", [2, 67])

    device = get_device(config)

    model = YOLO(MODEL_FILE, verbose=False)
    model.to(device)

    parking_spaces = load_parking_spaces(PARKING_FILE)

    video_path = '/path/to/your/video.mp4'
    # video_path = 'http://<camera-host>/webcam/?action=stream'
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print("Failed to open video stream.")
        exit(1)

    cv2.namedWindow("Parking Detection")
    cv2.setMouseCallback("Parking Detection", draw_parking_space)

    while True:
        ret, frame = cap.read()
        if not ret:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            continue
    
        results = model(frame, verbose=False)
        detections = results[0].boxes.data.cpu().numpy() if results[0].boxes else []
    
        space_states = []
    
        if debug_mode:
            for det in detections:
                x1, y1, x2, y2, conf, cls = map(int, det[:6])
                label = f"{model.names[cls]} {conf:.2f}"
                color = (255, 255, 0) if cls in tracked_objects else (0, 255, 255)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    
        if not debug_mode:
            space_states = check_parking_spaces(parking_spaces, detections, tracked_objects,
                                              occupancy_threshold, uncertainty_threshold,
                                              universal_detection, uncertainty_tracking,
                                              uncertainty_time_threshold, free_time_tracking,
                                              occupied_time_tracking, frequent_detection_threshold,
                                              frequent_detection_window)
    
            for i, space in enumerate(parking_spaces):
                if len(space) == 4:
                    pts = np.array(space, np.int32).reshape((-1, 1, 2))
    
                    if edit_mode and i == editing_space_index:
                        color = (255, 0, 255)  # Magenta: space being edited
                        label = "EDITING"
                    elif delete_mode:
                        color = (0, 165, 255)  # Orange: delete mode
                        label = "DELETE"
                    else:
                        if space_states[i] == 'occupied':
                            color = (0, 0, 255)  # Red: occupied
                            if i in occupied_time_tracking:
                                current_occupied_time = time.time() - occupied_time_tracking[i]['occupied_start_time']
                                total_occupied_time = occupied_time_tracking[i]['total_occupied_time'] + current_occupied_time
                                formatted_time = format_time(total_occupied_time)
                                label = f"Occupied ({formatted_time})"
                            else:
                                label = "Occupied"
                        elif space_states[i] == 'frequent_detection':
                            color = (255, 0, 255)  # Magenta: frequent hits
                            if i in detection_history:
                                detections_count = len(detection_history[i])
                                label = f"Frequent ({detections_count})"
                            else:
                                label = "Frequent Detection"
                        elif space_states[i] == 'uncertain_occupied':
                            color = (0, 100, 255)  # Orange-red: probably occupied
                            label = "Probably Occupied"
                        elif space_states[i] == 'uncertain':
                            color = (0, 255, 255)  # Yellow: uncertain
                            if i in uncertainty_tracking:
                                time_in_uncertainty = time.time() - uncertainty_tracking[i]['start_time']
                                label = f"Uncertain ({time_in_uncertainty:.1f}s)"
                            else:
                                label = "Uncertain"
                        else:  # 'free'
                            color = (0, 255, 0)  # Green: free
                            if i in free_time_tracking:
                                current_free_time = time.time() - free_time_tracking[i]['free_start_time']
                                total_free_time = free_time_tracking[i]['total_free_time'] + current_free_time
                                formatted_time = format_time(total_free_time)
                                label = f"Free ({formatted_time})"
                            else:
                                label = "Free"
    
                    cv2.polylines(frame, [pts], isClosed=True, color=color, thickness=2)
                    cv2.putText(frame, label, (space[0][0], space[0][1] - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    
        if edit_mode and current_parking_space:
            for i, point in enumerate(current_parking_space):
                cv2.circle(frame, point, 5, (255, 0, 255), -1)
                cv2.putText(frame, str(i+1), (point[0]+10, point[1]-10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 2)
            if len(current_parking_space) > 1:
                pts = np.array(current_parking_space, np.int32).reshape((-1, 1, 2))
                cv2.polylines(frame, [pts], isClosed=False, color=(255, 0, 255), thickness=2)
    
        if not debug_mode and not edit_mode and not delete_mode and current_parking_space:
            for i, point in enumerate(current_parking_space):
                cv2.circle(frame, point, 5, (0, 255, 255), -1)
                cv2.putText(frame, str(i+1), (point[0]+10, point[1]-10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
            if len(current_parking_space) > 1:
                pts = np.array(current_parking_space, np.int32).reshape((-1, 1, 2))
                cv2.polylines(frame, [pts], isClosed=False, color=(0, 255, 255), thickness=2)
    
        info_text = []
        if debug_mode:
            info_text.append("DEBUG MODE - Click on objects to track")
        elif edit_mode:
            info_text.append("EDIT MODE - Click on parking space to edit")
            if editing_space_index != -1:
                info_text.append(f"Editing space {editing_space_index}")
        elif delete_mode:
            info_text.append("DELETE MODE - Click on parking space to delete")
        else:
            info_text.append("NORMAL MODE - Click to create parking spaces")
    
        detection_mode = "Universal (All Objects)" if universal_detection else "Cars Only"
        info_text.append(f"Detection: {detection_mode}")
        info_text.append(f"Device: {device.upper()}")
        info_text.append(f"Occupancy threshold: {occupancy_threshold*100:.0f}%")
        info_text.append(f"Uncertainty threshold: {uncertainty_threshold*100:.0f}%")
    
        if not debug_mode and space_states:
            occupied_count = sum(1 for state in space_states if state == 'occupied')
            uncertain_count = sum(1 for state in space_states if state in ['uncertain', 'uncertain_occupied'])
            frequent_count = sum(1 for state in space_states if state == 'frequent_detection')
            free_count = sum(1 for state in space_states if state == 'free')
            info_text.append(f"Spaces: {occupied_count} occupied, {uncertain_count} uncertain, {frequent_count} frequent, {free_count} free")
    
            current_time = time.time()
            free_times = []
            occupied_times = []
    
            if free_time_tracking:
                for space_idx, tracking_data in free_time_tracking.items():
                    if space_idx < len(space_states) and space_states[space_idx] == 'free':
                        current_free_time = current_time - tracking_data['free_start_time']
                        total_free_time = tracking_data['total_free_time'] + current_free_time
                        free_times.append(total_free_time)
    
            if occupied_time_tracking:
                for space_idx, tracking_data in occupied_time_tracking.items():
                    if space_idx < len(space_states) and space_states[space_idx] == 'occupied':
                        current_occupied_time = current_time - tracking_data['occupied_start_time']
                        total_occupied_time = tracking_data['total_occupied_time'] + current_occupied_time
                        occupied_times.append(total_occupied_time)
    
            if free_times:
                avg_free_time = sum(free_times) / len(free_times)
                max_free_time = max(free_times)
                avg_formatted = format_time(avg_free_time)
                max_formatted = format_time(max_free_time)
                info_text.append(f"Free: avg {avg_formatted}, max {max_formatted}")
    
            if occupied_times:
                avg_occupied_time = sum(occupied_times) / len(occupied_times)
                max_occupied_time = max(occupied_times)
                avg_formatted = format_time(avg_occupied_time)
                max_formatted = format_time(max_occupied_time)
                info_text.append(f"Occupied: avg {avg_formatted}, max {max_formatted}")
        else:
            info_text.append(f"Total spaces: {len(parking_spaces)}")
    
        info_text.append("Keys: D=Debug, E=Edit, R=Delete, U=Universal, S=Save, C=Clear, Q=Quit")
    
        y_offset = 30
        for i, text in enumerate(info_text):
            cv2.putText(frame, text, (10, y_offset + i * 25),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(frame, text, (10, y_offset + i * 25),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
    
        cv2.imshow("Parking Detection", frame)
        cv2.setMouseCallback("Parking Detection", draw_parking_space, param={'detections': detections})
    
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            print("Exiting...")
            break
        elif key == ord("d"):
            debug_mode = not debug_mode
            edit_mode = False
            delete_mode = False
            editing_space_index = -1
            current_parking_space = []
            print(f"Debug: {'ON' if debug_mode else 'OFF'}")
        elif key == ord("e"):
            edit_mode = not edit_mode
            debug_mode = False
            delete_mode = False
            editing_space_index = -1
            current_parking_space = []
            print(f"Edit: {'ON' if edit_mode else 'OFF'}")
        elif key == ord("r"):
            delete_mode = not delete_mode
            debug_mode = False
            edit_mode = False
            editing_space_index = -1
            current_parking_space = []
            print(f"Delete: {'ON' if delete_mode else 'OFF'}")
        elif key == ord("s"):
            save_parking_spaces(parking_spaces, PARKING_FILE)
            print("Saved")
        elif key == ord("u"):
            universal_detection = not universal_detection
            uncertainty_tracking.clear()
            free_time_tracking.clear()
            occupied_time_tracking.clear()
            detection_history.clear()
            frequent_detection_tracking.clear()
            print(f"Detection: {'Universal' if universal_detection else 'Cars only'}")
        elif key == ord("c"):
            debug_mode = False
            edit_mode = False
            delete_mode = False
            editing_space_index = -1
            current_parking_space = []
            uncertainty_tracking.clear()
            free_time_tracking.clear()
            occupied_time_tracking.clear()
            detection_history.clear()
            frequent_detection_tracking.clear()
            print("Reset")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
