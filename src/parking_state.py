import time

from parking_geometry import calculate_max_overlap


def format_time(seconds):
    """Format a duration for display (seconds, minutes, hours, days)."""
    if seconds < 60:
        return f"{seconds:.0f}s"
    if seconds < 3600:
        return f"{seconds / 60:.1f}m"
    if seconds < 86400:
        return f"{seconds / 3600:.1f}h"

    days = int(seconds // 86400)
    remaining_hours = (seconds % 86400) / 3600
    if remaining_hours > 0:
        return f"{days}d {remaining_hours:.1f}h"
    return f"{days}d"


class ParkingStateManager:
    def __init__(self, clock=time.time):
        self.clock = clock
        self.uncertainty_tracking = {}
        self.free_time_tracking = {}
        self.occupied_time_tracking = {}
        self.detection_history = {}
        self.frequent_detection_tracking = {}

    def clear(self):
        self.uncertainty_tracking.clear()
        self.free_time_tracking.clear()
        self.occupied_time_tracking.clear()
        self.detection_history.clear()
        self.frequent_detection_tracking.clear()

    def check_frequent_detections(self, space_id, current_time, threshold, window):
        if space_id not in self.detection_history:
            self.detection_history[space_id] = []

        self.detection_history[space_id].append(current_time)
        cutoff_time = current_time - window
        self.detection_history[space_id] = [
            timestamp for timestamp in self.detection_history[space_id]
            if timestamp > cutoff_time
        ]
        return len(self.detection_history[space_id]) >= threshold

    def check_parking_spaces(
        self,
        parking_spaces,
        detections,
        tracked_objects,
        threshold,
        uncertainty_threshold,
        universal_detection,
        uncertainty_tracking,
        uncertainty_time_threshold,
        free_time_tracking,
        occupied_time_tracking,
        frequent_detection_threshold,
        frequent_detection_window,
        space_ids=None,
    ):
        if space_ids is None:
            space_ids = list(range(len(parking_spaces)))
        if len(space_ids) != len(parking_spaces):
            raise ValueError("space_ids must match parking_spaces")

        current_time = self.clock()
        states = []

        for space_id, space in zip(space_ids, parking_spaces):
            max_overlap_ratio, best_object_class = calculate_max_overlap(
                space, detections, tracked_objects, universal_detection
            )

            if max_overlap_ratio >= threshold:
                state = "occupied"
                uncertainty_tracking.pop(space_id, None)
                free_time_tracking.pop(space_id, None)
                self.detection_history.pop(space_id, None)

                if space_id not in occupied_time_tracking:
                    occupied_time_tracking[space_id] = {
                        "occupied_start_time": current_time,
                        "total_occupied_time": 0.0,
                    }
                else:
                    time_since_last_update = current_time - occupied_time_tracking[space_id]["occupied_start_time"]
                    occupied_time_tracking[space_id]["total_occupied_time"] += time_since_last_update
                    occupied_time_tracking[space_id]["occupied_start_time"] = current_time
            elif max_overlap_ratio >= uncertainty_threshold:
                has_frequent_detections = self.check_frequent_detections(
                    space_id,
                    current_time,
                    frequent_detection_threshold,
                    frequent_detection_window,
                )

                if space_id not in uncertainty_tracking:
                    uncertainty_tracking[space_id] = {
                        "start_time": current_time,
                        "last_area": max_overlap_ratio,
                        "object_class": best_object_class,
                    }
                    state = "uncertain"
                else:
                    uncertainty_tracking[space_id]["last_area"] = max_overlap_ratio
                    uncertainty_tracking[space_id]["object_class"] = best_object_class
                    time_in_uncertainty = current_time - uncertainty_tracking[space_id]["start_time"]
                    if time_in_uncertainty >= uncertainty_time_threshold:
                        state = "uncertain_occupied"
                    else:
                        state = "uncertain"

                if has_frequent_detections:
                    state = "frequent_detection"

                free_time_tracking.pop(space_id, None)
                occupied_time_tracking.pop(space_id, None)
            else:
                state = "free"
                uncertainty_tracking.pop(space_id, None)
                occupied_time_tracking.pop(space_id, None)
                self.detection_history.pop(space_id, None)

                if space_id not in free_time_tracking:
                    free_time_tracking[space_id] = {
                        "free_start_time": current_time,
                        "total_free_time": 0.0,
                    }
                else:
                    time_since_last_update = current_time - free_time_tracking[space_id]["free_start_time"]
                    free_time_tracking[space_id]["total_free_time"] += time_since_last_update
                    free_time_tracking[space_id]["free_start_time"] = current_time

            states.append(state)

        return states


default_manager = ParkingStateManager()
uncertainty_tracking = default_manager.uncertainty_tracking
free_time_tracking = default_manager.free_time_tracking
occupied_time_tracking = default_manager.occupied_time_tracking
detection_history = default_manager.detection_history
frequent_detection_tracking = default_manager.frequent_detection_tracking


def check_frequent_detections(space_idx, current_time, threshold, window):
    return default_manager.check_frequent_detections(space_idx, current_time, threshold, window)


def check_parking_spaces(
    parking_spaces,
    detections,
    tracked_objects,
    threshold,
    uncertainty_threshold,
    universal_detection,
    uncertainty_tracking,
    uncertainty_time_threshold,
    free_time_tracking,
    occupied_time_tracking,
    frequent_detection_threshold,
    frequent_detection_window,
    space_ids=None,
):
    return default_manager.check_parking_spaces(
        parking_spaces,
        detections,
        tracked_objects,
        threshold,
        uncertainty_threshold,
        universal_detection,
        uncertainty_tracking,
        uncertainty_time_threshold,
        free_time_tracking,
        occupied_time_tracking,
        frequent_detection_threshold,
        frequent_detection_window,
        space_ids,
    )
