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
    def __init__(self, clock=time.monotonic):
        self.clock = clock
        self.uncertainty_tracking = {}
        self.free_time_tracking = {}
        self.occupied_time_tracking = {}
        self.detection_history = {}
        self.frequent_detection_tracking = {}
        self._tracking_dicts = [
            self.uncertainty_tracking,
            self.free_time_tracking,
            self.occupied_time_tracking,
            self.detection_history,
            self.frequent_detection_tracking,
        ]

    def _register_tracking_dicts(self, *tracking_dicts):
        for tracking in tracking_dicts:
            if not any(tracking is registered for registered in self._tracking_dicts):
                self._tracking_dicts.append(tracking)

    def clear(self):
        for tracking in self._tracking_dicts:
            tracking.clear()

    def remove_space(self, space_id):
        for tracking in self._tracking_dicts:
            tracking.pop(space_id, None)

    def _prune_detection_history(self, space_id, current_time, window):
        if space_id not in self.detection_history:
            return

        cutoff_time = current_time - window
        self.detection_history[space_id] = [
            timestamp for timestamp in self.detection_history[space_id]
            if timestamp > cutoff_time
        ]

    def _update_frequent_detection(
        self, space_id, current_time, is_partial, threshold, window
    ):
        if not is_partial:
            self.frequent_detection_tracking.pop(space_id, None)
            self._prune_detection_history(space_id, current_time, window)
            return False

        if space_id not in self.frequent_detection_tracking:
            self.frequent_detection_tracking[space_id] = True
            return self.check_frequent_detections(
                space_id, current_time, threshold, window
            )

        self._prune_detection_history(space_id, current_time, window)
        return len(self.detection_history.get(space_id, [])) >= threshold

    @staticmethod
    def _update_timer(tracking, space_id, current_time, start_key, total_key):
        if space_id not in tracking:
            tracking[space_id] = {
                start_key: current_time,
                total_key: 0.0,
            }
            return

        tracking_data = tracking[space_id]
        tracking_data[total_key] += current_time - tracking_data[start_key]
        tracking_data[start_key] = current_time

    def check_frequent_detections(self, space_id, current_time, threshold, window):
        if space_id not in self.detection_history:
            self.detection_history[space_id] = []

        self.detection_history[space_id].append(current_time)
        self._prune_detection_history(space_id, current_time, window)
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

        self._register_tracking_dicts(
            uncertainty_tracking, free_time_tracking, occupied_time_tracking
        )
        current_time = self.clock()
        states = []

        for space_id, space in zip(space_ids, parking_spaces):
            max_overlap_ratio, best_object_class = calculate_max_overlap(
                space, detections, tracked_objects, universal_detection
            )
            is_partial = uncertainty_threshold <= max_overlap_ratio < threshold
            has_frequent_detections = self._update_frequent_detection(
                space_id,
                current_time,
                is_partial,
                frequent_detection_threshold,
                frequent_detection_window,
            )

            if max_overlap_ratio >= threshold:
                state = "occupied"
                uncertainty_tracking.pop(space_id, None)
                free_time_tracking.pop(space_id, None)
                self._update_timer(
                    occupied_time_tracking,
                    space_id,
                    current_time,
                    "occupied_start_time",
                    "total_occupied_time",
                )
            elif is_partial:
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
                self._update_timer(
                    free_time_tracking,
                    space_id,
                    current_time,
                    "free_start_time",
                    "total_free_time",
                )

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
