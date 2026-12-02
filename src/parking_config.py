import copy
import json
import math
import os
import tempfile

from parking_geometry import filter_valid_parking_spaces


DEFAULT_CONFIG = {
    "video": None,
    "model": None,
    "universal_detection": True,
    "occupancy_threshold": 0.6,
    "uncertainty_threshold": 0.3,
    "confidence_threshold": 0.25,
    "uncertainty_time_threshold": 3.0,
    "frequent_detection_threshold": 10,
    "frequent_detection_window": 10.0,
    "tracked_objects": [2, 67],
    "force_cpu": False,
    "device": "auto",
}


class ConfigError(ValueError):
    pass


def _atomic_write_json(data, file, *, indent=None):
    path = os.path.abspath(os.fspath(file))
    directory = os.path.dirname(path)
    os.makedirs(directory, exist_ok=True)
    descriptor, temporary_path = tempfile.mkstemp(
        dir=directory,
        prefix=f".{os.path.basename(path)}.",
        suffix=".tmp",
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(data, stream, ensure_ascii=False, indent=indent)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_path, path)
    except Exception:
        try:
            os.unlink(temporary_path)
        except FileNotFoundError:
            pass
        raise


def save_parking_spaces(spaces, file):
    _atomic_write_json(spaces, file)


def load_parking_spaces(file):
    try:
        with open(file, "r", encoding="utf-8") as stream:
            spaces = json.load(stream)
    except FileNotFoundError:
        return []
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ConfigError(f"Invalid parking spaces JSON in {file}: {exc}") from exc

    if not isinstance(spaces, list):
        raise ConfigError(f"Parking spaces JSON in {file} must be a list")
    return filter_valid_parking_spaces(spaces)


def save_config(config, file):
    _atomic_write_json(config, file, indent=2)


def validate_config(config):
    if not isinstance(config, dict):
        raise ConfigError("Configuration must be a JSON object")

    def number(name):
        value = config.get(name, DEFAULT_CONFIG[name])
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ConfigError(f"{name} must be a finite number")
        return value

    occupancy_threshold = number("occupancy_threshold")
    uncertainty_threshold = number("uncertainty_threshold")
    confidence_threshold = number("confidence_threshold")
    if not 0 <= uncertainty_threshold <= occupancy_threshold <= 1:
        raise ConfigError(
            "Thresholds must satisfy 0 <= uncertainty_threshold <= occupancy_threshold <= 1"
        )
    if not 0 <= confidence_threshold <= 1:
        raise ConfigError("confidence_threshold must be between 0 and 1")

    for name in ("uncertainty_time_threshold", "frequent_detection_window"):
        if number(name) <= 0:
            raise ConfigError(f"{name} must be positive")

    frequent_threshold = config.get(
        "frequent_detection_threshold", DEFAULT_CONFIG["frequent_detection_threshold"]
    )
    if (
        isinstance(frequent_threshold, bool)
        or not isinstance(frequent_threshold, int)
        or frequent_threshold <= 0
    ):
        raise ConfigError("frequent_detection_threshold must be a positive integer")

    tracked_objects = config.get("tracked_objects", DEFAULT_CONFIG["tracked_objects"])
    if not isinstance(tracked_objects, list) or any(
        isinstance(class_id, bool) or not isinstance(class_id, int) or class_id < 0
        for class_id in tracked_objects
    ):
        raise ConfigError("tracked_objects must be a list of non-negative integer class IDs")

    device = config.get("device", DEFAULT_CONFIG["device"])
    if device not in ("auto", "cpu", "cuda"):
        raise ConfigError("device must be one of: auto, cpu, cuda")

    if not isinstance(config.get("universal_detection", True), bool):
        raise ConfigError("universal_detection must be a boolean")
    if not isinstance(config.get("force_cpu", False), bool):
        raise ConfigError("force_cpu must be a boolean")

    return config


def load_config(file):
    try:
        with open(file, "r", encoding="utf-8") as stream:
            loaded = json.load(stream)
    except FileNotFoundError:
        config = copy.deepcopy(DEFAULT_CONFIG)
        save_config(config, file)
        return config
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ConfigError(f"Invalid config JSON in {file}: {exc}") from exc

    if not isinstance(loaded, dict):
        raise ConfigError("Configuration must be a JSON object")
    config = copy.deepcopy(DEFAULT_CONFIG)
    config.update(loaded)
    return validate_config(config)


def get_device(config):
    """Resolve the compute device for the YOLO model from config."""
    force_cpu = config.get("force_cpu", False)
    device_setting = config.get("device", "auto")

    if force_cpu:
        print("🔧 Forcing CPU (force_cpu=true)")
        return "cpu"

    import torch

    if device_setting in ["cuda", "cpu"]:
        if device_setting == "cuda" and not torch.cuda.is_available():
            print("⚠️ CUDA requested but not available. Falling back to CPU.")
            return "cpu"
        print(f"🔧 Using device: {device_setting.upper()} (device setting)")
        return device_setting

    if torch.cuda.is_available():
        try:
            test_tensor = torch.tensor([1.0]).cuda()
            del test_tensor
            return "cuda"
        except Exception:
            print("⚠️ CUDA detected but not working. Falling back to CPU.")
            return "cpu"

    print("ℹ️ CUDA not available. Using CPU.")
    return "cpu"
