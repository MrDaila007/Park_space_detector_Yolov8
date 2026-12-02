import json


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
