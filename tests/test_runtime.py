import copy
import json
from types import SimpleNamespace

import numpy as np
import pytest

import parking_config as pc
import parking_detector as pd


class FakeCapture:
    def __init__(self, reads=(), opened=True):
        self.reads = list(reads)
        self.opened = opened
        self.released = False
        self.position_writes = []

    def isOpened(self):
        return self.opened

    def read(self):
        if self.reads:
            return self.reads.pop(0)
        return False, None

    def set(self, prop, value):
        self.position_writes.append((prop, value))
        return True

    def release(self):
        self.released = True


class FakeYOLO:
    instances = []
    error = None

    def __init__(self, model_path, verbose=False):
        self.model_path = model_path
        self.verbose = verbose
        self.device = None
        self.calls = []
        self.names = {}
        self.__class__.instances.append(self)

    def to(self, device):
        self.device = device

    def __call__(self, frame, verbose=False, conf=None):
        self.calls.append({"frame": frame, "verbose": verbose, "conf": conf})
        if self.error is not None:
            raise self.error
        return [SimpleNamespace(boxes=None)]


def write_config(path, **overrides):
    config = copy.deepcopy(pc.DEFAULT_CONFIG)
    config.update(overrides)
    path.write_text(json.dumps(config), encoding="utf-8")
    return config


def patch_runtime(monkeypatch, tmp_path, capture, keys):
    FakeYOLO.instances = []
    FakeYOLO.error = None
    parking_file = tmp_path / "spaces.json"
    destroyed = []
    key_presses = iter(keys)

    monkeypatch.setattr(pd, "PARKING_FILE", str(parking_file))
    monkeypatch.setattr(pd, "get_device", lambda config: "cpu")
    monkeypatch.setattr(pd.cv2, "VideoCapture", lambda source: capture)
    monkeypatch.setattr(pd.cv2, "namedWindow", lambda *args: None)
    monkeypatch.setattr(pd.cv2, "setMouseCallback", lambda *args, **kwargs: None)
    monkeypatch.setattr(pd.cv2, "imshow", lambda *args: None)
    monkeypatch.setattr(pd.cv2, "putText", lambda *args: None)
    monkeypatch.setattr(pd.cv2, "polylines", lambda *args, **kwargs: None)
    monkeypatch.setattr(pd.cv2, "waitKey", lambda delay: next(key_presses))
    monkeypatch.setattr(pd.cv2, "destroyAllWindows", lambda: destroyed.append(True))
    monkeypatch.setitem(__import__("sys").modules, "ultralytics", SimpleNamespace(YOLO=FakeYOLO))
    return parking_file, destroyed


def test_cli_overrides_config_and_camera_index(monkeypatch, tmp_path):
    config_path = tmp_path / "settings.json"
    write_config(
        config_path,
        video="config.mp4",
        model="config.pt",
        device="cuda",
        confidence_threshold=0.42,
    )
    capture = FakeCapture([(True, np.zeros((2, 2, 3), dtype=np.uint8))])
    parking_file, destroyed = patch_runtime(monkeypatch, tmp_path, capture, [ord("q")])
    sources = []
    devices = []
    monkeypatch.setattr(pd.cv2, "VideoCapture", lambda source: sources.append(source) or capture)
    monkeypatch.setattr(
        pd,
        "get_device",
        lambda config: devices.append((config["device"], config["force_cpu"])) or "cpu",
    )

    result = pd.main(
        [
            "--video",
            "0",
            "--config",
            str(config_path),
            "--model",
            "cli.pt",
            "--device",
            "cpu",
        ]
    )

    assert result == 0
    assert sources == [0]
    assert devices == [("cpu", True)]
    assert capture.released
    assert destroyed == [True]
    assert not parking_file.exists()
    model = FakeYOLO.instances[0]
    assert model.model_path == "cli.pt"
    assert model.device == "cpu"
    assert model.calls[0]["conf"] == 0.42


def test_video_source_can_come_from_config(monkeypatch, tmp_path):
    config_path = tmp_path / "settings.json"
    write_config(config_path, video=0)
    capture = FakeCapture([(True, np.zeros((2, 2, 3), dtype=np.uint8))])
    patch_runtime(monkeypatch, tmp_path, capture, [ord("q")])
    sources = []
    monkeypatch.setattr(pd.cv2, "VideoCapture", lambda source: sources.append(source) or capture)

    assert pd.main(["--config", str(config_path)]) == 0
    assert sources == [0]


def test_missing_video_source_is_parser_error(tmp_path, capsys):
    config_path = tmp_path / "settings.json"
    write_config(config_path, video=None)

    with pytest.raises(SystemExit) as error:
        pd.main(["--config", str(config_path)])

    assert error.value.code == 2
    assert "no video source" in capsys.readouterr().err


@pytest.mark.parametrize(
    "overrides",
    [
        {"uncertainty_threshold": -0.1},
        {"occupancy_threshold": 1.1},
        {"uncertainty_threshold": 0.8, "occupancy_threshold": 0.6},
        {"confidence_threshold": -0.01},
        {"confidence_threshold": 1.01},
        {"uncertainty_time_threshold": 0},
        {"frequent_detection_window": -1},
        {"frequent_detection_threshold": 0},
        {"frequent_detection_threshold": 1.5},
        {"device": "gpu"},
        {"tracked_objects": [2, "67"]},
        {"tracked_objects": [True]},
        {"confidence_threshold": True},
    ],
)
def test_config_validation_rejects_invalid_values(overrides):
    config = copy.deepcopy(pc.DEFAULT_CONFIG)
    config.update(overrides)

    with pytest.raises(pc.ConfigError):
        pc.validate_config(config)


def test_config_load_merges_new_defaults(tmp_path):
    path = tmp_path / "settings.json"
    path.write_text('{"occupancy_threshold": 0.7}', encoding="utf-8")

    config = pc.load_config(path)

    assert config["occupancy_threshold"] == 0.7
    assert config["confidence_threshold"] == 0.25
    assert config["device"] == "auto"


def test_malformed_config_json_is_controlled_error(tmp_path):
    path = tmp_path / "settings.json"
    path.write_text("{not-json", encoding="utf-8")

    with pytest.raises(pc.ConfigError, match="Invalid config JSON"):
        pc.load_config(path)


def test_atomic_config_roundtrip_uses_replace_and_utf8(monkeypatch, tmp_path):
    path = tmp_path / "settings.json"
    config = copy.deepcopy(pc.DEFAULT_CONFIG)
    config["label"] = "Парковка"
    replacements = []
    real_replace = pc.os.replace

    def record_replace(source, destination):
        replacements.append((source, destination))
        real_replace(source, destination)

    monkeypatch.setattr(pc.os, "replace", record_replace)
    pc.save_config(config, path)

    assert pc.load_config(path)["label"] == "Парковка"
    assert len(replacements) == 1
    temporary_path, destination = replacements[0]
    assert destination == str(path)
    assert temporary_path.startswith(str(tmp_path))
    assert not list(tmp_path.glob("*.tmp"))


def test_atomic_parking_spaces_roundtrip(monkeypatch, tmp_path):
    path = tmp_path / "spaces.json"
    replacements = []
    real_replace = pc.os.replace
    monkeypatch.setattr(
        pc.os,
        "replace",
        lambda source, destination: replacements.append((source, destination))
        or real_replace(source, destination),
    )
    spaces = [[(0, 0), (10, 0), (10, 10), (0, 10)]]

    pc.save_parking_spaces(spaces, path)

    assert pc.load_parking_spaces(path) == json.loads(json.dumps(spaces))
    assert len(replacements) == 1


def test_file_eof_rewinds_without_reconnect():
    frame = np.zeros((1, 1, 3), dtype=np.uint8)
    capture = FakeCapture([(True, frame), (False, None), (True, frame)])
    captures = [capture]
    sleeps = []
    reader = pd.VideoReader(
        "video.mp4",
        capture_factory=lambda source: captures.pop(0),
        sleep=sleeps.append,
    )

    assert reader.open()
    assert reader.read() == (True, frame)
    assert reader.read() == (False, None)
    assert capture.position_writes == [(pd.cv2.CAP_PROP_POS_FRAMES, 0)]
    assert sleeps == []
    assert reader.read() == (True, frame)
    reader.close()


def test_camera_reconnects_with_backoff_and_never_rewinds():
    frame = np.zeros((1, 1, 3), dtype=np.uint8)
    first = FakeCapture([(False, None)])
    second = FakeCapture([(True, frame)])
    captures = [first, second]
    sleeps = []
    sources = []
    reader = pd.VideoReader(
        0,
        capture_factory=lambda source: sources.append(source) or captures.pop(0),
        sleep=sleeps.append,
        reconnect_attempts=2,
        reconnect_backoff=0.5,
    )

    assert reader.open()
    assert reader.read() == (True, frame)

    assert sources == [0, 0]
    assert sleeps == [0.5]
    assert first.released
    assert first.position_writes == []
    assert second.position_writes == []
    reader.close()


def test_stream_reconnect_is_limited():
    captures = [FakeCapture([(False, None)]), FakeCapture(opened=False), FakeCapture(opened=False)]
    sleeps = []
    reader = pd.VideoReader(
        "rtsp://camera/stream",
        capture_factory=lambda source: captures.pop(0),
        sleep=sleeps.append,
        reconnect_attempts=2,
        reconnect_backoff=0.25,
    )

    assert reader.open()
    assert reader.read() == (False, None)
    assert sleeps == [0.25, 0.5]
    assert captures == []
    reader.close()


def test_main_returns_error_and_cleans_up_on_inference_failure(monkeypatch, tmp_path):
    config_path = tmp_path / "settings.json"
    write_config(config_path, video="video.mp4")
    capture = FakeCapture([(True, np.zeros((2, 2, 3), dtype=np.uint8))])
    _, destroyed = patch_runtime(monkeypatch, tmp_path, capture, [])
    FakeYOLO.error = RuntimeError("inference failed")

    assert pd.main(["--config", str(config_path)]) == 1
    assert capture.released
    assert destroyed == [True]


def test_save_key_writes_current_config_and_spaces(monkeypatch, tmp_path):
    config_path = tmp_path / "settings.json"
    write_config(config_path, video="config.mp4", tracked_objects=[2], universal_detection=True)
    frame = np.zeros((2, 2, 3), dtype=np.uint8)
    capture = FakeCapture([(True, frame), (True, frame), (True, frame)])
    parking_file, destroyed = patch_runtime(
        monkeypatch,
        tmp_path,
        capture,
        [ord("u"), ord("s"), ord("q")],
    )
    spaces = [[(0, 0), (1, 0), (1, 1), (0, 1)]]
    pc.save_parking_spaces(spaces, parking_file)
    original_controller = pd.InteractionController
    controllers = []

    def controller_factory(spaces, tracked_objects):
        controller = original_controller(spaces, tracked_objects)
        controller.tracked_objects.append(67)
        controllers.append(controller)
        return controller

    monkeypatch.setattr(pd, "InteractionController", controller_factory)

    assert pd.main(["--config", str(config_path), "--video", "0", "--device", "cpu"]) == 0

    saved_config = json.loads(config_path.read_text(encoding="utf-8"))
    assert saved_config["universal_detection"] is False
    assert saved_config["tracked_objects"] == [2, 67]
    assert saved_config["video"] == 0
    assert saved_config["device"] == "cpu"
    assert json.loads(parking_file.read_text(encoding="utf-8")) == json.loads(json.dumps(spaces))
    assert controllers[0].parking_spaces == json.loads(json.dumps(spaces))
    assert capture.released
    assert destroyed == [True]


def test_load_parking_spaces_skips_only_invalid_polygons(tmp_path):
    path = tmp_path / "spaces.json"
    valid = [[0, 0], [10, 0], [10, 10], [0, 10]]
    invalid = [[20, 20], [30, 30], [20, 30], [30, 20]]
    path.write_text(json.dumps([valid, invalid]), encoding="utf-8")

    with pytest.warns(UserWarning, match="Skipping invalid parking space 1"):
        assert pc.load_parking_spaces(path) == [valid]


def test_load_parking_spaces_rejects_non_list_json(tmp_path):
    path = tmp_path / "spaces.json"
    path.write_text('{"spaces": []}', encoding="utf-8")

    with pytest.raises(pc.ConfigError, match="must be a list"):
        pc.load_parking_spaces(path)


def test_main_tracks_spaces_by_uuid(monkeypatch, tmp_path):
    config_path = tmp_path / "settings.json"
    write_config(config_path, video="video.mp4")
    capture = FakeCapture([(True, np.zeros((2, 2, 3), dtype=np.uint8))])
    parking_file, _ = patch_runtime(monkeypatch, tmp_path, capture, [ord("q")])
    pc.save_parking_spaces([[[0, 0], [10, 0], [10, 10], [0, 10]]], parking_file)
    controllers = []
    managers = []
    original_controller = pd.InteractionController
    original_manager = pd.ParkingStateManager

    def controller_factory(spaces, tracked_objects):
        controller = original_controller(spaces, tracked_objects)
        controllers.append(controller)
        return controller

    def manager_factory():
        manager = original_manager()
        managers.append(manager)
        return manager

    monkeypatch.setattr(pd, "InteractionController", controller_factory)
    monkeypatch.setattr(pd, "ParkingStateManager", manager_factory)

    assert pd.main(["--config", str(config_path)]) == 0
    assert list(managers[0].free_time_tracking) == controllers[0].space_ids
    assert 0 not in managers[0].free_time_tracking


def test_mouse_deletion_removes_only_deleted_uuid_state(monkeypatch, tmp_path):
    config_path = tmp_path / "settings.json"
    write_config(config_path, video="video.mp4")
    capture = FakeCapture([(True, np.zeros((2, 2, 3), dtype=np.uint8))])
    parking_file, _ = patch_runtime(monkeypatch, tmp_path, capture, [])
    spaces = [
        [[0, 0], [10, 0], [10, 10], [0, 10]],
        [[20, 20], [30, 20], [30, 30], [20, 30]],
    ]
    pc.save_parking_spaces(spaces, parking_file)
    controllers = []
    managers = []
    callbacks = []
    original_controller = pd.InteractionController
    original_manager = pd.ParkingStateManager

    def controller_factory(raw_spaces, tracked_objects):
        controller = original_controller(raw_spaces, tracked_objects)
        controller.toggle_mode("delete")
        controllers.append(controller)
        return controller

    def manager_factory():
        manager = original_manager()
        managers.append(manager)
        return manager

    monkeypatch.setattr(pd, "InteractionController", controller_factory)
    monkeypatch.setattr(pd, "ParkingStateManager", manager_factory)
    monkeypatch.setattr(
        pd.cv2,
        "setMouseCallback",
        lambda name, callback, param=None: callbacks.append((callback, param)),
    )

    def delete_second_space(delay):
        callback, param = callbacks[-1]
        callback(pd.cv2.EVENT_LBUTTONDOWN, 25, 25, 0, param)
        return ord("q")

    monkeypatch.setattr(pd.cv2, "waitKey", delete_second_space)

    assert pd.main(["--config", str(config_path)]) == 0
    assert len(controllers[0].space_ids) == 1
    assert list(managers[0].free_time_tracking) == controllers[0].space_ids
