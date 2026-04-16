import pytest


@pytest.fixture(autouse=True)
def reset_module_tracking():
    """Clear module-level dicts used by parking_detector between tests."""
    import parking_detector as pd

    pd.detection_history.clear()
    pd.uncertainty_tracking.clear()
    pd.free_time_tracking.clear()
    pd.occupied_time_tracking.clear()
    pd.frequent_detection_tracking.clear()
    yield
    pd.detection_history.clear()
    pd.uncertainty_tracking.clear()
    pd.free_time_tracking.clear()
    pd.occupied_time_tracking.clear()
    pd.frequent_detection_tracking.clear()
