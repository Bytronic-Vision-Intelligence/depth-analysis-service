from types import SimpleNamespace
import pytest
from dependencies.state_machine import depth_analysis_sm
from dependencies.state_machine.analysis_state import AnalysisState
from dependencies.feature_functions import FeatureExtraction


class FakeMQTTClient:
    def __init__(self, config):
        self.config = config
        self.is_connected = False

    def connect(self):
        self.is_connected = True


def make_config(image_options):
    return {
        "mqtt": {"mqtt_ip": "localhost", "mqtt_port": 1883},
        # nothing subscribes, so no listener threads or broker are needed
        "topics": [
            {"name": "receive_depth_image", "topic": "test/depth", "is_subscribe": False, "is_trigger": True},
            {"name": "send_depth_analysis", "topic": "test/out", "is_subscribe": False, "is_trigger": False},
        ],
        "image_options": image_options,
    }


def test_state_machine_reads_pixel_pitch_from_config(monkeypatch):
    monkeypatch.setattr(depth_analysis_sm, "MQTTClient", FakeMQTTClient)
    state_machine = depth_analysis_sm.DepthAnalysisSM(make_config(
        {"region_of_interest": [700, 100, 2500, 2100], "pixel_pitch_mm": [0.2, 0.05]}
    ))
    assert state_machine.pixel_pitch_mm == [0.2, 0.05]
    assert state_machine.region_of_interest == [700, 100, 2500, 2100]


def test_state_machine_requires_pixel_pitch(monkeypatch):
    monkeypatch.setattr(depth_analysis_sm, "MQTTClient", FakeMQTTClient)
    with pytest.raises(ValueError):
        depth_analysis_sm.DepthAnalysisSM(make_config({"region_of_interest": [0, 0, 10, 10]}))


def test_state_machine_builds_the_measurement_once_with_the_configured_pitch(monkeypatch):
    monkeypatch.setattr(depth_analysis_sm, "MQTTClient", FakeMQTTClient)
    state_machine = depth_analysis_sm.DepthAnalysisSM(make_config(
        {"region_of_interest": [0, 0, 10, 10], "pixel_pitch_mm": [0.2, 0.05]}
    ))

    state = AnalysisState(state_machine, image=None)

    assert state.extractor is state_machine.extractor
    assert state.extractor.pixel_pitch_mm.tolist() == pytest.approx([0.2, 0.05])


@pytest.mark.parametrize("depth_counts", [
    {"zero": 32768},                                   # a key missing
    {"zero": 32768, "mm_per_count": "0.0102"},        # quoted, so text
    {"zero": 32768, "mm_per_count": 0},               # not above 0
    {"zero": 32768, "mm_per_count": 0.01, "unit": 1}, # an unknown key
    [32768, 0.0102],                                   # not a mapping
])
def test_bad_depth_counts_stop_the_service_at_start_up(monkeypatch, depth_counts):
    monkeypatch.setattr(depth_analysis_sm, "MQTTClient", FakeMQTTClient)

    with pytest.raises(ValueError, match="depth_counts"):
        depth_analysis_sm.DepthAnalysisSM(make_config(
            {"region_of_interest": [0, 0, 10, 10], "pixel_pitch_mm": [0.2, 0.05], "depth_counts": depth_counts}
        ))


@pytest.mark.parametrize("acknowledge", ["false", "true", 0, 1, None])
def test_acknowledge_that_is_not_a_real_bool_stops_the_service_at_start_up(monkeypatch, acknowledge):
    monkeypatch.setattr(depth_analysis_sm, "MQTTClient", FakeMQTTClient)

    with pytest.raises(ValueError, match="acknowledge"):
        depth_analysis_sm.DepthAnalysisSM(make_config(
            {"region_of_interest": [0, 0, 10, 10], "pixel_pitch_mm": [0.2, 0.05],
             "camera_format": "new", "acknowledge": acknowledge}
        ))


def test_analysis_state_passes_the_glare_mask_to_the_measurement():
    calls = {}
    state = AnalysisState(SimpleNamespace(extractor=FeatureExtraction([0.2, 0.05])), image="image", glare_mask="mask")
    state.extractor.get_subject_details = lambda image, glare_mask, depth_counts: calls.update(image=image, glare_mask=glare_mask) or False
    state._return_idle = lambda: calls.update(idle=True)
    state.tick()
    assert calls == {"image": "image", "glare_mask": "mask", "idle": True}


def main():
    pytest.main()


if __name__ == "__main__":
    pytest.main()
