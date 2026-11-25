'''The camera's own height scale travels with each image (depth_counts in the image message), and
every result names the depth method it was measured with.'''

from types import SimpleNamespace

import numpy as np
import pytest

from dependencies.camera_images.image_frame import pack_frame
from dependencies.feature_functions import FeatureExtraction
from dependencies.image_functions import Image
from dependencies.state_machine.image_prep import ImagePrepState
from test_camera_new_images import COUNTS, IMAGE, PITCH, ROI, as_counts, header, plate_scene_mm, receiver_with

TOPIC = "site/camera/depth_1/image"


def test_the_receiver_passes_on_the_cameras_depth_counts():
    frame = pack_frame(header(depth_counts=COUNTS), IMAGE.tobytes())

    message = receiver_with((TOPIC, frame)).poll()

    assert message["depth_counts"] == COUNTS


def test_an_image_without_depth_counts_has_none():
    message = receiver_with((TOPIC, pack_frame(header(), IMAGE.tobytes()))).poll()

    assert message["depth_counts"] is None


def test_a_scale_sent_with_the_image_measures_like_the_configured_scale():
    image = as_counts(*plate_scene_mm())
    prepared = Image(image, ROI, COUNTS["mm_per_count"])
    configured = FeatureExtraction(PITCH, depth_counts=COUNTS)
    unconfigured = FeatureExtraction(PITCH)

    sent = unconfigured.get_subject_details(prepared.cropped_image, prepared.spike_mask, COUNTS)

    assert sent == configured.get_subject_details(prepared.cropped_image, prepared.spike_mask)


def test_every_result_names_its_depth_method():
    image = as_counts(*plate_scene_mm())
    prepared = Image(image, ROI, COUNTS["mm_per_count"])

    details = FeatureExtraction(PITCH, depth_counts=COUNTS, depth_method="sectors").get_subject_details(
        prepared.cropped_image, prepared.spike_mask)

    assert details["depth_method"] == "sectors"


def prep(message_counts, configured_counts=None):
    '''one ImagePrepState tick; returns the state it moved to'''
    moved = []
    machine = SimpleNamespace(camera_format="new", region_of_interest=[0, 0, 40, 30], depth_counts=configured_counts,
                              extractor=None, change_state=moved.append)
    image = np.arange(40 * 30, dtype=np.uint16).reshape(30, 40) + 1
    ImagePrepState(machine, {"image": image, "message_id": "uid-1", "depth_counts": message_counts}).tick()
    return moved[-1]


def test_the_scale_sent_with_the_image_is_used():
    assert prep(COUNTS).depth_counts == COUNTS


def test_without_a_sent_scale_the_configured_one_is_used():
    assert prep(None, configured_counts=COUNTS).depth_counts == COUNTS


def test_a_sent_scale_that_differs_from_the_configured_one_wins_with_a_warning(caplog):
    configured = {"zero": 32768.0, "mm_per_count": 0.02}

    state = prep(COUNTS, configured_counts=configured)

    assert state.depth_counts == COUNTS and "instead of the configured" in caplog.text


@pytest.mark.parametrize("bad", [{"zero": 32768}, {"zero": 32768, "mm_per_count": -1}, "0.0102"])
def test_an_image_with_an_unusable_scale_is_skipped_with_a_warning(caplog, bad):
    state = prep(bad)

    assert type(state).__name__ == "IdleState" and "skipped" in caplog.text
