'''image_options.depth_profile: the subject's median height in rings round its centre.

Added after the Churchill 80-item trial of 2026-12-02: two references 1.7 mm apart in height and with
near-equal outlines (WH VPOB and APR AB6) differ consistently in the shape of their well, which a single
depth cannot show. The profile is published as JSON text so database-service can store and compare it.'''

import json

import numpy as np
import pytest

from dependencies.feature_functions import FeatureExtraction, parse_depth_profile
from dependencies.image_functions import Image
from test_camera_new_images import BOWL_RADIUS_MM, COUNTS, PITCH, RIM_HEIGHT_MM, ROI, as_counts, plate_scene_mm

SECTORS = {"type": "sectors"}


def measure(depth_profile=None, seed=0):
    prepared = Image(as_counts(*plate_scene_mm(seed=seed)), ROI, COUNTS["mm_per_count"])
    extractor = FeatureExtraction(PITCH, depth_counts=COUNTS, depth_method=SECTORS, depth_profile=depth_profile)
    return extractor.get_subject_details(prepared.cropped_image, prepared.spike_mask)


def test_off_by_default():
    assert "depth_profile" not in measure()


@pytest.mark.parametrize("setting", [None, False])
def test_absent_or_false_is_off(setting):
    assert parse_depth_profile(setting) is None


def test_the_profile_does_not_change_the_other_details():
    plain, profiled = measure(), measure(True)
    profiled.pop("depth_profile")
    assert profiled == plain


def test_published_as_json_text():
    profile = json.loads(measure(True)["depth_profile"])
    assert isinstance(measure(True)["depth_profile"], str)
    assert all(h is None or isinstance(h, float) for h in profile)


def test_profile_follows_the_bowl_shape():
    '''the scene's bowl rises 10 + 14 r^2 mm above the plate (r = distance / bowl radius)'''
    profile = json.loads(measure({"ring_mm": 2.0})["depth_profile"])
    for ring, height in enumerate(profile):
        middle_mm = (ring + 0.5) * 2.0
        if height is None or middle_mm > BOWL_RADIUS_MM - 4:     # the outermost rings straddle the rim
            continue
        expected = 10 + (RIM_HEIGHT_MM - 10) * (middle_mm / BOWL_RADIUS_MM) ** 2
        assert height == pytest.approx(expected, abs=0.6), ring


def test_ring_width_sets_the_ring_count():
    two, four = (json.loads(measure({"ring_mm": w})["depth_profile"]) for w in (2.0, 4.0))
    assert abs(len(two) - 2 * len(four)) <= 2


def test_thin_rings_are_none():
    profile = json.loads(measure({"min_ring_px": 10 ** 6})["depth_profile"])
    assert all(h is None for h in profile)


def test_repeatable_between_noisy_scans():
    a, b = (np.array(json.loads(measure(True, seed=s)["depth_profile"]), dtype=float) for s in (1, 2))
    n = min(len(a), len(b)) - 3
    assert np.nanmax(np.abs(a[:n] - b[:n])) < 0.1


@pytest.mark.parametrize("bad", ["yes", 3, {"ring_mm": 0}, {"ring_mm": "2"}, {"min_ring_px": 0}, {"min_ring_px": 2.5}, {"rings": 4}])
def test_bad_settings_are_refused_at_start_up(bad):
    with pytest.raises(ValueError):
        parse_depth_profile(bad)


def test_true_takes_the_defaults():
    assert parse_depth_profile(True) == {"ring_mm": 2.0, "min_ring_px": 30}
