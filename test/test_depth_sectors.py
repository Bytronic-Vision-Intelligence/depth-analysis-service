'''depth_method "sectors": a false reading floating above a glossy plate cannot set the depth.

Seen live at Churchill on 2026-11-20: on alternate LJ-S scans of a glossy plate a ~2 x 6 mm patch
was read 12-25 mm above the surface, inside the slope where the other scans had no reading, and
the top-pixels depth flipped between 27.8 and 45.7 mm.'''

import numpy as np
import pytest

from dependencies.feature_functions import FeatureExtraction, parse_depth_method
from dependencies.image_functions import Image
from test_camera_new_images import COUNTS, PITCH, RIM_HEIGHT_MM, ROI, as_counts, plate_scene_mm

SECTORS = {"type": "sectors"}


def scene(phantom=False, seed=0):
    '''the shared tilted plate as LJ-S counts; with phantom, a 12 x 24 px patch (6 x 6 mm) 20 mm above
    the rim, surrounded by dropouts, as the reflection appeared'''
    mm, dropout = plate_scene_mm(seed=seed)
    if phantom:
        top, left = 470, 300                                # inside the bowl, off the centre
        dropout[top - 40:top + 64, left - 40:left + 52] = True   # a wide no-reading slope around it, as live
        mm[top:top + 24, left:left + 12] = mm.min() + RIM_HEIGHT_MM + 30
        dropout[top:top + 24, left:left + 12] = False
    return as_counts(mm, dropout)


def measure(image, depth_method=None):
    prepared = Image(image, ROI, COUNTS["mm_per_count"])
    extractor = FeatureExtraction(PITCH, depth_counts=COUNTS, depth_method=depth_method)
    return extractor.get_subject_details(prepared.cropped_image, prepared.spike_mask)


def test_the_phantom_sets_the_top_pixels_depth():
    clean, ghost = measure(scene()), measure(scene(phantom=True))
    assert ghost["depth"] > clean["depth"] + 10              # the fault: the reflection is the depth


def test_sectors_depth_ignores_the_phantom():
    clean, ghost = measure(scene(), SECTORS), measure(scene(phantom=True), SECTORS)
    assert abs(ghost["depth"] - clean["depth"]) < 0.5


def test_sectors_depth_is_the_rim_height():
    assert measure(scene(), SECTORS)["depth"] == pytest.approx(RIM_HEIGHT_MM, abs=1.5)


def test_sectors_leave_perimeter_and_radius_alone():
    top, sectors = measure(scene(phantom=True)), measure(scene(phantom=True), SECTORS)
    assert sectors["perimeter"] == top["perimeter"] and sectors["radius"] == top["radius"]


@pytest.mark.parametrize("method", [None, "top_pixels", {"type": "top_pixels"}])
def test_default_and_top_pixels_are_todays_depth(method):
    assert measure(scene(phantom=True), method) == measure(scene(phantom=True))


def test_sectors_settings_have_defaults_and_can_be_set():
    assert parse_depth_method("sectors") == {"type": "sectors", "sectors": 72, "sector_percentile": 99.0,
                                             "across_percentile": 95.0, "min_sector_px": 50}
    assert parse_depth_method({"type": "sectors", "sectors": 36})["sectors"] == 36


@pytest.mark.parametrize("bad", ["median", {"type": "sectors", "sectors": 2}, {"type": "sectors", "across_percentile": 120},
                                 {"type": "sectors", "min_sector_px": 0}, {"type": "sectors", "colour": 1}, 5])
def test_bad_depth_method_is_refused(bad):
    with pytest.raises(ValueError, match="depth_method"):
        parse_depth_method(bad)
