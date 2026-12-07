'''image_options.floor_calibration: the empty floor's fixed shape is subtracted before the plate plane is fitted.

At Churchill (80 reference scans, 2026-12-04) the floor read as a fixed dome after the plane fit, about
+0.6 mm in the middle and -1.05 mm at the corners, the same in every scan (0.05 mm SD), so a part's height
depended on where it sat by up to about 1 mm.'''

import numpy as np
import pytest

from dependencies.feature_functions import (
    FeatureExtraction, floor_mesh, floor_term_count, floor_terms, parse_floor_calibration,
)

HEIGHT, WIDTH = 400, 500
PITCH = [0.2, 0.2]
PART_MM = 20.0
# a dome like Churchill's: +0.6 mm in the middle, about -1 mm at the corners, plus a small tilt
DOME = {"width": WIDTH, "height": HEIGHT, "degree": 2,
        "coefficients": [0.6, 0.05, -0.03, -0.8, 0.0, -0.8]}


def scene(centre, dome=DOME):
    '''a 20 mm cylinder of radius 40 px standing on the domed floor, in mm (floor 50 mm from zero)'''
    image = 50.0 + floor_mesh(dome).astype(np.float64)
    ys, xs = np.mgrid[:HEIGHT, :WIDTH]
    part = (ys - centre[0]) ** 2 + (xs - centre[1]) ** 2 <= 40 ** 2
    image[part] += PART_MM
    return image.astype(np.float32)


def depth(centre, calibration=None):
    extractor = FeatureExtraction(PITCH, depth_method={"type": "sectors"}, floor_calibration=calibration)
    return extractor.get_subject_details(scene(centre))["depth"]


MIDDLE, CORNER = (200, 250), (60, 70)


def test_without_calibration_the_height_depends_on_where_the_part_sits():
    assert abs(depth(MIDDLE) - depth(CORNER)) > 0.5


def test_with_calibration_the_part_reads_its_height_anywhere():
    assert depth(MIDDLE, DOME) == pytest.approx(PART_MM, abs=0.05)
    assert depth(CORNER, DOME) == pytest.approx(PART_MM, abs=0.05)


def test_a_flat_calibration_changes_nothing():
    flat = {**DOME, "coefficients": [0.0] * 6}
    assert depth(CORNER, flat) == pytest.approx(depth(CORNER), abs=1e-4)


def test_the_mesh_follows_the_stored_term_order():
    calibration = {"width": 3, "height": 3, "degree": 2, "coefficients": [1, 2, 3, 4, 5, 6]}
    mesh = floor_mesh(calibration)
    # corner (x = -1, y = -1): 1 - 2 - 3 + 4 + 5 + 6; centre: the constant
    assert mesh[0, 0] == pytest.approx(11) and mesh[1, 1] == pytest.approx(1)
    assert len(floor_terms(np.zeros(1), np.zeros(1), 4)) == floor_term_count(4) == 15


def test_an_image_of_another_size_is_not_measured(caplog):
    small = {**DOME, "width": WIDTH - 10}
    extractor = FeatureExtraction(PITCH, depth_method={"type": "sectors"}, floor_calibration=small)
    assert extractor.get_subject_details(scene(MIDDLE)) is False
    assert "check region_of_interest" in caplog.text


@pytest.mark.parametrize("setting", [None, False])
def test_off_unless_set(setting):
    assert parse_floor_calibration(setting) is None


@pytest.mark.parametrize("bad", [
    True, {"width": 500, "height": 400, "degree": 2},                         # missing coefficients
    {**DOME, "degree": 0}, {**DOME, "degree": 9}, {**DOME, "degree": 2.0},
    {**DOME, "width": 1}, {**DOME, "height": True},
    {**DOME, "coefficients": [0.0] * 5}, {**DOME, "coefficients": [0.0] * 5 + ["1"]},
    {**DOME, "extra": 1},
])
def test_bad_settings_are_refused_at_start_up(bad):
    with pytest.raises(ValueError, match="floor_calibration"):
        parse_floor_calibration(bad)
