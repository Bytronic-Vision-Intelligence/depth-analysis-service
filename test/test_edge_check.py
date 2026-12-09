'''image_options.edge_check: flag a plate whose outline comes within margin_px of the region's edge.

Story CH-DEP-01 (failure analysis of 2026-12-09): in the 800-item run the outline cut off at the region's edge was
the first cause of 146 of 236 misses; a cut outline reads a short perimeter and is searched as a smaller plate.
The flag lets database-service refuse the search and the screen ask for the plate to be re-centred.'''

import pytest

from dependencies.feature_functions import FeatureExtraction, parse_edge_check
from dependencies.image_functions import Image
from test_camera_new_images import COUNTS, PITCH, ROI, as_counts, plate_scene_mm

SECTORS = {"type": "sectors"}


def measure(edge_check=None, roi=ROI):
    prepared = Image(as_counts(*plate_scene_mm()), roi, COUNTS["mm_per_count"])
    extractor = FeatureExtraction(PITCH, depth_counts=COUNTS, depth_method=SECTORS, edge_check=edge_check)
    return extractor.get_subject_details(prepared.cropped_image, prepared.spike_mask)


def test_edge_check_is_off_without_its_setting():
    details = measure()
    assert "outline_at_edge" not in details and "edge_sides" not in details and "edge_margin_px" not in details


@pytest.mark.parametrize("setting", [None, False])
def test_absent_or_false_is_off(setting):
    assert parse_edge_check(setting) is None


def test_true_takes_a_margin_of_5_px():
    assert parse_edge_check(True) == {"margin_px": 5}


@pytest.mark.parametrize("bad", ["on", {"margin": 5}, {"margin_px": -1}, {"margin_px": 2.5}, {"margin_px": True}, 5])
def test_bad_settings_are_refused_at_start_up(bad):
    with pytest.raises(ValueError, match="edge_check"):
        parse_edge_check(bad)


def test_a_centred_plate_is_not_flagged():
    details = measure({"margin_px": 5})
    assert details["outline_at_edge"] is False and details["edge_sides"] == []
    assert details["edge_margin_px"] > 100           # the scene's plate sits ~130 px from every side


def test_the_check_does_not_change_the_other_details():
    plain, checked = measure(), measure(True)
    for key in ("outline_at_edge", "edge_sides", "edge_margin_px"):
        checked.pop(key)
    assert checked == plain


def test_outline_within_the_margin_is_flagged_with_its_side():
    # a region ending at x = 300 cuts the plate (x 130-370) on its right
    details = measure({"margin_px": 5}, roi=[0, 10, 300, 790])
    assert details["outline_at_edge"] is True and details["edge_sides"] == ["right"]
    assert details["edge_margin_px"] == 0


def test_outline_exactly_at_the_margin_is_not_flagged():
    margin = measure({"margin_px": 0})["edge_margin_px"]
    assert measure({"margin_px": margin})["outline_at_edge"] is False
    assert measure({"margin_px": margin + 1})["outline_at_edge"] is True
