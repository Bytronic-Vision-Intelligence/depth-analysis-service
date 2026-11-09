"""The 2026-11-09 speed-ups give results identical to the straightforward computation they replace."""

import cv2
import numpy as np
import pytest

from dependencies.image_functions import _spike_rows_unsigned, find_spikes, remove_spikes
from dependencies.label_masks import labels_where
from dependencies.row_blocks import filter_in_row_blocks

RNG = np.random.default_rng(20261109)


def _blobs(shape=(700, 600), density=0.0015):
    """A mask of random blobs, some touching the edges, as a closing or dilation would meet."""
    seeds = (RNG.random(shape) < density).astype(np.uint8)
    return cv2.dilate(seeds, np.ones((5, 5), np.uint8))


# ---- filter_in_row_blocks ---------------------------------------------------------

@pytest.mark.parametrize("size", [15, 31])
def test_closing_in_row_blocks_equals_closing_the_whole_image(size):
    image = _blobs()
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))

    blocks = filter_in_row_blocks(image, lambda rows: cv2.morphologyEx(rows, cv2.MORPH_CLOSE, kernel), size)

    whole = cv2.morphologyEx(image, cv2.MORPH_CLOSE, kernel)
    assert 0.05 < whole.mean() < 0.95          # the closing has work to do: neither empty nor filled
    assert np.array_equal(blocks, whole)


def test_dilation_in_row_blocks_equals_dilating_the_whole_image():
    image = _blobs()
    square = np.ones((15, 15), np.uint8)

    blocks = filter_in_row_blocks(image, lambda rows: cv2.dilate(rows, square), 15)

    assert np.array_equal(blocks, cv2.dilate(image, square))


def test_too_little_context_would_differ_so_the_check_has_teeth():
    image = _blobs()
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))

    blocks = filter_in_row_blocks(image, lambda rows: cv2.morphologyEx(rows, cv2.MORPH_CLOSE, kernel), 2)

    assert not np.array_equal(blocks, cv2.morphologyEx(image, cv2.MORPH_CLOSE, kernel))


# ---- labels_where -------------------------------------------------------------------

@pytest.mark.parametrize("share_kept", [0.05, 0.95])
def test_labels_where_equals_the_per_pixel_gather(share_kept):
    count, labels, stats, _ = cv2.connectedComponentsWithStats(_blobs(), connectivity=8)
    keep = RNG.random(count) < share_kept
    keep[0] = False

    assert np.array_equal(labels_where(keep, labels, stats), keep[labels])


def test_labels_where_with_nothing_kept_is_all_false():
    count, labels, stats, _ = cv2.connectedComponentsWithStats(_blobs(), connectivity=8)

    assert not labels_where(np.zeros(count, bool), labels, stats).any()


# ---- find_spikes on integers ----------------------------------------------------------

def _depth_rows(shape=(300, 800)):
    """Depth-like uint16 rows: a sloped floor, dropouts, narrow streaks above and below it."""
    floor = (2000 + np.arange(shape[1]) * 0.5).astype(np.uint16)[None, :].repeat(shape[0], 0)
    floor[RNG.random(shape) < 0.1] = 0
    columns = RNG.integers(0, shape[1], 40)
    floor[:, columns] += 30
    floor[:, columns[:20] + 3] -= 25
    floor[floor > 60000] = 0
    return floor


def test_integer_spike_test_equals_the_float_one():
    values = _depth_rows()
    valid = values > 0
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (51, 1))
    x, big = values.astype(np.float32), np.float32(1e6)
    opened = cv2.dilate(np.where(valid, cv2.erode(np.where(valid, x, big), kernel), -big), kernel)
    closed = cv2.erode(np.where(valid, cv2.dilate(np.where(valid, x, -big), kernel), big), kernel)
    expected = valid & ((x - opened > 5) | (closed - x > 5))

    assert expected.any()
    assert np.array_equal(_spike_rows_unsigned(valid, values, kernel, 5), expected)


def test_find_spikes_gives_the_same_mask_from_integers_and_from_floats():
    values = _depth_rows((600, 800))

    from_integers = find_spikes(values)
    from_floats = find_spikes(values.astype(np.float32))

    assert from_integers.any()
    assert np.array_equal(from_integers, from_floats)


def test_a_frame_holding_the_types_maximum_still_matches_the_float_result():
    values = _depth_rows((600, 800))
    values[10, 10] = np.iinfo(np.uint16).max     # the integer path cannot use it as a marker here

    assert np.array_equal(find_spikes(values), find_spikes(values.astype(np.float32)))


def test_remove_spikes_in_row_blocks_zeroes_exactly_the_spikes():
    values = _depth_rows((600, 800))
    spikes = find_spikes(values)

    cleaned = remove_spikes(values, spikes)

    expected = values.copy()
    expected[spikes] = 0
    assert np.array_equal(cleaned, expected)
    assert cleaned is not values
