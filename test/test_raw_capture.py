'''image_options.save_raw: every depth image is kept as received (opt-in).'''

import json
from types import SimpleNamespace

import numpy as np
import pytest

from dependencies.raw_capture import RawCapture, parse_save_raw
from dependencies.state_machine.image_prep import ImagePrepState

COUNTS = {"zero": 32768, "mm_per_count": 0.0016}


def test_absent_or_false_is_off():
    assert parse_save_raw(None) is None
    assert parse_save_raw(False) is None


@pytest.mark.parametrize("bad", [True, "C:/raw", {}, {"directory": ""}, {"directory": 3}, {"directory": "x", "extra": 1}])
def test_bad_settings_are_refused(bad):
    with pytest.raises(ValueError):
        parse_save_raw(bad)


def test_the_directory_is_made_at_start_up(tmp_path):
    capture = parse_save_raw({"directory": str(tmp_path / "raw" / "today")})

    assert capture.directory.is_dir()


def test_an_image_is_saved_exactly_with_its_details(tmp_path):
    image = np.arange(12, dtype=np.uint16).reshape(3, 4)

    RawCapture(tmp_path).save(image, "uid-1", COUNTS).join()

    saved = list(tmp_path.glob("*_uid-1.npy"))
    assert len(saved) == 1
    assert np.array_equal(np.load(saved[0]), image) and np.load(saved[0]).dtype == np.uint16
    meta = json.loads(saved[0].with_suffix(".json").read_text())
    assert meta["message_id"] == "uid-1" and meta["depth_counts"] == COUNTS and meta["shape"] == [3, 4]


def test_the_image_is_copied_before_the_press_moves_on(tmp_path):
    image = np.ones((3, 4), np.uint16)
    capture = RawCapture(tmp_path)
    thread = capture.save(image, "uid-2")
    image[:] = 0   # the camera's shared memory released and reused
    thread.join()

    assert np.load(next(tmp_path.glob("*_uid-2.npy"))).min() == 1


def test_a_failed_write_does_not_raise(tmp_path, caplog):
    capture = RawCapture(tmp_path / "missing")   # never made: the write fails

    capture.save(np.ones((2, 2), np.uint16), "uid-3").join()

    assert "not written" in caplog.text


def test_the_prep_state_saves_each_image_when_on(tmp_path):
    machine = SimpleNamespace(camera_format="new", region_of_interest=[0, 0, 40, 30], depth_counts=None,
                              extractor=None, change_state=lambda state: None, raw_capture=RawCapture(tmp_path))
    image = np.arange(40 * 30, dtype=np.uint16).reshape(30, 40) + 1

    ImagePrepState(machine, {"image": image, "message_id": "uid-4", "depth_counts": COUNTS}).tick()
    for thread in machine.raw_capture._threads:
        thread.join()

    assert np.array_equal(np.load(next(tmp_path.glob("*_uid-4.npy"))), image)


def test_the_prep_state_saves_nothing_when_off(tmp_path):
    machine = SimpleNamespace(camera_format="new", region_of_interest=[0, 0, 40, 30], depth_counts=None,
                              extractor=None, change_state=lambda state: None)
    image = np.arange(40 * 30, dtype=np.uint16).reshape(30, 40) + 1

    ImagePrepState(machine, {"image": image, "message_id": "uid-5", "depth_counts": COUNTS}).tick()

    assert not list(tmp_path.iterdir())
