"""Depth images from camera-service-new: raw LJ-S counts, shared memory and MQTT binary frames."""

import json
import math
import struct
import uuid
from multiprocessing import shared_memory
from queue import Queue

import numpy as np
import pytest

from dependencies.camera_images.image_frame import pack_frame
from dependencies.camera_images.receiver import CameraImageReceiver
from dependencies.feature_functions import FeatureExtraction
from dependencies.image_functions import Image
from dependencies.state_machine import depth_analysis_sm
from dependencies.state_machine.idle_state import IdleState
from types import SimpleNamespace
from dependencies.state_machine.image_prep import ImagePrepState

COUNTS = {"zero": 32768, "mm_per_count": 0.0102}
PITCH = [0.5, 0.25]
ROI = [0, 10, 500, 790]
BOWL_RADIUS_MM = 60
RIM_HEIGHT_MM = 24


def plate_scene_mm(shift_mm=0.0, seed=0):
    '''a tilted plate with a bowl (round in mm), dropouts, a bitten rim and narrow glare streaks; 0 = no reading'''
    height, width = 800, 500
    y, x = np.mgrid[:height, :width]
    mm = 45 + 0.005 * x + 0.002 * y
    r = np.hypot((x - 250) * PITCH[0], (y - 400) * PITCH[1]) / BOWL_RADIUS_MM
    inside = r <= 1
    mm[inside] += 10 + (RIM_HEIGHT_MM - 10) * r[inside] ** 2
    rng = np.random.default_rng(seed)
    dropout = (inside & (rng.random(mm.shape) < 0.1)) | ((r > 0.9) & (r <= 1.0) & (y < 400) & (np.abs(x - 250) < 40))
    for column in (65, 435):                            # glare streaks 3 px wide, 25 mm tall, on floor wider than the spike filter
        mm[100:700, column:column + 3] += 25
    return mm + shift_mm, dropout


def as_legacy(mm, dropout):
    '''what the old camera-service sends: round(mm) as uint16, clipped at 0, so anything <= 0 is invalid'''
    image = np.clip(np.round(mm), 0, 65535).astype(np.uint16)
    image[dropout] = 0
    return image


def as_counts(mm, dropout):
    '''what the new LJ-S driver sends: mono16 counts, mm = (count - 32768) * 0.0102, 0 = no reading'''
    image = np.round(mm / COUNTS["mm_per_count"]).astype(np.int64) + COUNTS["zero"]
    image = np.clip(image, 1, 65535).astype(np.uint16)
    image[dropout] = 0
    return image


def measure(image, counts):
    scale = COUNTS["mm_per_count"] if counts else 1.0
    prepared = Image(image, ROI, scale)
    extractor = FeatureExtraction(PITCH, depth_counts=COUNTS if counts else None)
    return extractor.get_subject_details(prepared.cropped_image, prepared.spike_mask)


def test_counts_scene_matches_the_same_scene_through_the_old_path():
    mm, dropout = plate_scene_mm()
    old = measure(as_legacy(mm, dropout), counts=False)
    new = measure(as_counts(mm, dropout), counts=True)

    assert old and new
    assert new["depth"] == pytest.approx(old["depth"], abs=0.5)
    assert new["depth"] == pytest.approx(RIM_HEIGHT_MM, abs=1)
    assert new["perimeter"] == pytest.approx(old["perimeter"], rel=0.01)
    assert new["radius"] == pytest.approx(old["radius"], rel=0.01)
    assert new["radius"] == pytest.approx(BOWL_RADIUS_MM, rel=0.02)


@pytest.mark.parametrize("shift_mm", [-45.0, -50.0, -100.0, 120.0])
def test_heights_at_or_below_zero_mm_are_still_measured(shift_mm):
    '''the old path cannot hold these (0 = invalid); counts keep every reading, so the measurement
    is the same wherever the plate sits relative to the camera's zero'''
    mm, dropout = plate_scene_mm()
    reference = measure(as_counts(mm, dropout), counts=True)

    moved = as_counts(mm + shift_mm, dropout)
    assert (moved[~dropout] > 0).all()
    shifted = measure(moved, counts=True)

    assert shifted["depth"] == pytest.approx(reference["depth"], abs=0.05)
    assert shifted["perimeter"] == pytest.approx(reference["perimeter"], rel=0.001)
    assert shifted["radius"] == pytest.approx(reference["radius"], rel=0.001)


def test_zero_mm_reading_is_valid_in_counts_but_dropped_by_the_legacy_clip():
    mm = np.zeros((4, 4)) + 3.0
    mm[1, 1] = 0.0
    assert as_counts(mm, np.zeros(mm.shape, bool))[1, 1] == COUNTS["zero"]
    assert as_legacy(mm, np.zeros(mm.shape, bool))[1, 1] == 0


def test_glare_streaks_are_removed_from_counts_as_from_mm():
    mm, dropout = plate_scene_mm()
    streaks = np.zeros(mm.shape, bool)
    for column in (65, 435):
        streaks[150:650, column:column + 3] = True
    streaks = streaks[ROI[1]:ROI[3], ROI[0]:ROI[2]]
    for image, scale in ((as_legacy(mm, dropout), 1.0), (as_counts(mm, dropout), COUNTS["mm_per_count"])):
        found = Image(image, ROI, scale).spike_mask
        assert found[streaks].mean() > 0.99
        assert found[:, 5:55].mean() < 0.01          # the flat floor beside them is left alone


# ---- receiving the images ------------------------------------------------------------

IMAGE = (np.arange(60 * 80, dtype=np.uint32).reshape(60, 80) % 60000 + 1).astype(np.uint16)


def header(message_id="uid-1", **extra):
    return {"message_id": message_id, "source": "camera_new", "encoding": "raw", "width": 80, "height": 60,
            "pixel_format": "mono16", **extra}


class FakePool:
    '''the camera's shared-memory pool, in the layout of the camera's definition document'''
    def __init__(self, slots=2):
        self.name = f"test_depth_{uuid.uuid4().hex[:8]}"
        slot_bytes = IMAGE.nbytes
        self.control = shared_memory.SharedMemory(name=self.name, create=True, size=64 + 16 * slots)
        struct.pack_into("<4sIIIQ", self.control.buf, 0, b"CIMG", 1, slots, 0, slot_bytes)
        self.sequences = np.ndarray((slots,), "<u8", self.control.buf, 64)
        self.acknowledged = np.ndarray((slots,), "<u8", self.control.buf, 64 + 8 * slots)
        self.slots = [shared_memory.SharedMemory(name=f"{self.name}_{i}", create=True, size=slot_bytes) for i in range(slots)]

    def put(self, slot, sequence, image=IMAGE):
        np.frombuffer(self.slots[slot].buf, np.uint8)[:] = np.frombuffer(image.tobytes(), np.uint8)
        self.sequences[slot] = sequence

    def notice(self, slot, sequence, message_id="uid-1"):
        return json.dumps(header(message_id, transport="shared_memory", pool=self.name, slot=slot,
                                 sequence=sequence, image_bytes=IMAGE.nbytes)).encode()

    def close(self):
        del self.sequences, self.acknowledged
        for block in (self.control, *self.slots):
            block.close()
            block.unlink()


@pytest.fixture
def pool():
    pool = FakePool()
    yield pool
    pool.close()


def receiver_with(*messages, acknowledge=True):
    queue = Queue()
    for message in messages:
        queue.put(message)
    receiver = CameraImageReceiver(queue, "site/camera/depth_1/image", acknowledge=acknowledge)
    return receiver


def test_shared_memory_notice_gives_the_image_and_acknowledges_the_slot(pool):
    pool.put(1, 7)
    receiver = receiver_with(("site/camera/depth_1/image", pool.notice(1, 7)))

    message = receiver.poll()
    receiver.reader.close()

    assert message["message_id"] == "uid-1"
    assert np.array_equal(message["image"], IMAGE)
    assert pool.acknowledged[1] == 7


def test_acknowledge_false_leaves_the_slot_unacknowledged(pool):
    pool.put(0, 3)
    receiver = receiver_with(("site/camera/depth_1/image", pool.notice(0, 3)), acknowledge=False)

    assert np.array_equal(receiver.poll()["image"], IMAGE)
    receiver.reader.close()

    assert pool.acknowledged[0] == 0


def test_overwritten_image_is_skipped_with_a_warning_and_the_next_one_is_read(pool, caplog):
    pool.put(0, 5)
    pool.put(1, 6)
    receiver = receiver_with(("site/camera/depth_1/image", pool.notice(0, 4, "old")),
                             ("site/camera/depth_1/image", pool.notice(1, 6, "new")))

    assert receiver.poll()["image"] is None
    assert "overwritten" in caplog.text
    assert pool.acknowledged[0] == 0
    assert receiver.poll()["message_id"] == "new"
    receiver.reader.close()


def test_missing_pool_is_skipped_with_a_warning(caplog):
    notice = json.dumps(header(transport="shared_memory", pool="no_such_pool", slot=0, sequence=1,
                               image_bytes=IMAGE.nbytes)).encode()
    assert receiver_with(("site/camera/depth_1/image", notice)).poll()["image"] is None
    assert "does not exist" in caplog.text


def test_binary_frame_gives_the_image():
    frame = pack_frame(header(), IMAGE.tobytes())
    message = receiver_with(("site/camera/depth_1/image", frame)).poll()
    assert message["message_id"] == "uid-1"
    assert np.array_equal(message["image"], IMAGE)


def test_chunk_trail_is_joined_into_the_image():
    frame = pack_frame(header(), IMAGE.tobytes())
    cuts = [0, 3000, 6000, len(frame)]
    topic = "site/camera/depth_1/image"
    messages = [(f"{topic}/{n}", pack_frame({"message_id": "uid-1", "chunk": n}, frame[cuts[n]:cuts[n + 1]]))
                for n in range(3)]
    messages.append((topic, pack_frame({"message_id": "uid-1", "chunk_count": 3})))
    receiver = receiver_with(*messages)

    results = [receiver.poll() for _ in messages]

    assert [r["image"] is None for r in results] == [True, True, True, False]
    assert np.array_equal(results[-1]["image"], IMAGE)


def test_image_that_is_not_mono16_is_ignored(caplog):
    frame = pack_frame({**header(), "pixel_format": "mono8"}, IMAGE.astype(np.uint8).tobytes())
    assert receiver_with(("site/camera/depth_1/image", frame)).poll()["image"] is None
    assert "mono16" in caplog.text


def test_empty_queue_gives_no_image():
    assert receiver_with().poll() == {"image": None}


# ---- the switch --------------------------------------------------------------------------

class FakeMQTTClient:
    def __init__(self, config):
        self.is_connected = False

    def connect(self):
        self.is_connected = True


def config(image_options):
    return {"mqtt": {"mqtt_ip": "localhost", "mqtt_port": 1883},
            "topics": [{"name": "receive_depth_image", "topic": "test/depth", "is_subscribe": False, "is_trigger": True},
                       {"name": "send_depth_analysis", "topic": "test/out", "is_subscribe": False, "is_trigger": False}],
            "image_options": image_options}


def test_default_config_keeps_the_legacy_input(monkeypatch):
    monkeypatch.setattr(depth_analysis_sm, "MQTTClient", FakeMQTTClient)
    sm = depth_analysis_sm.DepthAnalysisSM(config({"region_of_interest": [0, 0, 10, 10], "pixel_pitch_mm": [0.2, 0.2]}))
    assert sm.camera_receiver is None and sm.depth_counts is None and not sm.ui_request.raw


def test_camera_format_new_reads_counts_through_the_state_machine(monkeypatch, pool):
    monkeypatch.setattr(depth_analysis_sm, "MQTTClient", FakeMQTTClient)
    options = {"region_of_interest": [0, 0, 80, 60], "pixel_pitch_mm": [0.2, 0.2], "camera_format": "new",
               "depth_counts": COUNTS, "acknowledge": False}
    sm = depth_analysis_sm.DepthAnalysisSM(config(options))
    assert sm.depth_counts == COUNTS and sm.ui_request.raw
    pool.put(0, 1)
    sm.ui_request.queue.put(("test/depth", pool.notice(0, 1, "press-9")))

    sm.state.tick()

    assert sm.message_id == "press-9"
    assert type(sm.state).__name__ == "ImagePrepState"
    sm.camera_receiver.reader.close()
    assert pool.acknowledged[0] == 0


def test_unknown_camera_format_is_rejected(monkeypatch):
    monkeypatch.setattr(depth_analysis_sm, "MQTTClient", FakeMQTTClient)
    with pytest.raises(ValueError):
        depth_analysis_sm.DepthAnalysisSM(config({"region_of_interest": [0, 0, 1, 1], "pixel_pitch_mm": [1, 1],
                                                  "camera_format": "newest"}))


def run_image_prep(camera_format):
    '''one ImagePrepState tick on a 40 x 30 image with a region of interest larger than the image'''
    machine = SimpleNamespace(camera_format=camera_format, region_of_interest=[0, 0, 80, 60], depth_counts=None,
                              extractor=None, change_state=lambda state: None)
    image = np.arange(40 * 30, dtype=np.uint16).reshape(30, 40) + 1
    ImagePrepState(machine, {"image": image}).tick()


def test_region_outside_the_image_is_not_checked_for_the_legacy_camera(caplog):
    run_image_prep("legacy")

    assert "Region of interest" not in caplog.text


def test_region_outside_the_image_is_warned_about_for_the_new_camera(caplog):
    run_image_prep("new")

    assert "Region of interest" in caplog.text
