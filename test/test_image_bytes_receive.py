"""Depth images sent by camera-service as raw bytes are paired by message_id and decode like base64 ones."""

import base64
import json

import cv2
import numpy as np

from dependencies.image_functions import decode_image_text
from dependencies.mqtt.binary_image_packet_class import BinaryImagePacketClass
from dependencies.mqtt.mqtt_functions import check_for_messages
from dependencies.mqtt.topic import Topic

# uint16 millimetres, as the depth camera sends them (PNG keeps 16 bits)
DEPTH = (np.arange(48 * 64, dtype=np.uint16).reshape(48, 64) * 20)


def _strips(image, count):
    rows = np.array_split(np.arange(image.shape[0]), count)
    return tuple(cv2.imencode(".png", image[r[0]:r[-1] + 1])[1].tobytes() for r in rows)


def _topic():
    return Topic({"mqtt_ip": "unused", "mqtt_port": 0},
                 {"name": "receive_depth_image", "topic": "site/camera/depth_1/image",
                  "is_subscribe": False, "is_trigger": True, "timout": 0.2})


def test_raw_strips_decode_to_the_same_uint16_image_as_base64_strips():
    strips = _strips(DEPTH, 8)
    text = "|".join(base64.b64encode(s).decode("ascii") for s in strips)

    from_bytes = decode_image_text(strips)

    assert from_bytes.dtype == np.uint16
    assert np.array_equal(from_bytes, decode_image_text(text))
    assert np.array_equal(from_bytes, DEPTH)


def test_trigger_packet_flagged_true_arrives_with_its_strips():
    topic = _topic()
    topic.image_bytes.put(BinaryImagePacketClass("uid-1", "default", _strips(DEPTH, 8)).to_bytes())
    topic.queue.put(json.dumps({"image": True, "image_id": "default", "message_id": "uid-1"}))

    message = check_for_messages(topic)

    assert np.array_equal(decode_image_text(message["image"]), DEPTH)


def test_trigger_packet_flagged_false_is_treated_as_no_image():
    topic = _topic()
    topic.queue.put(json.dumps({"image": False, "image_id": "default", "message_id": "uid-1"}))

    message = check_for_messages(topic)

    assert message["image"] is None   # IdleState then stays idle, as for any packet without an image
