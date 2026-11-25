"""Depth images from camera-service-new: shared-memory notices or MQTT binary frames.

The camera publishes on the image topic either a JSON image notice (publish.image_transport:
shared_memory, the pixels are in shared memory) or a binary frame, possibly split into a chunk
trail on <image_topic>/<n>. The camera's setting decides, this service needs none of its own.
The decision is the one inference-worker makes: a payload starting with "{" is a notice.

This service is the depth camera's acknowledging reader (SharedImageReader(acknowledge=True)),
configurable. An image that was overwritten before or while it was copied is skipped with a
warning, never retried.
"""

from __future__ import annotations

from logging import getLogger
from queue import Empty, Queue

from numpy import ndarray, uint16

from .chunk_assembler import ChunkAssembler
from .image_frame import ImageFrameError, decode_image, unpack_frame
from .shared_image_reader import SharedImageError, SharedImageReader, is_image_notice

logger = getLogger(__name__)


class CameraImageReceiver:
    '''Turns the (topic, payload) pairs queued from the image topic into depth images, main thread only'''

    def __init__(self, queue: Queue, image_topic: str, acknowledge: bool = True,
                 chunk_timeout_s: float = 5.0, max_pending_images: int = 4):
        self.queue = queue
        self.image_topic = image_topic
        self.reader = SharedImageReader(acknowledge=acknowledge)
        self.assembler = ChunkAssembler(image_topic, chunk_timeout_s, max_pending_images)

    def poll(self) -> dict:
        '''Takes one queued message and returns {"image": ndarray, "message_id": ..., "depth_counts": ...}
        once it completes a depth image, else {"image": None}; never raises for a bad image'''
        try:
            topic, payload = self.queue.get_nowait()
        except Empty:
            return {"image": None}
        try:
            received = self._image(topic, payload)
        except (ImageFrameError, SharedImageError) as error:
            logger.warning("Ignored image on %s: %s", topic, error)
            return {"image": None}
        except Exception:  # noqa: BLE001 - one bad image must never stop the service
            logger.exception("Image on %s could not be handled", topic)
            return {"image": None}
        if received is None:
            return {"image": None}
        header, image = received
        if image.ndim != 2 or image.dtype != uint16:
            logger.warning("Ignored image %s: depth must be mono16, got %s %s",
                           header.get("message_id"), header.get("pixel_format"), image.dtype)
            return {"image": None}
        # depth_counts: the camera's own scale for raw height counts, when it sends one
        return {"image": image, "message_id": header.get("message_id"), "depth_counts": header.get("depth_counts")}

    def _image(self, topic: str, payload: bytes) -> "tuple[dict, ndarray] | None":
        if topic == self.image_topic and is_image_notice(payload):
            return self.reader.read(payload)
        frame = self.assembler.add(topic, payload)
        if frame is None:
            return None
        header, body = unpack_frame(frame)
        return header, decode_image(header, body)
