'''Opt-in raw capture: keep every depth image as received, so a trial can be replayed through depth-analysis later.

image_options.save_raw: absent = off (as always), or {directory: <folder>}. Each image is written as
<time>_<message_id>.npy (the array exactly as received, raw counts) with a .json beside it (message_id, time,
depth_counts, shape, dtype). The array is copied at once, because a camera-service-new frame may be a view of
shared memory that is released after the analysis, and written on a background thread so the press is not slowed.
A write that fails is logged and the press carries on.'''
import json
import threading
from datetime import datetime
from logging import getLogger
from pathlib import Path

import numpy as np

logger = getLogger(__name__)


def parse_save_raw(settings) -> "RawCapture | None":
    '''image_options.save_raw: absent, None or false = off; {directory: path} = on
    Raises:
        ValueError at start-up for anything else, or a directory that cannot be made'''
    if settings is None or settings is False:
        return None
    if not isinstance(settings, dict) or set(settings) != {"directory"} or not isinstance(settings["directory"], str) \
            or not settings["directory"].strip():
        raise ValueError(f"Error : image_options.save_raw must be {{directory: <folder>}}, not {settings!r}")
    directory = Path(settings["directory"])
    directory.mkdir(parents=True, exist_ok=True)
    return RawCapture(directory)


class RawCapture:
    def __init__(self, directory: Path):
        self.directory = Path(directory)
        self._threads = []

    def save(self, image, message_id=None, depth_counts=None) -> threading.Thread:
        '''copies image now and writes it on a background thread; returns the thread'''
        array = np.array(image, copy=True)
        now = datetime.now()
        stem = f"{now:%Y%m%d-%H%M%S-%f}_{message_id or 'no-id'}"
        meta = dict(message_id=message_id, time=now.isoformat(), depth_counts=depth_counts,
                    shape=list(array.shape), dtype=str(array.dtype))
        thread = threading.Thread(target=self._write, args=(stem, array, meta), daemon=True)
        thread.start()
        self._threads = [t for t in self._threads if t.is_alive()] + [thread]
        return thread

    def _write(self, stem, array, meta):
        try:
            np.save(self.directory / f"{stem}.npy", array)
            (self.directory / f"{stem}.json").write_text(json.dumps(meta), encoding="utf-8")
        except Exception as error:   # never stop the press for a capture
            logger.warning("Raw capture %s not written: %s", stem, error)
