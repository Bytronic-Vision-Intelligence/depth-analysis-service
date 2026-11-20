from base64 import b64decode
from concurrent.futures import ThreadPoolExecutor
from os import cpu_count
from cv2 import IMREAD_UNCHANGED, imdecode, getStructuringElement, connectedComponentsWithStats, dilate, erode, subtract, MORPH_RECT, CC_STAT_AREA
from numpy import frombuffer, uint8, uint16, float32, ndarray, where, zeros, ones, isin, arange, vstack, empty_like, iinfo
from logging import info
from dependencies.row_blocks import filter_in_row_blocks, run_in_row_blocks
from dependencies.label_masks import labels_where

class Image():
    '''A class containing image processing functions'''
    def __init__(self, image:ndarray, region_of_interest:list, mm_per_count:float = 1.0):
        '''
        Args:
            image: the depth image, 0 marks invalid pixels
            region_of_interest: [left, top, right, bottom] in pixels
            mm_per_count: mm per unit of the image's values, 1 when the image is already in mm;
                the spike threshold is in mm so it needs this for raw LJ-S counts
        '''
        self.region_of_interest = region_of_interest

        self.image = image
        self.cropped_image = self._crop_image(image,self.region_of_interest)
        self.spike_mask = find_spikes(self.cropped_image, value_scale=mm_per_count)
        self.cropped_image = remove_spikes(self.cropped_image, self.spike_mask)

    def _crop_image(self, image:ndarray, region_of_interest:list):
        '''crops an image to a specified region of interest
        Args:
            image: an ndarray representing the image
            region_of_interest: a list containing the left, top, right and bottom positions as floats
        returns:
            cropped_image: an ndarray representing the cropped image
        '''
        cropped_image = image[region_of_interest[1]:region_of_interest[3], region_of_interest[0]: region_of_interest[2]]
        return cropped_image

def find_spikes(image: ndarray, max_width: int = 51, min_jump: float = 5, min_area: int = 200, search_distance: int = 15, value_scale: float = 1.0) -> ndarray:
    '''finds glare spikes and dips in a depth image
    Glare from the LJ-S shows up as streaks a few pixels wide in x, running along y, that
    jump above or below the pixels either side. An opening (closing for dips) max_width
    wide in x gives the surface without anything narrower, so the check depends on width
    not height and a large subject is left alone however high it is. Only x is checked
    because a deep bowl's rim is narrow in y where it runs across the image. Fragments of
    glare left stranded between dropouts have no surface to compare against, so small
    patches next to a spike are included too.
    Args:
        image: an ndarray representing the depth image, 0 marks invalid pixels
        max_width: odd width in pixels, wider than the widest spike but narrower than the subject
        min_jump: how far a pixel must stand above or below the surface to count as a spike
        min_area: patches of valid pixels smaller than this many pixels next to a spike are included
        search_distance: how close in pixels a patch must be to a spike to be included
        value_scale: mm per unit of the image's values (1 for a depth image in mm, 0.0102 for
            LJ-S counts), min_jump is in mm and is converted to the image's units
    Returns:
        spikes: an ndarray of bools marking the spike pixels
    '''
    single_channel = image if image.ndim == 2 else image[:, :, 0]
    valid = single_channel > 0
    if not valid.any():
        return zeros(valid.shape, bool)
    min_jump = min_jump / value_scale   # in the image's own units; unchanged for value_scale 1
    kernel = getStructuringElement(MORPH_RECT, (max_width, 1))
    # invalid pixels must neither pull the surface down nor push it up, otherwise a streak
    # with dropouts beside it looks as wide as the dropouts
    out_of_range = float32(1e6)
    spikes = zeros(valid.shape, bool)

    def block(top, bottom):
        # the kernel is one row tall, so each row's result depends on that row alone
        v, x = valid[top:bottom], single_channel[top:bottom]
        if x.dtype in (uint8, uint16) and x.max() < iinfo(x.dtype).max:
            spikes[top:bottom] = _spike_rows_unsigned(v, x, kernel, min_jump)
            return
        # the float copy is made per block, in parallel, rather than for the whole frame up front
        x = x.astype(float32)
        opened = dilate(where(v, erode(where(v, x, out_of_range), kernel), -out_of_range), kernel)
        closed = erode(where(v, dilate(where(v, x, -out_of_range), kernel), out_of_range), kernel)
        spikes[top:bottom] = v & ((x - opened > min_jump) | (closed - x > min_jump))

    run_in_row_blocks(valid.shape[0], block, blocks=8)
    if not spikes.any():
        return spikes

    # only patches near a spike, so isolated specks of real surface such as a rim are kept
    count, labels, stats, _ = connectedComponentsWithStats((valid & ~spikes).view(uint8), connectivity=8)   # 0/1 bytes, no copy
    square = ones((search_distance, search_distance), uint8)
    near_spike = filter_in_row_blocks(spikes.view(uint8), lambda rows: dilate(rows, square), search_distance) > 0
    small = stats[:, CC_STAT_AREA] < min_area
    small &= isin(arange(count), labels[near_spike])
    small[0] = False
    return spikes | labels_where(small, labels, stats)

def _spike_rows_unsigned(valid: ndarray, values: ndarray, kernel: ndarray, min_jump: float) -> ndarray:
    '''find_spikes' opening and closing test on unsigned integer rows, without a float copy
    The same arithmetic as the float version: invalid pixels are 0 (below every valid value, as
    -1e6 is) or the type's maximum (above every valid value, which the caller checks, as 1e6 is),
    and min/max filters give the same values on integers as on their float copies. A difference
    that would be negative saturates to 0, which is not above min_jump either.
    Args:
        valid: the rows' valid-pixel mask
        values: the rows' values, uint8 or uint16, all below the type's maximum
        kernel: the one-row structuring element
        min_jump: how far a pixel must stand above or below the surface to count as a spike
    Returns:
        an ndarray of bools marking the spike pixels in these rows
    '''
    low, high = values.dtype.type(0), values.dtype.type(iinfo(values.dtype).max)
    opened = dilate(where(valid, erode(where(valid, values, high), kernel), low), kernel)
    closed = erode(where(valid, dilate(where(valid, values, low), kernel), high), kernel)
    return valid & ((subtract(values, opened) > min_jump) | (subtract(closed, values) > min_jump))

def remove_spikes(image: ndarray, spikes: ndarray = None) -> ndarray:
    '''sets glare spikes and dips to 0 so they are treated like any other invalid pixel
    Args:
        image: an ndarray representing the depth image, 0 marks invalid pixels
        spikes: the mask from find_spikes, found from the image when not given
    Returns:
        cleaned: a copy of the image with spikes set to 0
    '''
    if spikes is None:
        spikes = find_spikes(image)
    if spikes.any():
        info(f"INFO : removed {int(spikes.sum())} spike pixels")
    cleaned = empty_like(image)

    def block(top, bottom):
        cleaned[top:bottom] = image[top:bottom]
        cleaned[top:bottom][spikes[top:bottom]] = 0

    run_in_row_blocks(image.shape[0], block, blocks=8)
    return cleaned

def extract_image(encoded_image: str) -> bytes:
    """Decode base64 image bytes from a camera packet."""
    encoded = str(encoded_image).strip()
    if encoded.lower().startswith("data:") and "," in encoded:
        encoded = encoded.split(",", 1)[1]
    encoded = "".join(encoded.split())
    padding = (-len(encoded)) % 4
    if padding:
        encoded += "=" * padding
    return b64decode(encoded, validate=False)

def decode_image_from_bytes(data: bytes) -> ndarray:
    """Decode image bytes into an ndarray."""
    if len(data) < 1:
        raise ValueError("Empty image bytes.")

    # keep the native dtype, depth arrives as uint16 mm and casting to uint8 wraps anything over 255
    image = imdecode(frombuffer(data, uint8), IMREAD_UNCHANGED)
    if image is None:
        raise ValueError("Could not decode image bytes.")
    return image

#: camera-service joins the base64 of an image sent as strips with this (it never appears in base64)
STRIP_SEPARATOR = "|"
_STRIP_POOL = None

def decode_image_text(encoded_image: "str | tuple[bytes, ...]") -> ndarray:
    """Decode a camera packet's image: one encoded image, or strips (base64 joined by "|",
    or a tuple of raw bytes) that are decoded side by side and stacked top to bottom."""
    if isinstance(encoded_image, (tuple, list)):
        # camera-service publish_bytes: the strips arrive as raw bytes, no base64 to undo
        parts, decode = list(encoded_image), decode_image_from_bytes
    else:
        parts = str(encoded_image).split(STRIP_SEPARATOR)
        decode = lambda part: decode_image_from_bytes(extract_image(part))
    if len(parts) == 1:
        return decode(parts[0])
    global _STRIP_POOL
    if _STRIP_POOL is None:
        _STRIP_POOL = ThreadPoolExecutor(max_workers=min(8, cpu_count() or 1), thread_name_prefix="image_strip")
    strips = list(_STRIP_POOL.map(decode, parts))
    return vstack(strips)
