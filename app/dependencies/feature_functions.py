from numpy import (
    ndarray,
    uint8,
    float32,
    float64,
    nonzero,
    median,
    column_stack,
    ones_like,
    mgrid,
    where,
    abs,
    array,
    partition,
    unique,
    zeros,
    empty,
    arange,
    arctan2,
    pi,
    percentile,
    argsort,
    searchsorted,
    int64,
    hypot,
    floor,
)
from json import dumps
from numpy.linalg import lstsq
import cv2
from logging import error, info
from dependencies.row_blocks import filter_in_row_blocks, run_in_row_blocks
from dependencies.label_masks import labels_where

class FeatureExtraction():
    '''a simple class handler for feature extraction and image processing'''
    def __init__(self, pixel_pitch_mm: list, plate_tolerance_mm: float = 3.0, min_subject_height_mm: float = 5.0, gap_close_px: int = 31, depth_support_px: int = 50, max_glare_fraction: float = 0.2, depth_counts: dict = None, depth_method: dict = None, depth_profile: dict = None, floor_calibration: dict = None, edge_check: dict = None):
        '''
        Args:
            pixel_pitch_mm: [x, y] size of one image pixel in mm
            plate_tolerance_mm: how far from the fitted plate a pixel can be and still count as plate
            min_subject_height_mm: how far above the plate a pixel must be to count as the subject
            gap_close_px: dropout gaps in the subject smaller than this are closed before outlining it
            depth_support_px: depth is the height reached by at least this many pixels, so a few
                stray pixels of glare cannot set it
            max_glare_fraction: frames where more than this share of the subject's readings were
                glare are rejected
            depth_counts: {"zero": ..., "mm_per_count": ...} when the image holds raw LJ-S counts
                (mm = (count - zero) * mm_per_count, 0 = no reading, so a height of 0 mm or below
                is still a valid pixel); None when the image is already in mm
            depth_method: how depth is taken from the subject's heights. None or {"type": "top_pixels"}:
                the height reached by depth_support_px pixels (as always). {"type": "sectors",
                "sectors": 72, "sector_percentile": 99, "across_percentile": 95, "min_sector_px": 50}:
                the subject is split into angular sectors around its centre, each sector's top height
                is its sector_percentile, and depth is the across_percentile of those tops. A false
                reading that covers only a few sectors (a reflection floating above a glossy plate)
                then cannot set the depth, while a rim or corner seen all round still does.
            depth_profile: None (as always) or {"ring_mm": 2.0, "min_ring_px": 30}: also return
                "depth_profile", the subject's median height in rings ring_mm wide round its centre,
                as JSON text (see radial_profile)
            floor_calibration: None (as always) or {width, height, degree, coefficients}: the empty
                floor's fixed shape after a plane fit, in mm, as a polynomial over the cropped image
                (see parse_floor_calibration). It is subtracted from every scan before the plate plane
                is fitted, so a part's height no longer depends on where it sits on the floor.
        '''
        if pixel_pitch_mm is None or len(pixel_pitch_mm) != 2 or min(pixel_pitch_mm) <= 0:
            raise ValueError(f"Error : pixel pitch of {pixel_pitch_mm} is not valid, must be [x, y] in mm and above 0")
        self.pixel_pitch_mm = array(pixel_pitch_mm, dtype=float32)
        self.plate_tolerance_mm = plate_tolerance_mm
        self.min_subject_height_mm = min_subject_height_mm
        self.gap_close_px = gap_close_px
        self.depth_support_px = depth_support_px
        self.max_glare_fraction = max_glare_fraction
        #: the configured scale; an image that carries its own (get_subject_details) is measured with that
        self.configured_depth_counts = parse_depth_counts(depth_counts)
        self._use_depth_counts(self.configured_depth_counts)
        self.depth_method = parse_depth_method(depth_method)
        self.depth_profile = parse_depth_profile(depth_profile)
        #: opt-in (story CH-DEP-01): flag an outline that reaches the image's edge, as it was cut off
        self.edge_check = parse_edge_check(edge_check)
        self.floor_calibration = parse_floor_calibration(floor_calibration)
        #: the calibration evaluated at every pixel of the cropped image, mm (None = no calibration)
        self.floor_mesh = None if self.floor_calibration is None else floor_mesh(self.floor_calibration)
        self.height_image = None
        self.binary_image = None

    def _use_depth_counts(self, depth_counts: dict = None) -> None:
        '''sets the scale the next measurement converts with; None means the image is in mm'''
        self.depth_zero = 0.0 if depth_counts is None else depth_counts["zero"]
        self.mm_per_count = 1.0 if depth_counts is None else depth_counts["mm_per_count"]
        self.in_counts = depth_counts is not None

    def _get_plate_heights(self, image: ndarray, valid: ndarray, step: int = 8) -> ndarray:
        '''fits a plane to the plate the subject sits on and returns each pixel's height above it
        Args:
            image: an ndarray representing the depth image in mm (or raw counts, see depth_counts)
            valid: an ndarray of bools marking the pixels that hold a measurement
            step: only every step-th pixel in x and y is used for the fit
        Returns:
            heights: an ndarray of heights above the plate in mm, 0 where invalid
        '''
        ys, xs = nonzero(valid[::step, ::step])
        ys, xs = ys * step, xs * step
        z = image[ys, xs].astype(float64)
        if self.in_counts:
            z = (z - self.depth_zero) * self.mm_per_count   # only the sampled pixels are converted
        mesh = self.floor_mesh
        if mesh is not None:
            z = z - mesh[ys, xs]
        points = column_stack([xs, ys, ones_like(xs)]).astype(float64)
        # the plate is the lowest large surface, so start from the lower half and refine
        plate = z <= median(z)
        for _ in range(6):
            coefficients = lstsq(points[plate], z[plate], rcond=None)[0]
            plate = abs(z - points @ coefficients) < self.plate_tolerance_mm
        # the plane a*x + b*y + c, evaluated by broadcasting a row of x against a column of y
        # (the same arithmetic as full coordinate grids, without building them), in row blocks
        heights = empty(image.shape, float32)
        x = arange(image.shape[1])[None, :]

        # counts: (count - zero) * scale - plane = count * scale - (plane + zero * scale)
        offset = self.depth_zero * self.mm_per_count
        scale = self.mm_per_count

        def block(top, bottom):
            y = arange(top, bottom)[:, None]
            plane = coefficients[0] * x + coefficients[1] * y + coefficients[2]
            if mesh is not None:
                plane = plane + mesh[top:bottom]
            if self.in_counts:
                heights[top:bottom] = where(valid[top:bottom], image[top:bottom] * scale - (plane + offset), 0)
            else:
                heights[top:bottom] = where(valid[top:bottom], image[top:bottom] - plane, 0)

        run_in_row_blocks(image.shape[0], block, blocks=8)
        return heights

    @staticmethod
    def _enclosed_dropouts(valid: ndarray, raised: ndarray) -> ndarray:
        '''the pixels with no reading that sit inside the floor and against the subject
        A dark or glossy plate returns almost no laser light, so most of it has no reading at all;
        the floor around it still does, so the plate shows as a hole in the floor. Holes that touch
        the edge of the image are scan margins, and holes nowhere near anything raised (a dark mark
        on an empty floor) are not a plate, so both are left out.
        Args:
            valid: an ndarray of bools marking the pixels that hold a measurement
            raised: an ndarray of bools marking the pixels above the subject height
        Returns:
            an ndarray of bools marking the dropouts that belong to the subject
        '''
        count, labels, stats, _ = cv2.connectedComponentsWithStats((~valid).view(uint8), connectivity=8)   # a bool mask read as 0/1 bytes, no copy
        h, w = valid.shape
        x, y, bw, bh = stats[:, 0], stats[:, 1], stats[:, 2], stats[:, 3]
        on_border = (x == 0) | (y == 0) | (x + bw >= w) | (y + bh >= h)
        ellipse = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        near_raised = filter_in_row_blocks(raised.view(uint8), lambda rows: cv2.dilate(rows, ellipse), 15)
        touching = zeros(count, bool)
        # only the window holding anything near the subject can mark a label
        left, top, width, height = cv2.boundingRect(near_raised)
        window = (slice(top, top + height), slice(left, left + width))
        touching[labels[window][(near_raised[window] > 0) & ~valid[window]]] = True   # marks each label present
        keep = touching & ~on_border
        keep[0] = False  # label 0 is the pixels that do have a reading
        return labels_where(keep, labels, stats)

    def _sector_depth(self, valid: ndarray) -> float:
        '''depth_method "sectors": the across_percentile of the sectors' top heights
        Args:
            valid: the pixels that hold a measurement
        Returns:
            the depth in mm; the top_pixels depth when no sector has enough readings
        '''
        method = self.depth_method
        # Deliberately the closed subject mask (raised pixels plus the dropouts enclosed against them),
        # not the hull fill that top_pixels uses: the hull also takes in floor pixels in the concave
        # parts of the outline, and on a sparse dark plate those pull each sector's top height down.
        # This is the pixel set the method was validated with; changing it changes stored depths.
        ys, xs = nonzero((self.binary_image > 0) & valid)
        heights = self.height_image[ys, xs]
        sectors = method["sectors"]
        angle = arctan2(ys - ys.mean(), xs - xs.mean())
        sector = ((angle + pi) * (sectors / (2 * pi))).astype(int64) % sectors
        order = argsort(sector, kind="stable")
        bounds = searchsorted(sector[order], arange(sectors + 1))
        tops = [percentile(heights[order[bounds[s]:bounds[s + 1]]], method["sector_percentile"])
                for s in range(sectors) if bounds[s + 1] - bounds[s] >= method["min_sector_px"]]
        if not tops:
            support = min(self.depth_support_px, heights.size)
            return float(partition(heights, -support)[-support])
        return float(percentile(tops, method["across_percentile"]))

    def _get_largest_subject(self, valid: ndarray = None):
        '''finds the largest region standing above the plate and returns its outline
        Args:
            valid: the pixels that hold a measurement; when given, dropouts enclosed by the floor
                and against the subject count as subject, so a plate that returns little laser
                light is outlined by its footprint rather than by the few readings it gave
        Returns:
            subject_hull: the convex hull of the largest region in pixels, or None if there is none
        '''
        raised = self.height_image > self.min_subject_height_mm
        if not raised.any():
            info("INFO : No subject found above the plate")
            return None
        if valid is not None:
            raised = raised | self._enclosed_dropouts(valid, raised)
        subject = raised.view(uint8)   # 0/1 bytes, no copy
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (self.gap_close_px, self.gap_close_px))
        # Close only around the subject: with a margin of twice the kernel size every pixel the
        # closing can change is inside the window, and the window edge sees only zeros, so the
        # result is the same as closing the whole image.
        x, y, width, height = cv2.boundingRect(subject)
        margin = 2 * self.gap_close_px
        top, bottom = max(y - margin, 0), min(y + height + margin, subject.shape[0])
        left, right = max(x - margin, 0), min(x + width + margin, subject.shape[1])
        self.binary_image = zeros(subject.shape, uint8)
        # an ellipse kernel runs on one core; row blocks with the kernel's full height of context
        # either side (dilation then erosion) give the identical closing in parallel
        self.binary_image[top:bottom, left:right] = filter_in_row_blocks(
            subject[top:bottom, left:right],
            lambda rows: cv2.morphologyEx(rows, cv2.MORPH_CLOSE, kernel),
            self.gap_close_px,
        ) * 255
        contours, hierachy = cv2.findContours(
            self.binary_image,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_NONE
        )
        if len(contours) == 0:
            info("INFO : No subject found above the plate")
            return None
        # the hull ignores bites taken out of the outline by dropouts along the rim
        return cv2.convexHull(max(contours, key=cv2.contourArea))

    def get_subject_details(self, image: ndarray, glare_mask: ndarray = None, depth_counts: dict = None) -> dict:
        '''Extracts the depth, perimeter and radius of the subject in mm
        Args:
            image: a np.ndarray representing the depth image in mm, 0 marks invalid pixels
                (raw LJ-S counts when depth_counts was given, 0 still marks invalid pixels)
            glare_mask: the pixels already removed from the image as glare, used to reject the
                frame when too much of the subject was glare
            depth_counts: the scale this image came with (already checked by parse_depth_counts);
                None uses the configured one
        Returns:
            details: a dictionary containing details of the subject, or False if there is no
                subject or the frame is rejected for glare'''
        self._use_depth_counts(depth_counts if depth_counts is not None else self.configured_depth_counts)
        single_channel = image if image.ndim == 2 else image[:, :, 0]
        valid = single_channel > 0
        if not valid.any():
            info("INFO : No valid pixels in image")
            return False
        if self.floor_mesh is not None and self.floor_mesh.shape != single_channel.shape:
            # a calibration made for another crop would shift the floor shape: measure nothing rather than wrong
            error(f"Error : floor_calibration is for a {self.floor_mesh.shape[1]} x {self.floor_mesh.shape[0]} image, "
                  f"this one is {single_channel.shape[1]} x {single_channel.shape[0]}; check region_of_interest. No depth measured")
            return False
        self.height_image = self._get_plate_heights(single_channel, valid)

        subject_hull = self._get_largest_subject(valid)
        if subject_hull is None:
            return False
        # everything below only concerns pixels inside the hull, so work within its bounding box
        left, top, box_w, box_h = cv2.boundingRect(subject_hull)
        box = (slice(top, top + box_h), slice(left, left + box_w))
        inside = zeros((box_h, box_w), uint8)
        inside = cv2.drawContours(inside, [subject_hull - array([left, top], dtype=subject_hull.dtype)], -1, 1, -1) > 0
        valid_box = valid[box]
        if glare_mask is not None:
            # as a share of the pixels that had a reading, dropouts would dilute it otherwise
            glare_box = glare_mask[box]
            glare_fraction = (glare_box & inside).sum() / (inside & (valid_box | glare_box)).sum()
            if glare_fraction > self.max_glare_fraction:
                info(f"INFO : frame rejected, {glare_fraction:.0%} of the subject was glare")
                return False
        hull_mm = (subject_hull.reshape(-1, 2) * self.pixel_pitch_mm).astype(float32)
        _, radius = cv2.minEnclosingCircle(hull_mm)
        subject_heights = self.height_image[box][inside & valid_box]
        support = min(self.depth_support_px, subject_heights.size)

        details = dict()
        if self.depth_method["type"] == "sectors":
            details["depth"] = self._sector_depth(valid)
        else:
            details["depth"] = float(partition(subject_heights, -support)[-support])
        details["perimeter"] = float(cv2.arcLength(hull_mm, True))
        details["radius"] = float(radius)
        # stored with a reference, so a search only compares depths measured the same way
        details["depth_method"] = self.depth_method["type"]
        if self.depth_profile is not None:
            details["depth_profile"] = dumps(self.radial_profile(valid))
        if self.edge_check is not None:
            details.update(self.edge_details(subject_hull, single_channel.shape))
        return details

    def edge_details(self, subject_hull: ndarray, shape: tuple) -> dict:
        '''How close the subject's outline comes to each side of the image (story CH-DEP-01)
        Args:
            subject_hull: the subject's convex hull, image pixels
            shape: the image's (height, width)
        Returns:
            outline_at_edge: True when the outline is closer than margin_px to any side, so part of the plate was
                probably outside the region and its perimeter and radius read short
            edge_sides: the sides it is closer than margin_px to, of "left", "top", "right", "bottom"
            edge_margin_px: the outline's smallest distance to a side, px'''
        points = subject_hull.reshape(-1, 2)
        height, width = shape[:2]
        gaps = {"left": int(points[:, 0].min()), "top": int(points[:, 1].min()),
                "right": int(width - 1 - points[:, 0].max()), "bottom": int(height - 1 - points[:, 1].max())}
        sides = [side for side, gap in gaps.items() if gap < self.edge_check["margin_px"]]
        return {"outline_at_edge": bool(sides), "edge_sides": sides, "edge_margin_px": min(gaps.values())}

    def radial_profile(self, valid: ndarray) -> list:
        '''the subject's median height above the plate in rings round its centroid, in mm
        Two parts of near-equal height and outline differ in the shape of their well and rim; the
        profile keeps that shape so database-service can compare it (its profile_match).
        Args:
            valid: the pixels that have a reading
        Returns:
            one entry per ring_mm ring from the centre outwards, rounded to PROFILE_DECIMALS; None for a
            ring with fewer than min_ring_px readings'''
        settings = self.depth_profile
        subject = self.binary_image > 0
        ys, xs = nonzero(subject)
        centre_y, centre_x = ys.mean(), xs.mean()
        ys, xs = nonzero(subject & valid)
        distance_mm = hypot((ys - centre_y) * self.pixel_pitch_mm[1], (xs - centre_x) * self.pixel_pitch_mm[0])
        rings = floor(distance_mm / settings["ring_mm"]).astype(int64)
        heights = self.height_image[ys, xs]
        order = argsort(rings, kind="stable")
        rings, heights = rings[order], heights[order]
        starts = searchsorted(rings, arange(rings.max() + 2))
        profile = []
        for start, end in zip(starts[:-1], starts[1:]):
            if end - start < settings["min_ring_px"]:
                profile.append(None)
            else:
                profile.append(round(float(median(heights[start:end])), PROFILE_DECIMALS))
        return profile


DEPTH_COUNTS_KEYS = ("zero", "mm_per_count")


def parse_depth_counts(depth_counts) -> dict:
    '''image_options.depth_counts: absent (images in mm) or {zero, mm_per_count}; checked at start-up
    Returns:
        None, or {"zero": float, "mm_per_count": float}
    '''
    if depth_counts is None:
        return None
    if not isinstance(depth_counts, dict) or set(depth_counts) != set(DEPTH_COUNTS_KEYS):
        raise ValueError(f"Error : image_options.depth_counts must have exactly the keys {DEPTH_COUNTS_KEYS}, not {depth_counts!r}")
    for key in DEPTH_COUNTS_KEYS:
        value = depth_counts[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"Error : image_options.depth_counts.{key} must be a number, not {value!r}")
    if depth_counts["mm_per_count"] <= 0:
        raise ValueError(f"Error : image_options.depth_counts.mm_per_count must be above 0, not {depth_counts['mm_per_count']!r}")
    return {key: float(depth_counts[key]) for key in DEPTH_COUNTS_KEYS}


FLOOR_CALIBRATION_KEYS = ("width", "height", "degree", "coefficients")
FLOOR_CALIBRATION_MAX_DEGREE = 8


def floor_terms(u: ndarray, v: ndarray, degree: int) -> list:
    '''the polynomial terms u**i * v**j with i + j <= degree, in the order the coefficients are stored:
    by total degree, then by falling power of u (1; u, v; u², uv, v²; ...)
    Args:
        u, v: pixel x and y scaled to -1..1 over the calibrated image (broadcastable)'''
    return [u ** (total - j) * v ** j for total in range(degree + 1) for j in range(total + 1)]


def floor_term_count(degree: int) -> int:
    return (degree + 1) * (degree + 2) // 2


def parse_floor_calibration(floor_calibration) -> dict:
    '''image_options.floor_calibration: absent/False = none (as always), or {width, height, degree, coefficients}
    width, height: the cropped image it was made for, in pixels; degree: of the polynomial; coefficients: one
    number per floor_terms term, mm. Made from scans of the floor by the floor_calibration tool (orchestrator
    tools/floor_calibration). Stored references must be re-measured with the same calibration.
    Returns:
        None, or the settings with the coefficients as floats'''
    if floor_calibration is None or floor_calibration is False:
        return None
    if not isinstance(floor_calibration, dict) or set(floor_calibration) != set(FLOOR_CALIBRATION_KEYS):
        raise ValueError(f"Error : image_options.floor_calibration must have exactly the keys {FLOOR_CALIBRATION_KEYS}")
    for key in ("width", "height"):
        value = floor_calibration[key]
        if not isinstance(value, int) or isinstance(value, bool) or value < 2:
            raise ValueError(f"Error : image_options.floor_calibration.{key} must be a whole number of pixels, 2 or more")
    degree = floor_calibration["degree"]
    if not isinstance(degree, int) or isinstance(degree, bool) or not 1 <= degree <= FLOOR_CALIBRATION_MAX_DEGREE:
        raise ValueError(f"Error : image_options.floor_calibration.degree must be a whole number, 1-{FLOOR_CALIBRATION_MAX_DEGREE}")
    coefficients = floor_calibration["coefficients"]
    if not isinstance(coefficients, (list, tuple)) or len(coefficients) != floor_term_count(degree) or any(
            isinstance(c, bool) or not isinstance(c, (int, float)) for c in coefficients):
        raise ValueError(f"Error : image_options.floor_calibration.coefficients must be {floor_term_count(degree)} numbers for degree {degree}")
    return {"width": floor_calibration["width"], "height": floor_calibration["height"], "degree": degree,
            "coefficients": [float(c) for c in coefficients]}


def floor_mesh(calibration: dict) -> ndarray:
    '''the calibration evaluated at every pixel of the image it was made for, mm, float32'''
    width, height = calibration["width"], calibration["height"]
    u = (arange(width, dtype=float64) * (2.0 / (width - 1)) - 1.0)[None, :]
    v = (arange(height, dtype=float64) * (2.0 / (height - 1)) - 1.0)[:, None]
    mesh = zeros((height, width), float64)
    for coefficient, term in zip(calibration["coefficients"], floor_terms(u, v, calibration["degree"])):
        mesh += coefficient * term
    return mesh.astype(float32)


DEPTH_METHODS = ("top_pixels", "sectors")
SECTOR_DEFAULTS = {"sectors": 72, "sector_percentile": 99.0, "across_percentile": 95.0, "min_sector_px": 50}
PROFILE_DEFAULTS = {"ring_mm": 2.0, "min_ring_px": 30}
PROFILE_DECIMALS = 3      # 1 um, well below the LJ-S640 pixel noise (~0.02 mm)


def parse_depth_profile(depth_profile) -> dict:
    '''image_options.depth_profile: absent/False = no profile (as always), True or {ring_mm, min_ring_px}
    Returns:
        None, or the settings with defaults filled in'''
    if depth_profile is None or depth_profile is False:
        return None
    if depth_profile is True:
        depth_profile = {}
    if not isinstance(depth_profile, dict):
        raise ValueError(f"Error : image_options.depth_profile must be true or {{ring_mm, min_ring_px}}, not {depth_profile!r}")
    unknown = set(depth_profile) - set(PROFILE_DEFAULTS)
    if unknown:
        raise ValueError(f"Error : image_options.depth_profile has unknown keys {sorted(unknown)}")
    settings = {**PROFILE_DEFAULTS, **depth_profile}
    if not isinstance(settings["ring_mm"], (int, float)) or isinstance(settings["ring_mm"], bool) or settings["ring_mm"] <= 0:
        raise ValueError("Error : image_options.depth_profile.ring_mm must be a number above 0")
    if not isinstance(settings["min_ring_px"], int) or isinstance(settings["min_ring_px"], bool) or settings["min_ring_px"] < 1:
        raise ValueError("Error : image_options.depth_profile.min_ring_px must be a whole number, 1 or more")
    return settings


EDGE_CHECK_DEFAULTS = {"margin_px": 5}


def parse_edge_check(edge_check) -> dict:
    '''image_options.edge_check: absent/False = off (as always), True or {margin_px}; checked at start-up
    Returns:
        None, or the settings with defaults filled in'''
    if edge_check is None or edge_check is False:
        return None
    if edge_check is True:
        edge_check = {}
    if not isinstance(edge_check, dict):
        raise ValueError(f"Error : image_options.edge_check must be true or {{margin_px}}, not {edge_check!r}")
    unknown = set(edge_check) - set(EDGE_CHECK_DEFAULTS)
    if unknown:
        raise ValueError(f"Error : image_options.edge_check has unknown keys {sorted(unknown)}")
    settings = {**EDGE_CHECK_DEFAULTS, **edge_check}
    margin = settings["margin_px"]
    if not isinstance(margin, int) or isinstance(margin, bool) or margin < 0:
        raise ValueError("Error : image_options.edge_check.margin_px must be a whole number, 0 or more")
    return settings


def parse_depth_method(depth_method) -> dict:
    '''image_options.depth_method: absent, a method name, or {type, ...settings}; checked at start-up
    Returns:
        {"type": "top_pixels"} or {"type": "sectors", **settings}
    '''
    if depth_method is None:
        return {"type": "top_pixels"}
    if isinstance(depth_method, str):
        depth_method = {"type": depth_method}
    if not isinstance(depth_method, dict) or depth_method.get("type") not in DEPTH_METHODS:
        raise ValueError(f"Error : image_options.depth_method type must be one of {DEPTH_METHODS}, not {depth_method!r}")
    if depth_method["type"] == "top_pixels":
        return {"type": "top_pixels"}
    unknown = set(depth_method) - set(SECTOR_DEFAULTS) - {"type"}
    if unknown:
        raise ValueError(f"Error : image_options.depth_method has unknown keys {sorted(unknown)}")
    method = {"type": "sectors", **SECTOR_DEFAULTS, **{k: v for k, v in depth_method.items() if k != "type"}}
    if not isinstance(method["sectors"], int) or method["sectors"] < 4:
        raise ValueError("Error : image_options.depth_method.sectors must be a whole number, 4 or more")
    for key in ("sector_percentile", "across_percentile"):
        if not isinstance(method[key], (int, float)) or not 0 <= method[key] <= 100:
            raise ValueError(f"Error : image_options.depth_method.{key} must be 0-100")
    if not isinstance(method["min_sector_px"], int) or method["min_sector_px"] < 1:
        raise ValueError("Error : image_options.depth_method.min_sector_px must be a whole number, 1 or more")
    return method
