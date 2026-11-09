"""Per-pixel masks from per-label choices, without touching every pixel of a large frame."""

from numpy import ndarray, nonzero, ones, zeros


def labels_where(keep: ndarray, labels: ndarray, stats: ndarray) -> ndarray:
    """``keep[labels]``: True for each pixel whose connected-component label is kept.

    The same result as the gather, computed only inside the bounding boxes (``stats`` from
    cv2.connectedComponentsWithStats) of whichever is fewer, the kept labels or the dropped ones.
    A frame has millions of pixels but usually only a few hundred labels, so this reads far less.
    Args:
        keep: one bool per label
        labels: the label image
        stats: the label statistics, x, y, width and height first
    Returns:
        an ndarray of bools shaped like ``labels``
    """
    kept, dropped = nonzero(keep)[0], nonzero(~keep)[0]
    if len(kept) <= len(dropped):
        mask = zeros(labels.shape, bool)
        for label in kept:
            box = _box(stats, label)
            mask[box] |= labels[box] == label
        return mask
    mask = ones(labels.shape, bool)
    for label in dropped:
        box = _box(stats, label)
        mask[box] &= labels[box] != label
    return mask


def _box(stats: ndarray, label: int) -> tuple[slice, slice]:
    x, y, width, height = (int(v) for v in stats[label, :4])
    return slice(y, y + height), slice(x, x + width)
