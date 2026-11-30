from dataclasses import dataclass

import numpy as np
from scipy.ndimage import maximum_filter, minimum_filter

PRIMARY = ('scene', 'observed', 'U')
CROSS_BITS = {'sky': 1, 'motion': 2, 'semi': 4, 'band': 8, 'depth_invalid': 16}


@dataclass
class Regions:
    labels: np.ndarray
    cross: np.ndarray
    masks: dict
    areas: dict


def partition(mask, visible, *, width=3, sky=None, motion=None, alpha=None, depth_valid=None):
    mask, visible = np.asarray(mask, bool), np.asarray(visible, bool)
    if mask.shape != visible.shape or mask.ndim not in (2, 3):
        raise ValueError('mask and V must be matching HW or NHW arrays')
    if type(width) is not int or width < 0:
        raise ValueError('void width must be a nonnegative integer radius')
    size = (1,) * (mask.ndim - 2) + (2 * width + 1, 2 * width + 1)
    void = maximum_filter(mask, size=size, mode='nearest') ^ minimum_filter(mask, size=size, mode='nearest')
    E = ~void
    masks = dict(scene=E & ~mask, observed=E & mask & visible, U=E & mask & ~visible,
                 E=E, S=E & (~mask | visible), void=void)
    labels = np.zeros(mask.shape, np.uint8)
    for value, key in enumerate(PRIMARY, 1):
        labels[masks[key]] = value
    cross = void.astype(np.uint8) * CROSS_BITS['band']
    diagnostics = dict(sky=sky, motion=motion, semi=None if alpha is None else (~mask & (np.asarray(alpha) >= .05)),
                       depth_invalid=None if depth_valid is None else ~np.asarray(depth_valid, bool))
    for name, diagnostic in diagnostics.items():
        if diagnostic is None:
            continue
        diagnostic = np.broadcast_to(np.asarray(diagnostic, bool), mask.shape)
        cross |= diagnostic.astype(np.uint8) * CROSS_BITS[name]
        masks['diagnostic_' + name] = diagnostic
    return Regions(labels, cross, masks, {key: int(value.sum()) for key, value in masks.items()})
