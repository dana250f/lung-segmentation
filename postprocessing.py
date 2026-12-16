"""Post-processing: turn a raw pixel classification into a clean lung mask."""

import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import remove_small_holes
from skimage.segmentation import clear_border


def remove_outside_air(bw):
    """Air outside the body touches the image border; the lungs never do."""
    return clear_border(bw)


def keep_lungs(bw, n=2, min_frac=0.005):
    """Keep the n largest regions (the two lungs) if each covers at least min_frac of the image."""
    labels, count = ndi.label(bw)
    if count == 0:
        return bw
    areas = ndi.sum(bw, labels, range(1, count + 1))
    keep = [i + 1 for i in np.argsort(areas)[::-1][:n] if areas[i] >= min_frac * bw.size]
    return np.isin(labels, keep)


def fill_and_smooth(bw, max_hole=400, radius=3):
    """Fill holes left by blood vessels, then smooth the border with a closing."""
    bw = remove_small_holes(bw, max_hole)
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    return cv2.morphologyEx(bw.astype(np.uint8), cv2.MORPH_CLOSE, disk) > 0


def postprocess(bw):
    """Apply the three cleaning steps in order and return the final lung mask."""
    bw = remove_outside_air(bw)
    bw = keep_lungs(bw)
    return fill_and_smooth(bw)
