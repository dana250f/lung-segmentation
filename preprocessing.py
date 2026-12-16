"""Pre-processing: windowing, contrast enhancement, noise filtering and resizing."""

import cv2
import numpy as np

HU_WINDOW = (-1000, 400)   # lung + soft tissue range in Hounsfield units
SIZE = 256                 # working resolution (geometric transform)


def window(hu):
    """Clip CT values to the lung window and map them to 0-255."""
    x = np.clip(hu.astype(np.float32), *HU_WINDOW)
    return ((x - HU_WINDOW[0]) / (HU_WINDOW[1] - HU_WINDOW[0]) * 255).astype(np.uint8)


def enhance(img, clip_limit=2.0, tiles=8):
    """CLAHE: local contrast enhancement with a limit that stops noise from being amplified."""
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tiles, tiles))
    return clahe.apply(img)


def denoise(img, k=3):
    """Median filter: removes isolated noisy pixels but keeps edges sharp."""
    return cv2.medianBlur(img, k)


def resize(img, size=SIZE, is_mask=False):
    """Geometric transform: resize to a fixed size.
    Masks use nearest-neighbour so they stay binary."""
    interp = cv2.INTER_NEAREST if is_mask else cv2.INTER_AREA
    return cv2.resize(img, (size, size), interpolation=interp)


def preprocess(hu):
    """Full pre-processing chain for one CT slice. Returns a uint8 image of SIZE x SIZE."""
    x = window(hu)
    x = resize(x)
    x = enhance(x)
    x = denoise(x)
    return x


def preprocess_mask(mask):
    """Resize an expert mask to the working size and return it as a boolean array."""
    return resize((mask > 0).astype(np.uint8), is_mask=True) > 0
