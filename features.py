"""Feature extraction: three features for every pixel.

1. Intensity  - how dark or bright the pixel is (lungs are dark because they hold air)
2. Texture    - Local Binary Pattern (LBP), averaged over a small neighbourhood
3. Edges      - Sobel gradient magnitude, averaged over a small neighbourhood
"""

import cv2
import numpy as np
from skimage.feature import local_binary_pattern

FEATURE_NAMES = ["intensity", "lbp_texture", "sobel_edges"]


def intensity(img):
    """Grey level scaled to [0, 1]."""
    return img.astype(np.float32) / 255.0


def lbp_texture(img, points=8, radius=1, win=9):
    """Uniform LBP codes (0-9) describe the local pattern around each pixel.
    Averaging them over a win x win window turns them into a texture measure."""
    codes = local_binary_pattern(img, points, radius, method="uniform").astype(np.float32)
    return cv2.blur(codes, (win, win)) / (points + 1)


def sobel_edges(img, win=5):
    """Gradient magnitude from horizontal and vertical Sobel filters."""
    gx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    return cv2.blur(mag, (win, win)) / 1000.0


def extract(img):
    """Return an (H, W, 3) feature array for a pre-processed image."""
    return np.dstack([intensity(img), lbp_texture(img), sobel_edges(img)]).astype(np.float32)
