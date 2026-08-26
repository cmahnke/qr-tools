"""Error diffusion passes for dithered QR codes.

Ports the algorithm from https://www.andrewt.net/dithered-qr-codes:
data-module pixels are pinned to their QR value and their quantisation
error is spread over all eight neighbours; every remaining "free" pixel
is thresholded with a Floyd-Steinberg style pass that only diffuses into
other free pixels.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def fudge_data_points(image: NDArray[np.float64],
                      target: NDArray[np.bool_],
                      data: NDArray[np.bool_],
                      fraction: float) -> int:
    """Flip the `fraction` worst-matching data pixels to the image tone."""
    if fraction <= 0:
        return 0
    ys, xs = np.nonzero(data)
    errors = np.abs(image[ys, xs] - target[ys, xs])
    order = np.argsort(errors)[::-1]
    count = int(len(order) * min(fraction, 1.0))
    flipped = ys[order[:count]], xs[order[:count]]
    target[flipped] = image[flipped] >= 0.5
    return count


def diffuse_data_points(image: NDArray[np.float64],
                        target: NDArray[np.bool_],
                        data: NDArray[np.bool_]) -> None:
    """Pin data pixels to their QR tone and diffuse the error outwards."""
    size = image.shape[0]
    weights = [(-1, 0, 3 / 16), (1, 0, 3 / 16), (0, -1, 3 / 16), (0, 1, 3 / 16),
               (-1, -1, 1 / 16), (-1, 1, 1 / 16), (1, -1, 1 / 16), (1, 1, 1 / 16)]
    for y, x in np.argwhere(data):
        value = float(target[y, x])
        error = image[y, x] - value
        image[y, x] = value
        for dy, dx, w in weights:
            ny, nx = y + dy, x + dx
            if 0 <= ny < size and 0 <= nx < size:
                image[ny, nx] += error * w


def diffuse_free_points(image: NDArray[np.float64],
                        free: NDArray[np.bool_]) -> None:
    """Threshold every free pixel, diffusing errors only into free pixels."""
    size = image.shape[0]
    offsets = [(0, 1, 7), (-1, 1, 3), (1, 0, 5), (1, 1, 1)]
    for y, x in np.argwhere(free):
        value = image[y, x]
        actual = float(value >= 0.5)
        error = value - actual
        image[y, x] = actual
        total = 0
        neighbours = []
        for dy, dx, w in offsets:
            ny, nx = y + dy, x + dx
            if 0 <= ny < size and 0 <= nx < size and free[ny, nx]:
                total += w
                neighbours.append((ny, nx, w))
        if not total:
            continue
        for ny, nx, w in neighbours:
            image[ny, nx] += error * w / total
