"""Colour-preserving output that keeps the QR code scannable.

The binary dithered tone decides, per pixel, whether it must read as dark
or light. Each pixel is then coloured with the hue of the source image,
but its linear luminance is clamped into a narrow band (dark pixels stay
below `max_dark_luma`, light pixels above `min_light_luma`). The wide gap
between both bands preserves enough contrast for scanners regardless of
the source colours.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

_REC709 = np.array([0.2126, 0.7152, 0.0722])


def _srgb_to_linear(c: NDArray[np.float64]) -> NDArray[np.float64]:
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _linear_to_srgb(c: NDArray[np.float64]) -> NDArray[np.float64]:
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)


def contrast_ratio(max_dark_luma: float, min_light_luma: float) -> float:
    """WCAG-style contrast ratio between the two enforced luminance bands."""
    return (min_light_luma + 0.05) / (max_dark_luma + 0.05)


def colorize(image: NDArray[np.float64], light: NDArray[np.bool_],
             strength: float = 0.85, max_dark_luma: float = 0.08,
             min_light_luma: float = 0.70) -> NDArray[np.float64]:
    """Map a binary tone map plus source RGB to a scannable colour image.

    image: source colours in [0, 1], shape (h, w, 3).
    light: final binary tone, True where the pixel must read as light.
    strength: 0 = neutral greys, 1 = full source saturation.
    """
    lin = _srgb_to_linear(image)
    luma = lin @ _REC709
    luma = np.maximum(luma, 1e-6)
    target_luma = np.where(light, np.maximum(luma, min_light_luma),
                           np.minimum(luma, max_dark_luma))
    chroma = lin / luma[..., None]
    colored = chroma * target_luma[..., None]

    gray = np.repeat(target_luma[..., None], 3, axis=2)
    low = np.zeros_like(target_luma)
    high = np.ones_like(target_luma)
    for _ in range(14):
        mid = (low + high) / 2
        candidate = mid[..., None] * gray + (1 - mid[..., None]) * colored
        in_gamut = np.all((candidate >= -1e-9) & (candidate <= 1 + 1e-9), axis=2)
        luma_ok = np.abs(candidate @ _REC709 - target_luma) < 1e-3
        feasible = in_gamut & luma_ok
        high = np.where(feasible, mid, high)
        low = np.where(feasible, low, mid)

    mix = high[..., None]
    tinted = mix * gray + (1 - mix) * colored
    out = strength * tinted + (1 - strength) * gray
    return _linear_to_srgb(out)
