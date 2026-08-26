"""Load raster or SVG source images as float arrays for dithering."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PIL import Image

SVG_EXTENSIONS = {".svg", ".svgz"}
SVG_SUPERSAMPLE = 4


def _rasterize_svg(path: Path, size: int) -> Image.Image:
    """Rasterize an SVG file to a square PIL image of `size` pixels."""
    target = size * SVG_SUPERSAMPLE
    png_bytes = None
    try:
        import cairosvg

        png_bytes = cairosvg.svg2png(url=str(path), output_width=target,
                                     output_height=target)
    except ImportError:
        pass
    if png_bytes is None:
        try:
            from renderPM import drawToString
            from svglib.svglib import svg2rlg

            drawing = svg2rlg(str(path))
            factor = target / max(drawing.width, drawing.height)
            drawing.scale(factor, factor)
            drawing.width = target
            drawing.height = target
            png_bytes = drawToString(drawing, fmt="PNG")
        except ImportError:
            raise RuntimeError(
                "SVG input requires 'cairosvg' (recommended) or "
                "'svglib' + 'reportlab'. Install one with: "
                "pip install cairosvg"
            ) from None
    return Image.open(BytesIO(png_bytes))


def load_image(path: str | Path | None, size: int) -> tuple[NDArray[np.float64], NDArray[np.float64] | None]:
    """Load an image resized to (size, size).

    Returns (rgb, gray) with values in [0, 1]; rgb has shape (size, size, 3).
    If path is None, returns (None, None).
    """
    if path is None:
        return None, None
    path = Path(path)
    if path.suffix.lower() in SVG_EXTENSIONS:
        img = _rasterize_svg(path, size)
    else:
        img = Image.open(path)
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        img = Image.alpha_composite(background, rgba)
    img = img.convert("RGB").resize((size, size), Image.LANCZOS)
    rgb = np.asarray(img, dtype=np.float64) / 255.0
    gray = rgb @ np.array([0.299, 0.587, 0.114])
    return rgb, gray


def adjust_tone(gray: NDArray[np.float64], gamma: float = 1.0,
                contrast: float = 1.0, brightness: float = 0.0,
                lo: float = 0.0, hi: float = 1.0) -> NDArray[np.float64]:
    """Apply gamma/contrast/brightness adjustments and clamp to [lo, hi]."""
    out = np.clip(gray, 0.0, 1.0) ** gamma
    out = (out - 0.5) * contrast + brightness + 0.5
    return np.clip(out, lo, hi)
