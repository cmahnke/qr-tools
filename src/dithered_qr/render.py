"""Output renderers: PNG, SVG and ASCII art."""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

import numpy as np
from numpy.typing import NDArray
from PIL import Image


def _dark_runs(row: NDArray[np.bool_]) -> Iterator[tuple[int, int]]:
    """Yield (start, length) for each run of True values in a row."""
    start = None
    for x, value in enumerate(row):
        if value and start is None:
            start = x
        elif not value and start is not None:
            yield start, x - start
            start = None
    if start is not None:
        yield start, len(row) - start


def _hex(rgb: tuple[int, int, int]) -> str:
    return "#{:02x}{:02x}{:02x}".format(*rgb)


def _maximal_rects(mask: NDArray[np.bool_]) -> list[tuple[int, int, int, int]]:
    """Find maximal rectangles in a binary mask using greedy scanline extension.

    Returns list of (x, y, width, height) tuples.
    """
    h, w = mask.shape
    rects: list[tuple[int, int, int, int]] = []
    pending: list[tuple[int, int, int, int]] = []

    for y in range(h + 1):
        runs: list[tuple[int, int]] = []
        if y < h:
            for x, length in _dark_runs(mask[y]):
                runs.append((x, length))

        matched_pending: list[tuple[int, int, int, int]] = []
        current_runs = list(runs)

        for px, py, pw, ph in pending:
            found = False
            for i, (cx, cw) in enumerate(current_runs):
                if cx == px and cw == pw:
                    matched_pending.append((px, py, pw, ph + 1))
                    current_runs.pop(i)
                    found = True
                    break
            if not found:
                rects.append((px, py, pw, ph))

        pending = matched_pending
        for cx, cw in current_runs:
            pending.append((cx, y, cw, 1))

    return rects


def save_svg(tone: NDArray[np.bool_], rgb: NDArray[np.uint8] | None,
             path: str | Path, pixel_size: int, margin_dither: int,
             invert: bool = False) -> Path:
    """Write the dithered result as SVG with 2D-merged rectangles.

    tone: binary tone at dither resolution, True = light (already inverted
          by the caller when --invert is set).
    rgb: optional colour image at dither resolution (uint8 HxWx3); when given
         the SVG keeps the colours, otherwise dark/light tones are used.
    """
    size = tone.shape[0]
    canvas = size + 2 * margin_dither
    background = (0, 0, 0) if invert else (255, 255, 255)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" '
        f'viewBox="0 0 {canvas} {canvas}" '
        f'width="{canvas * pixel_size}" height="{canvas * pixel_size}" '
        f'shape-rendering="crispEdges">',
        f'<rect width="{canvas}" height="{canvas}" fill="{_hex(background)}"/>',
    ]
    dark = tone <= 0.5
    for x, y, w, h in _maximal_rects(dark):
        if rgb is None:
            parts.append(f'<rect x="{x + margin_dither}" y="{y + margin_dither}" '
                         f'width="{w}" height="{h}" fill="#000000"/>')
        else:
            colour = tuple(int(v) for v in rgb[y, x])
            if colour == background:
                continue
            parts.append(f'<rect x="{x + margin_dither}" y="{y + margin_dither}" '
                         f'width="{w}" height="{h}" '
                         f'fill="{_hex(colour)}"/>')
    parts.append("</svg>")
    path = Path(path)
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")
    return path


def save_txt(tone: NDArray[np.bool_], path: str | Path, margin_dither: int,
             dark_char: str = "#", light_char: str = " ",
             invert: bool = False) -> Path:
    """Write the dithered result as ASCII art.

    Each dither pixel becomes two characters wide so the aspect ratio stays
    roughly square in monospaced terminals.
    """
    size = tone.shape[0]
    quiet_char = light_char if not invert else dark_char
    quiet = quiet_char * 2 * (size + 2 * margin_dither)
    dark = dark_char * 2
    light = light_char * 2
    dark_map = tone <= 0.5
    lines = [quiet] * margin_dither
    for y in range(size):
        row = [quiet_char * 2 * margin_dither]
        for value in dark_map[y]:
            row.append(dark if value else light)
        row.append(quiet_char * 2 * margin_dither)
        lines.append("".join(row))
    lines.extend([quiet] * margin_dither)
    path = Path(path)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def save_png(tone: NDArray[np.bool_], rgb: NDArray[np.uint8] | None,
             path: str | Path, pixel_size: int, margin_px: int,
             invert: bool = False) -> Path:
    """Write the dithered result as an upscaled PNG (or JPEG by suffix)."""
    size = tone.shape[0]
    core_px = size * pixel_size
    canvas_size = core_px + 2 * margin_px
    background = 0 if invert else 255
    if rgb is not None:
        core = Image.fromarray(rgb)
    else:
        core = Image.fromarray((tone * 255).astype(np.uint8)).convert("RGB")
    core = core.resize((core_px, core_px), Image.NEAREST)
    canvas = Image.new("RGB", (canvas_size, canvas_size),
                       (background, background, background))
    canvas.paste(core, (margin_px, margin_px))
    path = Path(path)
    if path.suffix.lower() in {".jpg", ".jpeg"}:
        canvas.save(path, quality=100, subsampling=0)
    else:
        canvas.save(path)
    return path
