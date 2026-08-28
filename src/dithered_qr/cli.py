"""Command line interface and generation pipeline for dithered QR codes."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from .colorize import colorize, contrast_ratio
from .diffuse import diffuse_data_points, diffuse_free_points, fudge_data_points
from .imageio import adjust_tone, load_image
from .qr import make_qr_matrix, module_locked_mask, qr_light_tone, scaled_masks, MODES
from .render import save_png, save_svg, save_txt

DEFAULT_CONTENT = "https://projektemacher.org/"
MIN_CONTRAST = 3.0


def generate_dithered_qr(
    content: str = DEFAULT_CONTENT,
    image_path: str | Path | None = None,
    output: str | Path = "dithered_qr.png",
    ec: str = "M",
    version: int | None = None,
    mask: int | None = None,
    mode: str | None = None,
    scale: int = 5,
    pixel_size: int = 8,
    margin_modules: int = 4,
    invert: bool = False,
    gamma: float = 1.0,
    contrast: float = 1.0,
    brightness: float = 0.0,
    min_brightness: float = 0.0,
    max_brightness: float = 1.0,
    lock_finder: bool = True,
    lock_timing: bool = True,
    lock_alignment: bool = True,
    diffuse_data: bool = True,
    diffuse_free: bool = True,
    fudge: float = 0.0,
    keep_color: bool = False,
    color_strength: float = 0.85,
    max_dark_luma: float = 0.08,
    min_light_luma: float = 0.70,
    ascii_dark: str = "#",
    ascii_light: str = " ",
    mirror: bool = False,
) -> Path:
    """Generate a dithered QR code image and return the written path."""
    if scale < 2:
        raise ValueError("scale must be at least 2")
    if scale == 2 and image_path is not None:
        import warnings
        warnings.warn(
            "scale 2 dithering is fragile: each 2×2 module uses 2 diagonal "
            "data pixels (50% coverage) leaving little room for the image; "
            "scannability drops from ~60% to ~10% in real-world tests "
            "(use scale >=3, odd values recommended)",
            UserWarning,
            stacklevel=2,
        )
    ratio = contrast_ratio(max_dark_luma, min_light_luma)
    if keep_color and ratio < MIN_CONTRAST:
        raise ValueError(
            f"contrast ratio {ratio:.2f} between light and dark luma bounds "
            f"is too low to scan reliably (minimum {MIN_CONTRAST})"
        )

    modules = make_qr_matrix(content, ec=ec, version=version, mask=mask, mode=mode)
    lm = modules.shape[0]
    size = lm * scale

    locked = module_locked_mask(modules, lock_finder, lock_timing, lock_alignment)
    fixed, data = scaled_masks(locked, scale)
    target = qr_light_tone(modules, scale)

    tone = target.astype(float)
    rgb, gray = load_image(image_path, size)
    if gray is not None:
        gray = adjust_tone(gray, gamma, contrast, brightness,
                           min_brightness, max_brightness)
        if mirror:
            gray = gray[::-1, ::-1]
            if rgb is not None:
                rgb = rgb[::-1, ::-1]
        if fudge > 0:
            fudge_data_points(gray, target, data, fudge)
        if diffuse_data:
            diffuse_data_points(gray, target, data)
        if diffuse_free:
            diffuse_free_points(gray, ~fixed)
        tone = np.where(fixed, target, gray >= 0.5).astype(float)

    if invert:
        tone = 1.0 - tone

    margin_px = margin_modules * scale * pixel_size
    margin_dither = margin_modules * scale

    core_rgb = None
    if keep_color and rgb is not None:
        core_rgb = (colorize(rgb, tone.astype(bool), color_strength,
                             max_dark_luma, min_light_luma) * 255).astype(np.uint8)
        print(f"Colour contrast ratio: {ratio:.2f}:1 "
              f"(dark luma <= {max_dark_luma}, light luma >= {min_light_luma})")

    if mirror:
        tone = tone[::-1, ::-1]
        if core_rgb is not None:
            core_rgb = core_rgb[::-1, ::-1]

    tone = tone.astype(bool)
    output_path = Path(output)
    suffix = output_path.suffix.lower()
    if suffix == ".svg":
        written = save_svg(tone, core_rgb, output_path, pixel_size,
                           margin_dither, invert)
    elif suffix == ".txt":
        written = save_txt(tone, output_path, margin_dither,
                           ascii_dark, ascii_light, invert)
    elif suffix in {".png", ".jpg", ".jpeg"}:
        written = save_png(tone, core_rgb, output_path, pixel_size,
                           margin_px, invert)
    else:
        raise ValueError(f"unsupported output format '{suffix}' "
                         f"(use .png, .jpg, .svg or .txt)")
    _report(lm, ec, version, written, mode)
    return written


def _report(lm: int, ec: str, version: int | None, path: Path,
            mode: str | None = None) -> None:
    version_text = f"{version}" if version else str((lm - 17) // 4) + " (auto)"
    mode_text = f", mode {mode}" if mode else ""
    print(f"QR version {version_text}, {lm}x{lm} modules, EC level {ec}{mode_text}")
    print(f"Written: {path}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="dithered-qr",
        description="Generate QR codes with error-diffused images dithered "
                    "into them (Python port of andrewt.net/dithered-qr-codes).",
    )
    parser.add_argument("content", nargs="?", default=DEFAULT_CONTENT,
                        help="text or URL to encode (default: %(default)s)")
    parser.add_argument("-i", "--image", default=None,
                        help="source image for dithering; PNG/JPEG or SVG")
    parser.add_argument("-o", "--output", default="dithered_qr.png",
                        help="output file name; format is chosen by extension: "
                             ".png, .jpg, .svg or .txt (ASCII art) "
                             "(default: %(default)s)")
    parser.add_argument("--ec", choices=["L", "M", "Q", "H"], default="M",
                        help="QR error-correction level (default: %(default)s)")
    parser.add_argument("--version", type=int, default=None,
                        help="force QR version 1-40 (default: auto)")
    parser.add_argument("--mask", type=int, default=None,
                        help="force data mask pattern 0-7 (default: auto)")
    parser.add_argument("--mode", choices=["auto", "byte", "alphanumeric", "numeric"],
                        default="auto",
                        help="QR encoding mode (default: %(default)s; "
                             "'auto' picks the most efficient mode)")
    parser.add_argument("--scale", type=int, default=5,
                        help="pixels per QR module in the dithered image; odd "
                             "values recommended (default: %(default)s)")
    parser.add_argument("--pixel-size", type=int, default=8, dest="pixel_size",
                        help="final upscale factor per dither pixel (default: %(default)s)")
    parser.add_argument("--margin", type=int, default=4,
                        help="quiet-zone width in modules (default: %(default)s)")

    tone = parser.add_argument_group("image tone adjustments")
    tone.add_argument("--gamma", type=float, default=1.0,
                      help="gamma correction (default: %(default)s)")
    tone.add_argument("--contrast", type=float, default=1.0,
                      help="contrast multiplier (default: %(default)s)")
    tone.add_argument("--brightness", type=float, default=0.0,
                      help="brightness offset added after contrast (default: %(default)s)")
    tone.add_argument("--min-brightness", type=float, default=0.0, dest="min_brightness",
                      help="clamp lower bound (default: %(default)s)")
    tone.add_argument("--max-brightness", type=float, default=1.0, dest="max_brightness",
                      help="clamp upper bound (default: %(default)s)")

    locks = parser.add_argument_group("locked function patterns")
    locks.add_argument("--no-lock-finder", action="store_true",
                       help="allow dithering over finder patterns")
    locks.add_argument("--no-lock-timing", action="store_true",
                       help="allow dithering over timing lines")
    locks.add_argument("--no-lock-alignment", action="store_true",
                       help="allow dithering over alignment patterns")

    diffusion = parser.add_argument_group("diffusion steps")
    diffusion.add_argument("--no-diffuse-data", action="store_true",
                           help="skip diffusing errors from pinned data pixels")
    diffusion.add_argument("--no-diffuse-free", action="store_true",
                           help="skip Floyd-Steinberg pass on free pixels")
    diffusion.add_argument("--fudge", type=float, default=0.0,
                           help="fraction of data pixels flipped to the image "
                                "tone before diffusion, trading scannability "
                                "(default: %(default)s)")

    colour = parser.add_argument_group("colour options")
    colour.add_argument("--keep-color", action="store_true", dest="keep_color",
                        help="tint the result with the source colours while "
                             "clamping luminance so the code stays scannable")
    colour.add_argument("--color-strength", type=float, default=0.85,
                        dest="color_strength",
                        help="saturation of kept colour, 0-1 (default: %(default)s)")
    colour.add_argument("--max-dark-luma", type=float, default=0.08,
                        dest="max_dark_luma",
                        help="linear luminance ceiling for dark pixels (default: %(default)s)")
    colour.add_argument("--min-light-luma", type=float, default=0.70,
                        dest="min_light_luma",
                        help="linear luminance floor for light pixels (default: %(default)s)")

    parser.add_argument("--invert", action="store_true",
                        help="produce an inverted code (light on dark)")
    parser.add_argument("--mirror", action="store_true",
                        help="rotate the QR code 180° so the small finder "
                             "pattern appears at the top left; the source "
                             "image keeps its current orientation")

    ascii_group = parser.add_argument_group("ascii output (.txt)")
    ascii_group.add_argument("--ascii-dark", default="#", dest="ascii_dark",
                             help="character for dark pixels (default: %(default)s)")
    ascii_group.add_argument("--ascii-light", default=" ", dest="ascii_light",
                             help="character for light pixels (default: %(default)s)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        generate_dithered_qr(
            content=args.content,
            image_path=args.image,
            output=args.output,
            ec=args.ec,
            version=args.version,
            mask=args.mask,
            mode=args.mode if args.mode != "auto" else None,
            scale=args.scale,
            pixel_size=args.pixel_size,
            margin_modules=args.margin,
            invert=args.invert,
            gamma=args.gamma,
            contrast=args.contrast,
            brightness=args.brightness,
            min_brightness=args.min_brightness,
            max_brightness=args.max_brightness,
            lock_finder=not args.no_lock_finder,
            lock_timing=not args.no_lock_timing,
            lock_alignment=not args.no_lock_alignment,
            diffuse_data=not args.no_diffuse_data,
            diffuse_free=not args.no_diffuse_free,
            fudge=args.fudge,
            keep_color=args.keep_color,
            color_strength=args.color_strength,
            max_dark_luma=args.max_dark_luma,
            min_light_luma=args.min_light_luma,
            ascii_dark=args.ascii_dark,
            ascii_light=args.ascii_light,
            mirror=args.mirror,
        )
    except (ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
