#!/usr/bin/env python3
"""Generate QR variants, apply smartphone-photo effects, scan with real-world detector."""

from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path

# Ensure we import from local src/ even if package is installed elsewhere
_src = str(Path(__file__).resolve().parent.parent / "src")
if _src not in sys.path:
    sys.path.insert(0, _src)

import numpy as np
from PIL import Image, ImageFilter, ImageOps

from dithered_qr.cli import generate_dithered_qr


def pil_to_float(img: Image.Image) -> np.ndarray:
    return np.asarray(img, dtype=np.float32) / 255.0


def float_to_pil(arr: np.ndarray) -> Image.Image:
    arr = np.clip(arr * 255, 0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB" if arr.ndim == 3 else "L")


def add_noise(img: np.ndarray, sigma: float = 0.05, rng: np.random.Generator | None = None) -> np.ndarray:
    rng = rng or np.random.default_rng()
    return np.clip(img + rng.normal(0, sigma, img.shape), 0, 1)


def add_gaussian_blur(img: Image.Image, radius: float = 1.0) -> Image.Image:
    return img.filter(ImageFilter.GaussianBlur(radius=radius))


def add_motion_blur(img: Image.Image, length: int = 7, angle: float = 0,
                    rng: np.random.Generator | None = None) -> Image.Image:
    rng = rng or np.random.default_rng()
    if angle == 0:
        angle = rng.uniform(0, 360)
    kernel = np.zeros((length, length), dtype=np.float32)
    cx, cy = length // 2, length // 2
    for i in range(length):
        x = int(cx + (i - cx) * np.cos(np.radians(angle)))
        y = int(cy + (i - cy) * np.sin(np.radians(angle)))
        if 0 <= x < length and 0 <= y < length:
            kernel[y, x] = 1.0
    kernel /= kernel.sum() or 1.0
    from scipy.ndimage import convolve
    arr = np.asarray(img, dtype=np.float32)
    for c in range(arr.shape[2]):
        arr[:, :, c] = convolve(arr[:, :, c], kernel, mode="reflect")
    return float_to_pil(arr)


def jpeg_cycle(img: Image.Image, quality: int = 60) -> Image.Image:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return Image.open(buf).convert(img.mode)


def adjust_lighting(img: np.ndarray, brightness: float = 1.0, contrast: float = 1.0,
                    rng: np.random.Generator | None = None) -> np.ndarray:
    rng = rng or np.random.default_rng()
    brightness *= rng.uniform(0.8, 1.2)
    contrast *= rng.uniform(0.85, 1.15)
    out = (img - 0.5) * contrast + 0.5
    return np.clip(out * brightness, 0, 1)


def add_vignette(img: np.ndarray, strength: float = 0.3,
                 rng: np.random.Generator | None = None) -> np.ndarray:
    rng = rng or np.random.default_rng()
    h, w = img.shape[:2]
    Y, X = np.ogrid[:h, :w]
    cx = w / 2 + rng.uniform(-w * 0.03, w * 0.03)
    cy = h / 2 + rng.uniform(-h * 0.03, h * 0.03)
    r = np.sqrt((X - cx) ** 2 + (Y - cy) ** 2)
    max_r = np.sqrt(cx ** 2 + cy ** 2)
    v = 1.0 - strength * (r / max_r) ** 2
    if img.ndim == 3:
        v = v[:, :, np.newaxis]
    return np.clip(img * np.clip(v, 0, 1), 0, 1)


def add_perspective(img: Image.Image, strength: float = 0.04,
                    rng: np.random.Generator | None = None) -> Image.Image:
    rng = rng or np.random.default_rng()
    w, h = img.size
    off = lambda: rng.uniform(-strength * w, strength * w)
    coeffs = [off(), off(), w + off(), off(), w + off(), h + off(), off(), h + off()]
    return img.transform((w, h), Image.PERSPECTIVE, coeffs, Image.BICUBIC)


def rotate_img(img: Image.Image, angle: float = 0, rng: np.random.Generator | None = None) -> Image.Image:
    rng = rng or np.random.default_rng()
    if angle == 0:
        angle = rng.uniform(-15, 15)
    return img.rotate(angle, resample=Image.BICUBIC, expand=False, fillcolor=(128, 128, 128))


def downscale(img: Image.Image, factor: float = 0.5, rng: np.random.Generator | None = None) -> Image.Image:
    """Downscale then upscale back (simulates distance)."""
    rng = rng or np.random.default_rng()
    if factor == 0:
        factor = rng.uniform(0.2, 0.5)
    w, h = img.size
    small = img.resize((max(1, int(w * factor)), max(1, int(h * factor))), Image.BILINEAR)
    return small.resize((w, h), Image.BILINEAR)


def color_shift(img: np.ndarray, strength: float = 0.1,
                rng: np.random.Generator | None = None) -> np.ndarray:
    rng = rng or np.random.default_rng()
    shift = rng.uniform(-strength, strength, size=(1, 1, 3))
    return np.clip(img + shift, 0, 1)


def add_glare(img: np.ndarray, rng: np.random.Generator | None = None) -> np.ndarray:
    rng = rng or np.random.default_rng()
    h, w = img.shape[:2]
    Y, X = np.ogrid[:h, :w]
    cx = rng.uniform(0, w)
    cy = rng.uniform(0, h)
    r = np.sqrt((X - cx) ** 2 + (Y - cy) ** 2)
    radius = rng.uniform(w * 0.1, w * 0.4)
    glare = np.exp(-(r ** 2) / (2 * radius ** 2))
    glare *= rng.uniform(0.15, 0.4)
    if img.ndim == 3:
        glare = glare[:, :, np.newaxis]
    return np.clip(img + glare, 0, 1)


# ── Named scenarios: each applies a different realistic degradation ──

def scenario_clean(img: Image.Image, rng: np.random.Generator) -> Image.Image:
    """Mild noise + slight blur — easy conditions."""
    arr = pil_to_float(img)
    arr = add_noise(arr, sigma=rng.uniform(0.01, 0.03), rng=rng)
    if rng.random() < 0.3:
        arr = add_noise(arr, sigma=rng.uniform(0.02, 0.04), rng=rng)  # extra pass
    result = float_to_pil(arr)
    if rng.random() < 0.3:
        result = add_gaussian_blur(result, radius=rng.uniform(0.3, 0.7))
    return result


def scenario_handshake(img: Image.Image, rng: np.random.Generator) -> Image.Image:
    """Motion blur from unsteady hand."""
    arr = pil_to_float(img)
    arr = add_noise(arr, sigma=rng.uniform(0.02, 0.05), rng=rng)
    result = float_to_pil(arr)
    result = add_motion_blur(result, length=rng.integers(5, 12), rng=rng)
    result = jpeg_cycle(result, quality=int(rng.integers(60, 85)))
    return result


def scenario_distance(img: Image.Image, rng: np.random.Generator) -> Image.Image:
    """Shot from far away — QR is small in frame."""
    result = downscale(img, factor=rng.uniform(0.2, 0.4), rng=rng)
    arr = pil_to_float(result)
    arr = add_noise(arr, sigma=rng.uniform(0.03, 0.07), rng=rng)
    result = float_to_pil(arr)
    result = jpeg_cycle(result, quality=int(rng.integers(50, 75)))
    return result


def scenario_angled(img: Image.Image, rng: np.random.Generator) -> Image.Image:
    """Strong perspective distortion (phone held at angle)."""
    result = add_perspective(img, strength=rng.uniform(0.06, 0.12), rng=rng)
    arr = pil_to_float(result)
    arr = add_noise(arr, sigma=rng.uniform(0.02, 0.05), rng=rng)
    result = float_to_pil(arr)
    result = jpeg_cycle(result, quality=int(rng.integers(55, 80)))
    return result


def scenario_lowlight(img: Image.Image, rng: np.random.Generator) -> Image.Image:
    """Dark environment — high noise, low contrast."""
    result = add_gaussian_blur(img, radius=rng.uniform(0.5, 1.2))
    arr = pil_to_float(result)
    arr = add_noise(arr, sigma=rng.uniform(0.06, 0.12), rng=rng)
    arr = adjust_lighting(arr, brightness=rng.uniform(0.4, 0.7),
                          contrast=rng.uniform(0.7, 0.9), rng=rng)
    result = float_to_pil(arr)
    result = jpeg_cycle(result, quality=int(rng.integers(40, 65)))
    return result


def scenario_overexposed(img: Image.Image, rng: np.random.Generator) -> Image.Image:
    """Bright sunlight — washed out highlights."""
    arr = pil_to_float(img)
    arr = adjust_lighting(arr, brightness=rng.uniform(1.3, 1.6),
                          contrast=rng.uniform(0.7, 0.9), rng=rng)
    arr = add_noise(arr, sigma=rng.uniform(0.01, 0.03), rng=rng)
    result = float_to_pil(arr)
    result = add_glare(pil_to_float(result), rng=rng)
    result = float_to_pil(np.asarray(result, dtype=np.float32))
    return result


def scenario_heavy_jpeg(img: Image.Image, rng: np.random.Generator) -> Image.Image:
    """Shared via messaging app — heavy JPEG compression."""
    result = img.copy()
    for _ in range(rng.integers(2, 4)):
        result = jpeg_cycle(result, quality=int(rng.integers(15, 40)))
    arr = pil_to_float(result)
    arr = add_noise(arr, sigma=rng.uniform(0.02, 0.04), rng=rng)
    return float_to_pil(arr)


def scenario_printed_photo(img: Image.Image, rng: np.random.Generator) -> Image.Image:
    """Printed and re-photographed — blur + noise + lighting + rotation."""
    result = img.filter(ImageFilter.SMOOTH_MORE)
    arr = pil_to_float(result)
    arr = add_noise(arr, sigma=rng.uniform(0.04, 0.08), rng=rng)
    arr = color_shift(arr, strength=rng.uniform(0.05, 0.12), rng=rng)
    result = float_to_pil(arr)
    result = rotate_img(result, rng=rng)
    result = add_gaussian_blur(result, radius=rng.uniform(0.5, 1.0))
    result = add_perspective(result, strength=rng.uniform(0.02, 0.06), rng=rng)
    arr = pil_to_float(result)
    arr = add_vignette(arr, strength=rng.uniform(0.2, 0.4), rng=rng)
    result = float_to_pil(arr)
    result = jpeg_cycle(result, quality=int(rng.integers(50, 75)))
    return result


def scenario_screen_photo(img: Image.Image, rng: np.random.Generator) -> Image.Image:
    """Photo of a screen — moire-like artifacts via down/up + blur + glow."""
    factor = rng.uniform(0.4, 0.7)
    w, h = img.size
    small = img.resize((max(1, int(w * factor)), max(1, int(h * factor))), Image.NEAREST)
    result = small.resize((w, h), Image.NEAREST)
    result = add_gaussian_blur(result, radius=rng.uniform(0.8, 1.5))
    arr = pil_to_float(result)
    arr = add_noise(arr, sigma=rng.uniform(0.03, 0.06), rng=rng)
    arr = add_glare(arr, rng=rng)
    arr = adjust_lighting(arr, brightness=rng.uniform(0.9, 1.1), rng=rng)
    result = float_to_pil(arr)
    result = jpeg_cycle(result, quality=int(rng.integers(45, 70)))
    return result


def scenario_extreme(img: Image.Image, rng: np.random.Generator) -> Image.Image:
    """All effects stacked — worst case."""
    result = add_perspective(img, strength=rng.uniform(0.04, 0.08), rng=rng)
    result = rotate_img(result, rng=rng)
    result = add_gaussian_blur(result, radius=rng.uniform(0.5, 1.5))
    arr = pil_to_float(result)
    arr = add_noise(arr, sigma=rng.uniform(0.05, 0.10), rng=rng)
    arr = color_shift(arr, strength=rng.uniform(0.08, 0.15), rng=rng)
    arr = adjust_lighting(arr, brightness=rng.uniform(0.6, 1.3),
                          contrast=rng.uniform(0.8, 1.2), rng=rng)
    arr = add_vignette(arr, strength=rng.uniform(0.2, 0.4), rng=rng)
    arr = add_glare(arr, rng=rng)
    result = float_to_pil(arr)
    for _ in range(rng.integers(2, 4)):
        result = jpeg_cycle(result, quality=int(rng.integers(20, 50)))
    return result


SCENARIOS = {
    "clean": scenario_clean,
    "handshake": scenario_handshake,
    "distance": scenario_distance,
    "angled": scenario_angled,
    "lowlight": scenario_lowlight,
    "overexposed": scenario_overexposed,
    "heavy_jpeg": scenario_heavy_jpeg,
    "printed_photo": scenario_printed_photo,
    "screen_photo": scenario_screen_photo,
    "extreme": scenario_extreme,
}

VARIANTS: list[dict] = [
    # Plain QR codes (no image)
    {"name": "url_auto", "content": "https://github.com/cmahnke/qr-tools", "ec": "M"},
    {"name": "url_high_ec", "content": "https://github.com/cmahnke/qr-tools", "ec": "H"},
    {"name": "url_low_ec", "content": "https://github.com/cmahnke/qr-tools", "ec": "L"},
    {"name": "url_byte", "content": "https://github.com/cmahnke/qr-tools", "ec": "M", "mode": "byte"},
    {"name": "url_high_scale", "content": "https://github.com/cmahnke/qr-tools", "ec": "M", "scale": 10},
    {"name": "url_scale_2", "content": "https://github.com/cmahnke/qr-tools", "ec": "M", "scale": 2},
    {"name": "url_scale_3", "content": "https://github.com/cmahnke/qr-tools", "ec": "M", "scale": 3},
    {"name": "url_scale_4", "content": "https://github.com/cmahnke/qr-tools", "ec": "M", "scale": 4},
    {"name": "url_scale_5", "content": "https://github.com/cmahnke/qr-tools", "ec": "M", "scale": 5},
    {"name": "alnum_auto", "content": "HELLO WORLD 123", "ec": "M"},
    {"name": "alnum_alnum", "content": "HELLO WORLD 123", "ec": "M", "mode": "alphanumeric"},
    {"name": "num_auto", "content": "1234567890", "ec": "M"},
    {"name": "num_num", "content": "1234567890", "ec": "M", "mode": "numeric"},

    # Dithered without color (grayscale image)
    {"name": "url_dithered", "content": "https://github.com/cmahnke/qr-tools", "ec": "M",
     "image_path": "cm-solid.svg"},
    {"name": "url_dithered_scale_2", "content": "https://github.com/cmahnke/qr-tools", "ec": "M",
     "image_path": "cm-solid.svg", "scale": 2},
    {"name": "url_dithered_scale_3", "content": "https://github.com/cmahnke/qr-tools", "ec": "M",
     "image_path": "cm-solid.svg", "scale": 3},
    {"name": "url_dithered_scale_4", "content": "https://github.com/cmahnke/qr-tools", "ec": "M",
     "image_path": "cm-solid.svg", "scale": 4},
    {"name": "url_dithered_scale_5", "content": "https://github.com/cmahnke/qr-tools", "ec": "M",
     "image_path": "cm-solid.svg", "scale": 5},
    {"name": "alnum_dithered", "content": "HELLO WORLD 123", "ec": "M",
     "image_path": "cm-solid.svg"},
    {"name": "num_dithered", "content": "1234567890", "ec": "M",
     "image_path": "cm-solid.svg"},
    {"name": "url_mirror_dithered", "content": "https://github.com/cmahnke/qr-tools", "ec": "M",
     "image_path": "cm-solid.svg", "mirror": True},

    # Dithered with color
    {"name": "url_keepcolor", "content": "https://github.com/cmahnke/qr-tools", "ec": "M",
     "image_path": "cm-solid.svg", "keep_color": True},
    {"name": "alnum_keepcolor", "content": "HELLO WORLD 123", "ec": "M",
     "image_path": "cm-solid.svg", "keep_color": True},
    {"name": "url_mirror_keepcolor", "content": "https://github.com/cmahnke/qr-tools", "ec": "M",
     "image_path": "cm-solid.svg", "keep_color": True, "mirror": True},

    # Mirror without image
    {"name": "url_mirror", "content": "https://github.com/cmahnke/qr-tools", "ec": "M", "mirror": True},
    {"name": "alnum_mirror", "content": "HELLO WORLD 123", "ec": "M", "mirror": True},
]

OPTION_KEYS = ["ec", "mode", "scale", "keep_color", "mirror", "image_path"]


def variant_options(v: dict) -> dict:
    return {k: v[k] for k in OPTION_KEYS if k in v}


def format_options(opts: dict) -> str:
    parts = []
    if "ec" in opts:
        parts.append(f"EC={opts['ec']}")
    if "mode" in opts:
        parts.append(f"mode={opts['mode']}")
    if "scale" in opts:
        parts.append(f"scale={opts['scale']}")
    if "keep_color" in opts:
        parts.append("keep_color")
    if "mirror" in opts:
        parts.append("mirror")
    if "image_path" in opts:
        parts.append(f"img={opts['image_path']}")
    return " ".join(parts) if parts else "defaults"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="test_realworld_output",
                        help="base output directory (default: %(default)s)")
    parser.add_argument("--scenarios", nargs="+", default=None,
                        choices=list(SCENARIOS) + ["all"],
                        help="scenarios to test (default: all)")
    parser.add_argument("--skip-variants", action="store_true",
                        help="skip QR generation, only re-apply effects and scan")
    parser.add_argument("--json", dest="json_out", default=None,
                        help="write JSON report to this path")
    args = parser.parse_args()

    base = Path(args.output_dir)
    raw_dir = base / "raw"
    photo_dir = base / "photos"

    if not args.skip_variants:
        raw_dir.mkdir(parents=True, exist_ok=True)
        print(f"Generating {len(VARIANTS)} QR variants -> {raw_dir}")
        for v in VARIANTS:
            name = v["name"]
            out = raw_dir / f"{name}.png"
            generate_dithered_qr(output=out, **{k: v[k] for k in v if k != "name"})

    scenario_names = list(SCENARIOS) if (not args.scenarios or "all" in args.scenarios) else args.scenarios
    photo_dir.mkdir(parents=True, exist_ok=True)
    total_tests = len(VARIANTS) * len(scenario_names)
    print(f"Testing {len(scenario_names)} scenarios x {len(VARIANTS)} variants = {total_tests} tests -> {photo_dir}")

    try:
        import zxingcpp
    except ImportError:
        import subprocess
        print("zxing-cpp not found, installing...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "zxing-cpp"])

        # Force Python to update its file system cache
        importlib.invalidate_caches()
        import zxingcpp

    variant_map = {v["name"]: v for v in VARIANTS}

    results: list[dict] = []
    for raw in sorted(raw_dir.glob("*.png")):
        stem = raw.stem
        vinfo = variant_map.get(stem, {})
        opts = variant_options(vinfo)
        img = Image.open(raw).convert("RGB")

        for sc_idx, sc_name in enumerate(scenario_names):
            rng = np.random.default_rng(seed=(abs(hash(stem)) + sc_idx * 1000) % (2**31))
            scenario_fn = SCENARIOS[sc_name]
            photo = scenario_fn(img, rng=rng)
            photo_path = photo_dir / f"{stem}_{sc_name}.png"
            photo.save(str(photo_path))

            result = zxingcpp.read_barcode(photo)
            ok = result is not None
            decoded = result.text if result else ""
            results.append({
                "variant": stem,
                "scenario": sc_name,
                "options": opts,
                "raw": f"raw/{stem}.png",
                "file": f"photos/{photo_path.name}",
                "scans": ok,
                "content": decoded,
            })

    # ── Detailed results ──
    total = len(results)
    scanned = sum(1 for r in results if r["scans"])
    print(f"\n{'='*95}")
    print(f"  SCAN RESULTS  ({scanned}/{total} = {100*scanned/total:.0f}%)")
    print(f"{'='*95}")
    print(f"  {'Variant':<26} {'Options':<32} {'Scenario':<16} Result")
    print(f"  {'-'*26} {'-'*32} {'-'*16} {'-'*6}")
    for r in results:
        status = "OK" if r["scans"] else "FAIL"
        opts_str = format_options(r["options"])
        print(f"  {r['variant']:<26} {opts_str:<32} {r['scenario']:<16} {status}")

    # ── Per-variant x scenario matrix ──
    print(f"\n{'='*95}")
    print(f"  VARIANT x SCENARIO MATRIX")
    print(f"{'='*95}")
    header = f"  {'Variant':<26}"
    for sc in scenario_names:
        header += f" {sc[:10]:>10}"
    header += f" {'TOTAL':>8}"
    print(header)
    print(f"  {'-'*26}" + f" {'-'*10}" * len(scenario_names) + f" {'-'*8}")

    for v in VARIANTS:
        name = v["name"]
        row = f"  {name:<26}"
        vr = [r for r in results if r["variant"] == name]
        v_pass = sum(1 for r in vr if r["scans"])
        for sc in scenario_names:
            match = [r for r in vr if r["scenario"] == sc]
            sc_pass = sum(1 for r in match if r["scans"])
            sc_total = len(match)
            cell = f"{sc_pass}/{sc_total}" if sc_total else "  -"
            row += f" {cell:>10}"
        row += f" {v_pass}/{len(vr):>6}"
        print(row)

    # ── Per-scenario summary ──
    print(f"\n{'='*95}")
    print(f"  PER-SCENARIO SUMMARY")
    print(f"{'='*95}")
    print(f"  {'Scenario':<18} {'Rate':>6}  Bar")
    print(f"  {'-'*18} {'-'*6}  {'-'*40}")
    for sc in scenario_names:
        sc_results = [r for r in results if r["scenario"] == sc]
        sc_pass = sum(1 for r in sc_results if r["scans"])
        sc_total = len(sc_results)
        pct = 100 * sc_pass / sc_total if sc_total else 0
        bar = "#" * sc_pass + "." * (sc_total - sc_pass)
        print(f"  {sc:<18} {pct:5.0f}%  {bar}  {sc_pass}/{sc_total}")

    # ── Option impact analysis ──
    print(f"\n{'='*95}")
    print(f"  OPTION IMPACT ANALYSIS")
    print(f"{'='*95}")

    for key in ["ec", "mode", "scale", "keep_color", "mirror"]:
        values: dict[str, list[bool]] = {}
        for r in results:
            val = r["options"].get(key)
            if val is None:
                label = "(default)"
            elif isinstance(val, bool):
                label = "yes" if val else "no"
            else:
                label = str(val)
            values.setdefault(label, []).append(r["scans"])

        if len(values) <= 1:
            continue
        print(f"\n  {key}:")
        for val_label, scans in sorted(values.items()):
            rate = 100 * sum(scans) / len(scans)
            bar_len = 30
            filled = int(rate / 100 * bar_len)
            bar = "#" * filled + "." * (bar_len - filled)
            print(f"    {val_label:<12} {bar} {sum(scans)}/{len(scans)} ({rate:.0f}%)")

    # ── JSON output ──
    if args.json_out:
        report = {
            "total": total,
            "scanned": scanned,
            "rate": scanned / total if total else 0,
            "scenarios": scenario_names,
            "variants": [],
            "scenario_totals": {},
            "results": results,
        }
        for v in VARIANTS:
            name = v["name"]
            vr = [r for r in results if r["variant"] == name]
            vs = sum(1 for r in vr if r["scans"])
            report["variants"].append({
                "name": name,
                "options": variant_options(v),
                "scanned": vs,
                "total": len(vr),
                "rate": vs / len(vr) if vr else 0,
            })
        for sc in scenario_names:
            sc_results = [r for r in results if r["scenario"] == sc]
            sc_pass = sum(1 for r in sc_results if r["scans"])
            report["scenario_totals"][sc] = {
                "scanned": sc_pass,
                "total": len(sc_results),
                "rate": sc_pass / len(sc_results) if sc_results else 0,
            }
        Path(args.json_out).write_text(json.dumps(report, indent=2))
        print(f"\nJSON report written to {args.json_out}")

    return 0 if scanned == total else 1


if __name__ == "__main__":
    sys.exit(main())
