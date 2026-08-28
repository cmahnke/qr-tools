"""QR code generation and structural masks for dithered QR codes."""

from __future__ import annotations

import qrcode
import qrcode.util as qu
import numpy as np
from numpy.typing import NDArray

EC_LEVELS = {
    "L": qrcode.constants.ERROR_CORRECT_L,
    "M": qrcode.constants.ERROR_CORRECT_M,
    "Q": qrcode.constants.ERROR_CORRECT_Q,
    "H": qrcode.constants.ERROR_CORRECT_H,
}

MODES = {
    "auto": None,
    "byte": qu.MODE_8BIT_BYTE,
    "alphanumeric": qu.MODE_ALPHA_NUM,
    "numeric": qu.MODE_NUMBER,
}

ALIGNMENT_CENTERS: dict[int, list[int]] = {
    1: [],
    2: [6, 18],
    3: [6, 22],
    4: [6, 26],
    5: [6, 30],
    6: [6, 34],
    7: [6, 22, 38],
    8: [6, 24, 42],
    9: [6, 26, 46],
    10: [6, 28, 50],
    11: [6, 30, 54],
    12: [6, 32, 58],
    13: [6, 34, 62],
    14: [6, 26, 46, 66],
    15: [6, 26, 48, 70],
    16: [6, 26, 50, 74],
    17: [6, 30, 54, 78],
    18: [6, 30, 56, 82],
    19: [6, 30, 58, 86],
    20: [6, 34, 62, 90],
    21: [6, 28, 50, 72, 94],
    22: [6, 26, 50, 74, 98],
    23: [6, 30, 54, 78, 102],
    24: [6, 28, 54, 80, 106],
    25: [6, 32, 58, 84, 110],
    26: [6, 30, 58, 86, 114],
    27: [6, 34, 62, 90, 118],
    28: [6, 26, 50, 74, 98, 122],
    29: [6, 30, 54, 78, 102, 126],
    30: [6, 26, 52, 78, 104, 130],
    31: [6, 30, 56, 82, 108, 134],
    32: [6, 34, 60, 86, 112, 138],
    33: [6, 30, 58, 86, 114, 142],
    34: [6, 34, 62, 90, 118, 146],
    35: [6, 30, 54, 78, 102, 126, 150],
    36: [6, 24, 50, 76, 102, 128, 154],
    37: [6, 28, 54, 80, 106, 132, 158],
    38: [6, 32, 58, 84, 110, 136, 162],
    39: [6, 26, 54, 82, 110, 138, 166],
    40: [6, 30, 58, 86, 114, 142, 170],
}


def make_qr_matrix(content: str, ec: str = "M", version: int | None = None,
                   mask: int | None = None,
                   mode: str | None = None) -> NDArray[np.bool_]:
    """Encode content into a boolean module matrix (True = dark), no border.

    Parameters
    ----------
    mode:
        ``"auto"`` (default) lets the library pick the most efficient
        encoding (numeric → alphanumeric → byte).  ``"byte"``,
        ``"alphanumeric"`` or ``"numeric"`` force that specific mode
        and raise ``ValueError`` if the data cannot be represented.
    """
    qr = qrcode.QRCode(
        version=version,
        error_correction=EC_LEVELS[ec],
        mask_pattern=mask,
        border=0,
    )
    if mode is not None:
        qr.add_data(qu.QRData(content.encode(), mode=MODES[mode], check_data=True))
    else:
        qr.add_data(content)
    qr.make(fit=True)
    return np.array(qr.get_matrix(), dtype=bool)


def module_locked_mask(modules: NDArray[np.bool_], lock_finder: bool = True,
                       lock_timing: bool = True,
                       lock_alignment: bool = True) -> NDArray[np.bool_]:
    """Boolean mask (module resolution) of function-pattern modules."""
    lm = modules.shape[0]
    mask = np.zeros((lm, lm), dtype=bool)
    if lock_finder:
        mask[:7, :7] = True
        mask[:7, -7:] = True
        mask[-7:, :7] = True
    if lock_timing:
        mask[6, :] = True
        mask[:, 6] = True
    if lock_alignment:
        version = (lm - 17) // 4
        for cy in ALIGNMENT_CENTERS[version]:
            for cx in ALIGNMENT_CENTERS[version]:
                if cx <= 8 and cy <= 8:
                    continue
                if cx <= 8 and cy >= lm - 9:
                    continue
                if cx >= lm - 9 and cy <= 8:
                    continue
                mask[max(0, cy - 2):cy + 3, max(0, cx - 2):cx + 3] = True
    return mask


def scaled_masks(locked: NDArray[np.bool_], scale: int) -> tuple[NDArray[np.bool_], NDArray[np.bool_]]:
    """Upscale the lock mask to pixel resolution and build the data-pixel mask.

    Returns (fixed, data) where `data` marks each data-module centre pixel and
    `fixed` marks every pixel that must show the QR tone (function patterns
    plus data centres). All other pixels stay free for the image.
    """
    lm = locked.shape[0]
    size = lm * scale
    m = scale // 2
    idx = np.arange(0, size, scale)
    if scale == 2:
        # Use two diagonal pixels to leave 50% free per module while
        # staying scannable: single pixel (25% data) is too fragile
        # (fails for EC=M on cm-solid.svg), 4 pixels would fill the
        # whole 2×2 module (no room for dithering). Diagonal (0,0)+(1,1)
        # scans reliably across EC levels (L/M/Q/H).
        offsets = [(0, 0), (1, 1)]
    elif scale % 2:
        offsets = [(m, m)]
    else:
        offsets = [(m - 1, m - 1), (m - 1, m), (m, m - 1), (m, m)]
    data = np.zeros((size, size), dtype=bool)
    for oy, ox in offsets:
        data[np.ix_(idx + oy, idx + ox)] = True
    fixed = np.kron(locked, np.ones((scale, scale), dtype=bool)) | data
    return fixed, data


def qr_light_tone(modules: NDArray[np.bool_], scale: int) -> NDArray[np.bool_]:
    """Pixel-resolution QR tone (True = light); meaningful on fixed pixels."""
    return ~np.kron(modules, np.ones((scale, scale), dtype=bool))
