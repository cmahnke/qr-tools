"""Dithered QR codes: QR codes with error-diffused images dithered into them.

Python port of https://www.andrewt.net/dithered-qr-codes with support for
SVG source images and scannability-safe colour preservation.
"""

from .cli import generate_dithered_qr, main

__all__ = ["generate_dithered_qr", "main"]
__version__ = "0.1.0"
