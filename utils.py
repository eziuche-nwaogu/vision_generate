"""
utils.py
--------
Discovery Phase — Backend Setup

Helper for converting a PIL Image into a PNG byte stream entirely in memory,
using io.BytesIO as a virtual file. This is the piece that lets the FastAPI
endpoint stream image bytes straight back to the client WITHOUT ever writing
a .png file to disk — important both for performance (no disk I/O) and for
statelessness (no leftover files to clean up / no risk of one request's
image leaking into another's response under concurrent load).
"""

import io

from PIL import Image


def image_to_bytes(image: Image.Image, image_format: str = "PNG") -> bytes:
    """
    Convert a PIL Image into raw bytes in the given format, using an
    in-memory buffer (io.BytesIO) instead of a temporary file.

    Parameters
    ----------
    image : PIL.Image.Image
        The image to serialize.
    image_format : str
        The image format to encode to. Defaults to "PNG" (lossless, and
        pairs with media_type="image/png" in the FastAPI response).

    Returns
    -------
    bytes
        The encoded image bytes, ready to be sent in an HTTP response body.
    """
    buffer = io.BytesIO()
    # Pillow's Image.save can write to any file-like object, not just a
    # path on disk -- that's what makes the "no temp files" requirement
    # possible.
    image.save(buffer, format=image_format)
    buffer.seek(0)
    return buffer.getvalue()


def bytes_to_image(data: bytes) -> Image.Image:
    """
    Inverse of image_to_bytes: reconstruct a PIL Image from raw bytes.
    Useful for testing round-trips, and for any future endpoint that might
    need to re-open a generated image server-side.
    """
    buffer = io.BytesIO(data)
    return Image.open(buffer)
