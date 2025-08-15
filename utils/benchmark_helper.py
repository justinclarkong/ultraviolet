from pathlib import Path
from typing import Iterable
import re

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp")
DISTORTION_TYPES = ("cropped", "blurred", "compressed", "scaled")
DISTORTION_RX = re.compile(r"(cropped|blurred|compressed|scaled)", re.IGNORECASE)

def infer_distortion_type(filename: str) -> str:
    """
    Infer the distortion type from the filename.
    If no distortion type is found, return 'unknown'.
    """
    match = DISTORTION_RX.search(filename)
    if not match:
        return None
    return match.group(1).lower()

def iter_images(dir_path: Path) -> Iterable[Path]:
    """
    Iterate over all image files in the given directory.
    This will yield paths to images with specified extensions.
    """
    for p in dir_path.iterdir():
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            yield p