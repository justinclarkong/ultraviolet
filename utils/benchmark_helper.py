from pathlib import Path
from typing import Iterable
import re

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp")
DISTORTION_TYPES = ("cropped", "blurred", "compressed", "scaled")
DISTORTION_TYPES_VID = ("cropped", "blurred", "compressed", "scaled", "filtered")
DISTORTION_RX = re.compile(r"(cropped|blurred|compressed|scaled)", re.IGNORECASE)
VIDEO_EXTS = (".mp4",)

def infer_distortion_type(filename: str) -> str:
    """
    Infer the distortion type from the filename.
    If no distortion type is found, return 'unknown'.
    """
    match = DISTORTION_RX.search(filename)
    if not match:
        # fallback: check all known distortion types (including video-only ones)
        name_lower = filename.lower()
        for d in DISTORTION_TYPES_VID:
            if d in name_lower:
                return d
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

def iter_videos(dir_path: Path) -> Iterable[Path]:
    """
    Iterate over all video files in the given directory.
    """
    for p in dir_path.iterdir():
        if p.is_file() and p.suffix.lower() in VIDEO_EXTS:
            yield p

def iter_media(dir_path: Path, include_videos: bool = True) -> Iterable[Path]:
    """
    Iterate over image files and, optionally, video files in the given directory.
    """
    for p in dir_path.iterdir():
        if not p.is_file():
            continue
        suf = p.suffix.lower()
        if suf in IMAGE_EXTS or (include_videos and suf in VIDEO_EXTS):
            yield p