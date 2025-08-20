import os 
import cv2
import numpy as np
from typing import Set

IMAGE_EXTENSIONS: Set[str] = {
    '.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif', 
    '.webp', '.gif', '.ppm', '.pgm', '.pbm'
}

VIDEO_EXTENSIONS: Set[str] = {
    '.mp4', '.avi', '.mov', '.mkv', '.flv', '.wmv', 
    '.webm', '.m4v', '.3gp', '.ogv', '.ts'
}

def load_image(input_path: str) -> np.ndarray:
    """
    Load an image from the specified path.
    """
    img = cv2.imread(input_path)
    if img is None:
        raise FileNotFoundError(f"Image file {input_path} not found.")
    return img

def load_video(input_path: str) -> np.ndarray:
    """
    Load a video from the specified path.
    """
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Video file {input_path} not found.")
    
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
    
    cap.release()

    if not frames:
        raise ValueError("No frames found in the video.")
    
    return np.array(frames)

def detect_media_type(input_path: str) -> bool:
    """
    Detect if the input path is for a video or an image based on the file extension.
    """
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"File {input_path} does not exist.")
    _, ext = os.path.splitext(input_path.lower())
    if ext in IMAGE_EXTENSIONS:
        return False
    elif ext in VIDEO_EXTENSIONS:
        return True
    else:
        raise ValueError(f"Unsupported file type: {ext}. Supported types are: {IMAGE_EXTENSIONS.union(self.VIDEO_EXTENSIONS)}")
