from typing import Set
from .watermark_abc import WatermarkDecoderBase, MediaType
import cv2
import numpy as np
import os

class WatermarkProcessor:
    """
        Generic class for processing images with watermarks.
    """

    IMAGE_EXTENSIONS: Set[str] = {
        '.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif', 
        '.webp', '.gif', '.ppm', '.pgm', '.pbm'
    }
    
    VIDEO_EXTENSIONS: Set[str] = {
        '.mp4', '.avi', '.mov', '.mkv', '.flv', '.wmv', 
        '.webm', '.m4v', '.3gp', '.ogv', '.ts'
    }

    def __init__(self, decoder: WatermarkDecoderBase):
        if not isinstance(decoder, WatermarkDecoderBase):
            raise TypeError("Decoder must be an instance of WatermarkDecoderBase")
        self.decoder = decoder

    def _detect_media_type(self, input_path: str) -> bool:
        """
        Detect if the input path is for a video or an image based on the file extension.
        """
        if not os.path.exists(input_path):
            raise FileNotFoundError(f"File {input_path} does not exist.")
        _, ext = os.path.splitext(input_path.lower())
        if ext in self.IMAGE_EXTENSIONS:
            return False
        elif ext in self.VIDEO_EXTENSIONS:
            return True
        else:
            raise ValueError(f"Unsupported file type: {ext}. Supported types are: {self.IMAGE_EXTENSIONS.union(self.VIDEO_EXTENSIONS)}")

    def _check_decoder_compatibility(self, is_video: bool) -> None:
        """
        Check if the decoder is compatible with the media type.
        """
        media_type = self.decoder.supported_media_type
        if media_type == MediaType.BOTH:
            return 
        
        if is_video and media_type != MediaType.VIDEO:
            raise ValueError(f"Decoder {self.decoder.__class__.__name__} is not compatible with video media.")
        
        if not is_video and media_type != MediaType.IMAGE:
            raise ValueError(f"Decoder {self.decoder.__class__.__name__} is not compatible with image media.")

    def _load_image(self, input_path: str) -> np.ndarray:
        """
        Load an image from the specified path.
        """
        img = cv2.imread(input_path)
        if img is None:
            raise FileNotFoundError(f"Image file {input_path} not found.")
        return img
    
    def _load_video(self, input_path: str) -> np.ndarray:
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
    
    def _load_media(self, input_path: str) -> tuple[np.ndarray, bool]:
        """
        Load media (image or video) from the specified path.
        """
        is_video = self._detect_media_type(input_path)
        if is_video:
            media = self._load_video(input_path)
        else:
            media = self._load_image(input_path)
        
        return media, is_video

    def decode_from_file(self, input_path: str) -> np.ndarray:
        """
        Decode the watermark from the image/video file.
        """
        media, is_video = self._load_media(input_path)
        self._check_decoder_compatibility(is_video)
        return self.decoder.decode(media)

    def detect_from_file(self, input_path: str) -> bool:
        """
        Detect if the watermark is present in the image/video file.
        """
        from ..synthid_watermark import SynthIDWatermark
        if type(self.decoder).__name__ == "SynthIDWatermark":
            return self.decoder.detect(input_path)

        media, is_video = self._load_media(input_path)
        self._check_decoder_compatibility(is_video)
        return self.decoder.detect(media)
    
    def verify_from_file(self, input_path: str) -> dict:
        """
        Verify if the watermark bits match the original bits in the image/video file.
        """
        media, is_video = self._load_media(input_path)
        self._check_decoder_compatibility(is_video)
        return self.decoder.verify(media)