from abc import ABC, abstractmethod
from enum import Enum
from typing import Union
from utils.wm_helper import load_image, load_video, detect_media_type
import numpy as np
import numpy as np

class MediaType(Enum):
    IMAGE = "image"
    VIDEO = "video"
    BOTH = "both"

class WatermarkDecoderBase(ABC):
    """
    Abstract base class for watermark decoders.
    """
    @property
    @abstractmethod
    def supported_media_type(self) -> MediaType:
        """
        Returns the type of media this decoder supports.
        """
        pass
    
    @abstractmethod
    def decode(self, media: Union[np.ndarray, str]) -> np.ndarray:
        """
        Decode the watermark from the image.
        """
        pass

    @abstractmethod
    def detect(self, media: Union[np.ndarray, str]) -> bool:
        """
        Detect if the watermark is present in the image.
        """
        pass

    @abstractmethod
    def verify(self, media: Union[np.ndarray, str]) -> dict:
        """
        Verify if the watermark bits match the original bits.
        """
        pass

    def _load_media(self, input_path: str) -> np.ndarray:
        """
        Load media (image or video) from the specified path.
        """
        is_video = detect_media_type(input_path)
        if is_video:
            media = load_video(input_path)
        else:
            media = load_image(input_path)
        
        return media

    def decode_from_file(self, input_path: str) -> np.ndarray:
        """
        Decode the watermark from the image/video file.
        """
        media = self._load_media(input_path)
        return self.decode(media)

    def detect_from_file(self, input_path: str) -> bool:
        """
        Detect if the watermark is present in the image/video file.
        """
        media = self._load_media(input_path)
        return self.detect(media)
    
    def verify_from_file(self, input_path: str) -> dict:
        """
        Verify if the watermark bits match the original bits in the image/video file.
        """
        media = self._load_media(input_path)
        return self.verify(media)