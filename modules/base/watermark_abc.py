from abc import ABC, abstractmethod
from enum import Enum
import numpy as np
from typing import Union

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