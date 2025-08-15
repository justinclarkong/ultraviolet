from imwatermark import WatermarkDecoder
from typing import List, Union, Optional
from .base.watermark_abc import WatermarkDecoderBase, MediaType
from .base.watermark_processor import WatermarkProcessor
from PIL import Image
from pathlib import Path
import numpy as np

# Watermark message from Stability AI, encoded as an integer.
# https://github.com/Stability-AI/generative-models/blob/main/scripts/demo/detect.py
WATERMARK_MESSAGE_INT = 0b101100111110110010010000011110111011000110011110
WATERMARK_BITS = [int(bit) for bit in bin(WATERMARK_MESSAGE_INT)[2:]]

# Confidence levels for bit-based watermark detection based on the number of matched bits.
# Format: [match_threshold, "message"]
MATCH_VALUES = [
    [27, "No watermark detected"],
    [33, "Partial watermark match. Cannot determine with certainty."],
    [35, "Likely watermarked. In our test 0.02% of real images were "
         'falsely detected as "Likely watermarked"'],
    [49, "Very likely watermarked. In our test no real images were "
         'falsely detected as "Very likely watermarked"'],
]
            
class InvisibleWatermark(WatermarkDecoderBase):
    """
        A class for encoding and decoding invisible watermarks in images.
    """
    @property
    def supported_media_type(self) -> MediaType:
        """
            Returns the media type supported by this decoder.
        """
        return MediaType.IMAGE
    
    def __init__(self, content: Optional[Union[str, int, List[int]]] = None):
        self.watermark_type: str = 'bits'
        self.watermark_data: Optional[Union[bytes, np.ndarray]] = np.array(WATERMARK_BITS, dtype=bool)
        self.watermark_length: int = len(WATERMARK_BITS)
        self.original_content = content
        self.decoder = WatermarkDecoder(self.watermark_type, self.watermark_length)
    
    def decode(self, image: np.ndarray) -> Union[List[int], None]:
        """
            Decode the watermark from the image as bits.
        """
        try:
            decoded_content = self.decoder.decode(image)
            if isinstance(decoded_content, np.ndarray):
                return decoded_content.tolist()
            elif isinstance(decoded_content, list):
                return decoded_content
            else:
                bit_array = np.unpackbits(np.frombuffer(decoded_content, dtype=np.uint8))
                return bit_array.tolist()
        except Exception as e:
            # print(f"Error decoding watermark: {e}") # DEBUG
            return None
    
    def detect(self, image: np.ndarray) -> bool:
        """
            Detects if the watermark is present in the image, if at least 35 bits match.
        """
        decoded_bits = self.decode(image)
        if decoded_bits is None:
            return False
        
        decoded_bits = np.array(decoded_bits, dtype=bool)
        min_length = min(len(decoded_bits), self.watermark_length)

        decoded_trunc = decoded_bits[:min_length]
        wm_trunc = self.watermark_data[:min_length]
    
        matches = np.sum(decoded_trunc == wm_trunc)
        return bool(matches >= 35)
        
    def verify(self, image: np.ndarray) -> dict:
        """
            Verifies if the watermark bits match the original bits.
            This is specifically for bit-based watermarks, following the MATCH_VALUES preset by Stability AI.
        """
        if self.watermark_type != 'bits':
            raise ValueError("This method is only applicable for bit-based watermarks.")
        
        decoded_bits = self.decode(image)
        if decoded_bits is None:
            return {
                "matches": 0,
                "total_bits": self.watermark_length,
                "confidence": "Decoding failed"
            }
        
        decoded_bits = np.array(decoded_bits, dtype=bool)
        min_length = min(len(decoded_bits), self.watermark_length)

        decoded_trunc = decoded_bits[:min_length]
        wm_trunc = self.watermark_data[:min_length]
    
        matches = np.sum(decoded_trunc == wm_trunc)
        confidence_msg = MATCH_VALUES[-1][1]
        for threshold, message in MATCH_VALUES:
            if matches <= threshold:
                confidence_msg = message
                break

        return {
            "matches": int(matches),
            "total_bits": min_length,
            "confidence": confidence_msg
        }

            
    if __name__ == "__main__":
        imgpath = "input/images/invisible-watermark/1.png"
        imgpathreal = "input/images/real/4.1.01.tiff"
        detect = WatermarkProcessor(InvisibleWatermark())
        detected = detect.detect_from_file(imgpath)
        print(f"Watermarked? {detected}")