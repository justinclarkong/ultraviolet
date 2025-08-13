import pytest
import numpy as np
import cv2
from modules.invis_watermark import (InvisibleWatermark, WATERMARK_BITS, WATERMARK_MESSAGE_INT)

@pytest.fixture(scope="module")
def sample_image() -> np.ndarray:
    """Creates a consistent, simple dummy image for all tests."""
    image = np.zeros((256, 256, 3), dtype=np.uint8)
    # Add some text to ensure it's not just a blank canvas
    return cv2.putText(image, 'Test', (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

@pytest.fixture(scope="module")
def watermarker() -> InvisibleWatermark:
    """Provides a pre-configured watermarker."""
    return InvisibleWatermark()

class TestInvisibleWatermark:
    """Tests the core logic of InvisibleWatermark operating on NumPy arrays."""

    def test_initialization_default(self, watermarker):
        assert watermarker.watermark_type == 'bits'
        assert watermarker.watermark_length == len(WATERMARK_BITS)
        assert np.array_equal(watermarker.watermark_data, np.array(WATERMARK_BITS, dtype=bool))
        assert watermarker.original_content is None

    def test_decode_returns_list(self, sample_image, watermarker):
        """Tests that decode returns a list of bits or None."""
        decoded_bits = watermarker.decode(sample_image)
        assert decoded_bits is None or isinstance(decoded_bits, list)

    def test_verify_with_non_bit_watermark(self, watermarker, sample_image):
        """Tests that verify raises error for non-bit watermarks."""
        original_type = watermarker.watermark_type
        watermarker.watermark_type = 'bytes'
        
        with pytest.raises(ValueError, match="This method is only applicable for bit-based watermarks."):
            watermarker.verify(sample_image)
        
        watermarker.watermark_type = original_type

    def test_verify_returns_dict(self, sample_image, watermarker):
        """Tests that verify returns a properly structured dictionary."""
        result = watermarker.verify(sample_image)
        
        assert isinstance(result, dict)
        assert "matches" in result
        assert "total_bits" in result
        assert "confidence" in result
        assert isinstance(result["matches"], (int, np.integer))
        assert isinstance(result["total_bits"], int)
        assert isinstance(result["confidence"], str)

    def test_verify_with_failed_decode(self, sample_image, watermarker, monkeypatch):
        """Tests verify behavior when decode fails."""
        monkeypatch.setattr(watermarker, 'decode', lambda img: None)
        
        result = watermarker.verify(sample_image)
        assert result["matches"] == 0
        assert result["total_bits"] == watermarker.watermark_length
        assert result["confidence"] == "Decoding failed"

    def test_detect_returns_bool(self, sample_image, watermarker):
        """Tests that detect returns a boolean."""
        result = watermarker.detect(sample_image)
        assert isinstance(result, bool)