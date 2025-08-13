import pytest
import numpy as np
import cv2
from modules.base.watermark_processor import WatermarkProcessor
from modules.base.watermark_abc import WatermarkDecoderBase

# --- Test Setup: Create a Fake Decoder for testing the Processor in isolation ---

class FakeDecoder(WatermarkDecoderBase):
    """A mock decoder that conforms to the WatermarkDecoderBase interface."""
    def decode(self, image: np.ndarray) -> np.ndarray:
        return np.array([1, 0, 1, 0])

    def detect(self, image: np.ndarray) -> bool:
        return True

    def verify(self, image: np.ndarray) -> dict:
        return {"matches": 10, "total_bits": 10, "confidence": "High"}

@pytest.fixture
def fake_decoder() -> FakeDecoder:
    return FakeDecoder()

@pytest.fixture
def processor(fake_decoder: FakeDecoder) -> WatermarkProcessor:
    return WatermarkProcessor(fake_decoder)

@pytest.fixture
def sample_image_path(tmp_path) -> str:
    """Creates a dummy image file and returns its path."""
    path = tmp_path / "test.png"
    image = np.zeros((10, 10, 3), dtype=np.uint8)
    cv2.imwrite(str(path), image)
    return str(path)

# --- Tests for the WatermarkProcessor ---

class TestWatermarkProcessor:
    """Tests the file I/O and orchestration logic of the WatermarkProcessor."""

    def test_processor_init_type_error(self):
        """Tests that the processor rejects a decoder that doesn't follow the ABC."""
        with pytest.raises(TypeError):
            WatermarkProcessor(decoder="not a valid decoder")

    def test_detect_from_file(self, processor, sample_image_path):
        """Tests file-based detect calls the decoder's detect method."""
        result = processor.detect_from_file(sample_image_path)
        assert result is True

    def test_detect_from_file_nonexistent(self, processor):
        """Tests that detect_from_file raises FileNotFoundError."""
        with pytest.raises(FileNotFoundError):
            processor.detect_from_file("nonexistent.png")

    def test_verify_from_file(self, processor, sample_image_path):
        """Tests file-based verify calls the decoder's verify method."""
        result = processor.verify_from_file(sample_image_path)
        assert isinstance(result, dict)
        assert result["confidence"] == "High"

    def test_verify_from_file_nonexistent(self, processor):
        """Tests that verify_from_file raises FileNotFoundError."""
        with pytest.raises(FileNotFoundError):
            processor.verify_from_file("nonexistent.png")