from .base.watermark_abc import WatermarkDecoderBase
from .base.watermark_processor import WatermarkProcessor, MediaType
from torchvision.transforms.functional import to_tensor
from utils.video_seal_helper import setup_model_from_model_card_fixed
from videoseal.evals.metrics import bit_accuracy, pvalue
from videoseal.models import Videoseal
from pathlib import Path
from typing import Optional

import torch
import numpy as np

VIDEOSEAL_WATERMARK_MESSAGE_INT = 0b0010110010011110111101010110000000001000011011010010110000100111011110000011100001001000100000010000100001110011110100110001011110111101011100011100000110000001111001000011000000100010010000000100100011110001000100110010010011011011101100000011101100100000
VIDEOSEAL_WATERMARK_BITS = (
    np.frombuffer(
        f"{VIDEOSEAL_WATERMARK_MESSAGE_INT:0{256}b}".encode("ascii"),
        dtype=np.uint8,
    ) - 48
)
P_VALUE_THRESHOLD = 1e-6

class VideoSealWatermark(WatermarkDecoderBase):
    """
    Decoder for VideoSeal watermark.
    """
    @property
    def supported_media_type(self) -> MediaType:
        """
        Returns the media type supported by this decoder.
        """
        return MediaType.VIDEO
    
    def __init__(
            self, 
            model: Optional[Videoseal] = None,
            model_name: str = "videoseal_1.0",
            device: Optional[torch.device] = None, 
            chunk_size: int = 16, 
            num_frames_for_extraction: int = 32, 
            pv_threshold: float = P_VALUE_THRESHOLD):
        """
        Initializes the VideoSealWatermark decoder.
        Args:
            model (Optional[Videoseal]): Pre-loaded Videoseal model. If None, it will be loaded from the model card.
            model_name (str): Name of the Videoseal model to load if `model` is None.
            device (Optional[torch.device]): Device to run the model on. If None, it defaults to CUDA if available.
            chunk_size (int): Number of frames to process in a single batch.
            num_frames_for_extraction (int): Total number of frames to analyze from the video.
            pv_threshold (float): P-value threshold for watermark verification.
        """
        
        if model is None:
            model = setup_model_from_model_card_fixed(model_name)
        
        if not isinstance(model, Videoseal):
            raise TypeError("The provided model must be an instance of videoseal.models.Videoseal")
        
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.device = device
        self.model = model.to(device).eval()

        if hasattr(self.model, "compile"):
            self.model.compile()

        self.chunk_size = chunk_size
        self.num_frames_for_extraction = num_frames_for_extraction
        self.pv_threshold = pv_threshold
    
    def _detect_clip(self, clip: np.ndarray) -> torch.Tensor:
        """
        Processes a single clip (chunk of frames) through the model.
        """
        clip_tensor = torch.tensor(clip, dtype=torch.float32, device=self.device)
        clip_tensor = clip_tensor.permute(0, 3, 1, 2) / 255.0

        with torch.no_grad():
            outputs = self.model.detect(clip_tensor, is_video=True)
        
        return outputs["preds"]
    
    def _get_soft_messages(self, media: np.ndarray) -> torch.Tensor:
        """
        Extracts and aggregates soft messages from a video represented as a NumPy array.
        """
        num_total_frames = media.shape[0]
        frames_to_process = min(num_total_frames, self.num_frames_for_extraction)

        if frames_to_process == 0:
            raise ValueError("Media array contains no frames.")
        
        all_preds = []
        for i in range(0, frames_to_process, self.chunk_size):
            end_index = min(i + self.chunk_size, frames_to_process)
            chunk = media[i:end_index]

            if chunk.shape[0] > 0:
                preds = self._detect_clip(chunk)
                all_preds.append(preds)

        if not all_preds:
            raise ValueError("No predictions were made from the video frames.")

        full_soft_preds = torch.cat(all_preds, dim=0)
        ave_soft_preds = full_soft_preds.mean(dim=0)

        return ave_soft_preds
    
    def detect(self, media: np.ndarray) -> bool:
        """
        Detect if a watermark is present by checking the p-value. Returns True if the p-value is below the threshold.
        """
        soft_preds = self._get_soft_messages(media)
        bin_soft_msg = (soft_preds[1:] > 0).byte().cpu()
        ori_msg_tensor = torch.tensor(VIDEOSEAL_WATERMARK_BITS, dtype=torch.float32, device=self.device).byte().cpu()
        pv = pvalue(bin_soft_msg.unsqueeze(0), ori_msg_tensor.unsqueeze(0)).item()

        return pv <= self.pv_threshold

    def decode(self, media: np.ndarray) -> np.ndarray:
        """
        Decodes the watermark message from the media.
        """
        soft_preds = self._get_soft_messages(media)
        soft_message = soft_preds[1:]
        decoded_bits = (soft_message > 0).byte().cpu().numpy()
        return decoded_bits
    
    def verify(self, media: np.ndarray) -> bool:
        """
        Verifies if the watermark is present and decodes the message.
        """
        soft_preds = self._get_soft_messages(media)
        soft_message = soft_preds[1:]

        ori_msg_tensor = torch.tensor(VIDEOSEAL_WATERMARK_BITS, dtype=torch.float32, device=self.device)

        bin_soft_msg = (soft_message > 0).byte().cpu()
        bin_ori_msg = ori_msg_tensor.byte().cpu()

        acc = bit_accuracy(bin_soft_msg.unsqueeze(0), bin_ori_msg.unsqueeze(0)).item()
        pv = pvalue(bin_soft_msg.unsqueeze(0), bin_ori_msg.unsqueeze(0)).item()

        detected = acc >= 0.6 and pv <= P_VALUE_THRESHOLD
        print(f"Bit accuracy: {acc}, P-value: {pv}, Detected: {detected}")

        return {
            "bit_accuracy": acc,
            "is_perfect_match": float(acc == 1.0),
        }
    
if __name__ == "__main__":
    videoseal = VideoSealWatermark()
    processor = WatermarkProcessor(decoder=videoseal)

    # Testing watermark of real videos
    print("Processing real video for watermark detection and decoding...")
    vpath_real = "input/videos/real/BoyMakingUp2_640x360_50fps_10bit_420.mp4"
    detect_real = processor.detect_from_file(vpath_real)
    print(f"Watermark detected in real video: {detect_real}")
    decoded_message_real = processor.decode_from_file(vpath_real)
    print(f"Decoded message from real video: {decoded_message_real}")
    verification_result_real = processor.verify_from_file(vpath_real)
    print(f"Verification result for real video: {verification_result_real}")
    print("*-*" * 50)
    # Testing watermark of VideoSeal videos
    print("Processing VideoSeal video for watermark detection and decoding...")
    vpath_wm = "input/videos/video_seal/2.mp4"
    detect_wm = processor.detect_from_file(vpath_wm)
    print(f"Watermark detected in VideoSeal video: {detect_wm}")
    decoded_message_wm = processor.decode_from_file(vpath_wm)
    print(f"Decoded message from VideoSeal video: {decoded_message_wm}")
    verification_result_wm = processor.verify_from_file(vpath_wm)
    print(f"Verification result for VideoSeal video: {verification_result_wm}")