from .base.watermark_abc import WatermarkDecoderBase
from .base.watermark_processor import WatermarkProcessor, MediaType
from utils.bitstr_helper import msg2str, str2msg
from encoders.hidden.models import HiddenDecoder, HiddenEncoder, EncoderWithJND
from encoders.hidden.attenuations import JND

from pathlib import Path
from urllib.request import urlretrieve
from scipy.stats import binomtest
from typing import Optional
from PIL import Image

import numpy as np
import torch
import torchvision.transforms as transforms
import cv2

# 48-bit StableSignature watermark message
STABLE_SIGNATURE_WATERMARK_MESSAGE_INT = 0b111010110101000001010111010011010100010000100111
STABLE_SIGNATURE_WATERMARK_MESSAGE_BITS = (
    np.frombuffer(
        f"{STABLE_SIGNATURE_WATERMARK_MESSAGE_INT:0{48}b}".encode("ascii"),
        dtype=np.uint8,
    ) - 48
)

class StableSignatureWatermark(WatermarkDecoderBase):
    """
    Decoder for StableSignature watermark.
    """
    @property
    def supported_media_type(self) -> MediaType:
        """
        Returns the media type supported by this decoder.
        """
        return MediaType.IMAGE
    
    def __init__(self, pv_threshold: float = 1e-6, device: Optional[torch.device] = None):
        self.watermark_type = 'bits'
        self.watermark_data = STABLE_SIGNATURE_WATERMARK_MESSAGE_BITS
        self.watermark_length = len(STABLE_SIGNATURE_WATERMARK_MESSAGE_BITS)

        project_root = Path(__file__).resolve().parent.parent
        ckpt_path = project_root / "ckpts" / "hidden_replicate.pth"

        if not ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint file not found at {ckpt_path}")

        self.device = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        self.decoder = HiddenDecoder(num_blocks=8, num_bits=self.watermark_length, channels=64)
        self.encoder = HiddenEncoder(num_blocks=4, num_bits=self.watermark_length, channels=64)

        unnormalize = transforms.Normalize(mean=[-0.485/0.229, -0.456/0.224, -0.406/0.225], std=[1/0.229, 1/0.224, 1/0.225])
        attenuation = JND(preprocess=unnormalize)
        self.encoder_with_jnd = EncoderWithJND(self.encoder, attenuation, scale_channels=False, scaling_i=1, scaling_w=1.5)

        state_dict = torch.load(str(ckpt_path), map_location='cpu', weights_only=False)['encoder_decoder']
        encoder_decoder_state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
        
        decoder_state_dict = {k.replace('decoder.', ''): v for k, v in encoder_decoder_state_dict.items() if 'decoder' in k}
        self.decoder.load_state_dict(decoder_state_dict)
        self.decoder = self.decoder.to(self.device).eval()

        encoder_state_dict = {k.replace('encoder.', ''): v for k, v in encoder_decoder_state_dict.items() if 'encoder' in k}
        self.encoder.load_state_dict(encoder_state_dict)
        self.encoder_with_jnd = self.encoder_with_jnd.to(self.device).eval()

        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        # TODO: Set the preferred threshold for p-value, for now it's 1e-6
        # Reference (cell 27): https://github.com/facebookresearch/stable_signature/blob/main/decoding.ipynb
        self.pv_threshold = pv_threshold

    def _to_rgb_pil(self, image: np.ndarray) -> Image.Image:
        """
        Convert a NumPy array image to a PIL Image in RGB format.
        Args:
            image (np.ndarray): Input image as a NumPy array.
        Returns:
            Image.Image: Converted PIL Image in RGB format.
        """
        if image.ndim == 2:
            rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        else:
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        return Image.fromarray(rgb)

    def encode(self, image: np.ndarray) -> np.ndarray:
        """
        Encode the default watermark message into the image.
        Args:
            image (np.ndarray): Input image as a NumPy array.
            message (str): Message to encode into the watermark.
        Returns:
            np.ndarray: Watermarked image as a NumPy array.
        """
        pil_img = self._to_rgb_pil(image)
        image_tensor = self.transform(pil_img).unsqueeze(0).to(self.device)

        msg_t = torch.from_numpy(self.watermark_data).unsqueeze(0).to(self.device)  # b k
        msg_t = 2 * msg_t - 1

        with torch.no_grad():
            img_w = self.encoder_with_jnd(image_tensor, msg_t)
        
        img_w = self.unnormalize_transform.transforms[0](img_w)
        img_w = torch.clamp(img_w, 0, 1)

        wm_img_pil = transforms.ToPILImage()(img_w.squeeze(0).cpu())
        wm_img_np = np.array(wm_img_pil)

        return wm_img_np

    def decode(self, image: np.ndarray) -> str:
        """
        Decode the watermark from the image.
        Args:
            image (np.ndarray): Input image as a NumPy array.
        Returns:
            str: Decoded watermark message.
        """
        pil_img = self._to_rgb_pil(image)
        image_tensor = self.transform(pil_img).unsqueeze(0).to(self.device)
        with torch.no_grad():
            logits = self.decoder(image_tensor)
        logits = logits.squeeze(0).detach().cpu().numpy()

        bits = (logits > 0).astype(np.uint8)
        return msg2str(bits)

    def detect(self, image: np.ndarray) -> bool:
        """
        Detect if the watermark is present in the image.
        Args:
            image (np.ndarray): Input image as a NumPy array.
        Returns:
            bool: True if the watermark is detected, False otherwise.
        """
        decoded_bits_str = self.decode(image)
        decoded_bits = np.array([int(bit) for bit in decoded_bits_str], dtype=bool)
        matches = np.count_nonzero(decoded_bits == self.watermark_data[:len(decoded_bits)])
        n = min(len(decoded_bits), self.watermark_length)
        pval = binomtest(matches, n, p=0.5, alternative='greater')
        # print(f"P-value of the detection: {pval.pvalue}") # DEBUG
        return pval.pvalue <= self.pv_threshold
    
    def verify(self, image: np.ndarray) -> dict:
        """
        Verify if the watermark is present and decode the message.
        Args:
            image (np.ndarray): Input image as a NumPy array.
        Returns:
            dict: Contains bit accuracy and whether it is a perfect match.
        """
        decoded_bits = self.decode(image)
        decoded_bits = np.array([int(bit) for bit in decoded_bits], dtype=bool)
        
        n = min(len(decoded_bits), self.watermark_length)
        matches = np.count_nonzero(decoded_bits[:n] == self.watermark_data[:n])
        acc = matches / n if n > 0 else 0.0
        is_perfect_match = float(acc == 1.0)

        return {
            "bit_accuracy": float(acc),
            "is_perfect_match": is_perfect_match,
        }

if __name__ == "__main__":
    decoder = StableSignatureWatermark()
    processor = WatermarkProcessor(decoder=decoder)
    # Uncomment the following lines to test with real images and StableSignature images
    # imgpath_real = "input/images/real/4.1.01.tiff"
    # print("Processing real image for watermark detection and decoding...")
    # detect_real = processor.detect_from_file(imgpath_real)
    # print(f"Watermark detected in real image: {detect_real}")
    # decoded_message_real = processor.decode_from_file(imgpath_real)
    # print(f"Decoded message from real image: {decoded_message_real}")
    # verification_result_real = processor.verify_from_file(imgpath_real)
    # print(f"Verification result for real image: {verification_result_real}")
    # print("*-*" * 50)
    # imgpath_wm = "input/images/stable_signature/1.jpeg"
    # print("Processing StableSignature image for watermark detection and decoding...")
    # detect_wm = processor.detect_from_file(imgpath_wm)
    # print(f"Watermark detected in StableSignature image: {detect_wm}")
    # decoded_message_wm = processor.decode_from_file(imgpath_wm)
    # print(f"Decoded message from StableSignature image: {decoded_message_wm}")
    # verification_result_wm = processor.verify_from_file(imgpath_wm)
    # print(f"Verification result for StableSignature image: {verification_result_wm}")

    count_wm = 0
    for imgpath in Path("input/images/stable_signature").glob("*.png"):
        detect_wm = processor.detect_from_file(str(imgpath))
        if detect_wm:
            # print(f"Watermark detected in {imgpath.name}")
            count_wm += 1
        verify_wm = processor.verify_from_file(str(imgpath))
        print(f"{imgpath.name}: {verify_wm['bit_accuracy']:.2f}")

    count_real = 0
    for imgpath in Path("input/images/real").glob("*.tiff"):
        detect_real = processor.detect_from_file(str(imgpath))
        if detect_real:
            # print(f"Watermark incorrectly detected in {imgpath.name}")
            count_real += 1
        verify_real = processor.verify_from_file(str(imgpath))
        print(f"{imgpath.name}: {verify_real['bit_accuracy']:.2f}")

    print(f"Total StableSignature images with detected watermark: {count_wm}")
    print(f"Total real images with incorrectly detected watermark: {count_real}")