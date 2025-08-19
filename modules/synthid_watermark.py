import asyncio
import os
import tempfile
import platform
import shutil
from typing import Optional

import cv2
from .base.watermark_abc import WatermarkDecoderBase, MediaType
from .base.watermark_processor import WatermarkProcessor
from pydoll.browser import Chrome
from pydoll.browser.options import ChromiumOptions

class SynthIDWatermark(WatermarkDecoderBase):
    """Class for detecting SynthID watermarks in images using Google Lens."""

    @property
    def supported_media_type(self) -> MediaType:
        return MediaType.IMAGE

    def __init__(self, binary_location: Optional[str] = None):
        self.options = ChromiumOptions()
        # choose a default Chrome/Chromium on Windows or Unix
        chosen = binary_location or self._find_chrome_binary()
        self.options.binary_location = chosen

    @staticmethod
    def _find_chrome_binary() -> str:
        # Windows default install paths (include Microsoft Edge)
        if platform.system() == "Windows":
            candidates = [
                os.path.join(os.environ.get("PROGRAMFILES", ""),
                             "Microsoft", "Edge", "Application", "msedge.exe"),
                os.path.join(os.environ.get("PROGRAMFILES(X86)", ""),
                             "Microsoft", "Edge", "Application", "msedge.exe"),
                os.path.join(os.environ.get("PROGRAMFILES", ""),
                             "Google", "Chrome", "Application", "chrome.exe"),
                os.path.join(os.environ.get("PROGRAMFILES(X86)", ""),
                             "Google", "Chrome", "Application", "chrome.exe"),
                shutil.which("msedge"),
                shutil.which("edge"),
                shutil.which("chrome"),
                shutil.which("msedge.exe"),
            ]
        else:
            # macOS / Linux - include Microsoft Edge variants too
            if platform.system() == "Darwin":
                candidates = [
                    "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
                    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
                    shutil.which("microsoft-edge"),
                    shutil.which("microsoft-edge-stable"),
                    shutil.which("google-chrome"),
                    shutil.which("chrome"),
                ]
            else:
                # Linux
                candidates = [
                    shutil.which("microsoft-edge"),
                    shutil.which("microsoft-edge-stable"),
                    shutil.which("microsoft-edge-dev"),
                    shutil.which("microsoft-edge-beta"),
                    shutil.which("chromium-browser"),
                    shutil.which("chromium"),
                    shutil.which("google-chrome"),
                    shutil.which("chrome"),
                ]
        for path in candidates:
            if path and os.path.exists(path):
                return path
        raise FileNotFoundError(
            "Chrome/Chromium/Microsoft Edge binary not found. "
            "Install a supported browser or pass `binary_location` explicitly."
        )

    async def _async_detect(self, filepath: str) -> bool:
        async with Chrome(options=self.options) as browser:
            tab = await browser.start()
            await tab.go_to("https://www.google.com/?olud")
            file_input = await tab.find(tag_name="input", type="file", timeout=10)
            await file_input.set_input_files([filepath])
            await (await tab.find(tag_name="span", text="About this image", timeout=10)).click()
            try:
                element = await tab.find(class_name="RbVNtf", timeout=10)
                text = await element.text
                return text == "Made with Google AI"
            except Exception:
                return False

    # def detect(self, media: "np.ndarray") -> bool:
    #     """Detect if the SynthID watermark is present in the image."""
    #     with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
    #         tmp_path = tmp.name
    #     try:
    #         cv2.imwrite(tmp_path, media)
    #         return asyncio.run(self._async_detect(tmp_path))
    #     finally:
    #         if os.path.exists(tmp_path):
    #             os.remove(tmp_path)

    def detect(self, path: str) -> bool:
        """Detect if the SynthID watermark is present in the image."""
        if not os.path.exists(path):
            raise FileNotFoundError(f"Image file {path} not found.")
        
        return asyncio.run(self._async_detect(path))

    def decode(self, media):
        """Decoding not supported for SynthID watermarks."""
        raise NotImplementedError("SynthID watermark decoding is not supported.")

    def verify(self, media) -> dict:
        """Verify presence of SynthID watermark in the image."""
        detected = self.detect(media)
        return {"detected": detected}

if __name__ == "__main__":
    image_path = os.path.join(os.getcwd(), "input/images/synthid/2.png")
    watermark_detector = SynthIDWatermark()
    processor = WatermarkProcessor(decoder=watermark_detector)
    result = processor.detect_from_file(image_path)
    print(f"SynthID watermark detected: {result}")