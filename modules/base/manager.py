import pathlib
import importlib
import inspect
from typing import List, Dict, Type
from .watermark_abc import WatermarkDecoderBase, MediaType
from utils.wm_helper import detect_media_type

from concurrent.futures import ThreadPoolExecutor, as_completed

class DecoderManager:
    """
        Discovers and runs all available watermark decoders in the package.
    """
    def __init__(self):
        self.decoder_classes: List[Type[WatermarkDecoderBase]] = self._discover_decoders()
    
    def _discover_decoders(self) -> List[Type[WatermarkDecoderBase]]:
        """
            Dynamically discovers all WatermarkDecoderBase subclasses in the modules.
        """
        decoders = []
        package_dir = pathlib.Path(__file__).parent.parent

        for file in package_dir.glob("*.py"):
            if file.name == "__init__.py":
                continue

            module_name = f"{package_dir.name}.{file.stem}"
            try:
                module = importlib.import_module(module_name)
                for _, member_class in inspect.getmembers(module, inspect.isclass):
                    if issubclass(member_class, WatermarkDecoderBase) and member_class is not WatermarkDecoderBase:
                        print(f"Discovered decoder: {member_class.__name__}")
                        decoders.append(member_class)
            except ImportError as e:
                print(f"Error importing module {module_name}: {e}")
        return decoders
    
    def _get_compatible_decoders(self, is_video: bool) -> List[Type[WatermarkDecoderBase]]:
        """
            Filters the discovered decoders based on the media type.
        """
        compatible_decoders = []
        target_type = MediaType.VIDEO if is_video else MediaType.IMAGE

        for decoder_class in self.decoder_classes:
            try:
                decoder_instance = decoder_class()
                supported_type = decoder_instance.supported_media_type
                if supported_type == MediaType.BOTH or supported_type == target_type:
                    compatible_decoders.append(decoder_class)
                else:
                    print(f"Decoder {decoder_class.__name__} is not compatible with {'video' if is_video else 'image'} media.")
            except Exception as e:
                print(f"Error initializing decoder {decoder_class.__name__}: {e}")

        return compatible_decoders

    def detect(self, image_path: str, max_workers: int | None = None) -> Dict[str, dict]:
        """
            Runs all compatible decoders on the given media path in parallel.
        """
        image_path = str(pathlib.Path.cwd() / image_path)
        results: Dict[str, dict] = {}
        if not self.decoder_classes:
            print("No watermark decoders found.")
            return results

        is_video = detect_media_type(image_path)
        compatible_decoders = self._get_compatible_decoders(is_video)
        if not compatible_decoders:
            print(f"No compatible decoders found for {'video' if is_video else 'image'} media.")
            return results

        print(f"Running {len(compatible_decoders)} decoders on media: {image_path}")

        def run_decoder(decoder_class: Type[WatermarkDecoderBase]) -> tuple[str, bool]:
            inst = decoder_class()
            detected = inst.detect_from_file(image_path)
            return decoder_class.__name__, bool(detected)

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_map = {executor.submit(run_decoder, dc): dc for dc in compatible_decoders}
            for fut in as_completed(future_map):
                dc = future_map[fut]
                name = dc.__name__
                try:
                    dec_name, detected = fut.result()
                    results[dec_name] = {
                        "message": "Watermark detected" if detected else "No watermark detected"
                    }
                except Exception:
                    results[name] = {
                        "message": "No watermark detected",
                    }
        return results
    
if __name__ == "__main__":
    manager = DecoderManager()
    # image_path = "input/images/invisible-watermark/7.png"
    # results = manager.detect(image_path)
    # for decoder_name, result in results.items():
    #     print(f"{decoder_name}: {result['message']}")

    video_path = "input/videos/video_seal/2.mp4"
    results = manager.detect(video_path)
    for decoder_name, result in results.items():
        print(f"{decoder_name}: {result['message']}")