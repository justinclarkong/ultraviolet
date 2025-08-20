import pathlib
import importlib
import inspect
from typing import List, Dict, Type
from .watermark_abc import WatermarkDecoderBase, MediaType
from utils.wm_helper import detect_media_type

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

    def detect(self, image_path: str) -> Dict[str, dict]:
        """
            Runs all discovered decoders on the given image path.
        """
        image_path = str(pathlib.Path.cwd() / image_path)
        results = {}
        if not self.decoder_classes:
            print("No watermark decoders found.")
            return results
        
        is_video = detect_media_type(image_path)

        compatible_decoders = self._get_compatible_decoders(is_video)
        if not compatible_decoders:
            print(f"No compatible decoders found for {'video' if is_video else 'image'} media.")
            return results

        print(f"Running {len(compatible_decoders)} decoders on media: {image_path}")
        for decoder_class in self.decoder_classes:
            try:
                decoder_instance = decoder_class()
                result = decoder_instance.detect_from_file(image_path)
                results[decoder_class.__name__] = {
                    "message": "Watermark detected" if result else "No watermark detected"
                }
            except Exception as e:
                # print(f"Error running decoder {decoder_class.__name__}: {e}")
                results[decoder_class.__name__] = {
                    "message": "No watermark detected",
                }

        return results
    
if __name__ == "__main__":
    manager = DecoderManager()
    image_path = "input/images/invisible-watermark/7.png"
    results = manager.detect(image_path)
    for decoder_name, result in results.items():
        print(f"{decoder_name}: {result['message']}")

    video_path = "input/videos/video_seal/2.mp4"
    results = manager.detect(video_path)
    for decoder_name, result in results.items():
        print(f"{decoder_name}: {result['message']}")