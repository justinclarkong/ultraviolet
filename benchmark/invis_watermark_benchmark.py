from modules.invis_watermark import InvisibleWatermark
from modules.base.watermark_processor import WatermarkProcessor
from .base_benchmark import BaseConfusionMatrixBenchmark, ConfusionMatrixConfig
from typing import Any, Iterable, Optional, Tuple
from pathlib import Path
import matplotlib.pyplot as plt
import re

class InvisibleWatermarkBenchmark(BaseConfusionMatrixBenchmark):
    """
    Benchmark for evaluating the performance of the InvisibleWatermark class.
    This benchmark will prepare data, compute predictions, and evaluate the watermark detection.
    """

    def __init__(self, config: Optional[ConfusionMatrixConfig] = None):
        """
        Initialize the benchmark with a configuration.
        If no configuration is provided, a default one will be used.
        """
        super().__init__(config or ConfusionMatrixConfig())
        self.watermark_detector = InvisibleWatermark()
        self.watermark_processor = WatermarkProcessor(self.watermark_detector)

    def prepare_data(self) -> Tuple[Iterable[Any], Iterable[Any]]:
        """
        Prepare the data for the benchmark. This method should return the true labels and predicted labels.
        """
        y_true = []
        y_pred = []

        for image_path in Path("input/images/real").glob("*.tiff"):
            y_true.append(0)
            pred = self.watermark_processor.detect_from_file(str(image_path))
            y_pred.append(pred)

        for image_path in Path("input/images/invisible-watermark").glob("*.png"):
            y_true.append(1)
            pred = self.watermark_processor.detect_from_file(str(image_path))
            y_pred.append(pred)

        # DEBUG: print(f"Prepared {len(y_true)} true labels and {len(y_pred)} predicted labels.")

        # TODO: process distorted watermarked images and add them to y_true and y_pred
        distortion_pattern = re.compile(r"(\d+)_(blurred)-(\d+)%\.(png|jpg)$", re.IGNORECASE)
        distortion_folder = Path("input/images/invisible-watermark")

        
        for image_path in distortion_folder.glob("*"):
            filename = image_path.name
            match = distortion_pattern.match(filename)
            if not match:
                continue

            img_num, distortion, increment_str, ext = match.groups()
            increment = int(increment_str)

            try:
                y_true.append(1)  # distorted images should be labeled 1 (watermarked)
                pred = self.watermark_processor.detect_from_file(str(image_path))

                # If detection failed, treat as "no watermark detected" (0)
                if pred is None:
                    pred = 0

                y_pred.append(pred)
                print(f"Processed distorted image: {filename}, predicted: {pred}")

            except Exception as e:
                print(f"Error processing {filename} -> Distortion: {distortion}, Level: {increment}%")
                print(f"Error message: {e}")

    
if __name__ == "__main__":
    benchmark = InvisibleWatermarkBenchmark()
    benchmark.run()  
    print("Confusion Matrix:\n", benchmark.compute()) #can someone format this to include the distortion ones too? 
    print("Accuracy:", benchmark.accuracy())
    print(benchmark.report())

    fig, ax = benchmark.plot()
    plt.title(f"Confusion Matrix for {benchmark.watermark_detector.__class__.__name__}")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.show()
    
  
    