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

        # Process real images (not watermarked)
        for image_path in Path("input/images/real").glob("*.tiff"):
            y_true.append(0)
            pred = self.watermark_processor.detect_from_file(str(image_path))
            y_pred.append(pred)

        # Process non-distorted watermarked images
        for image_path in Path("input/images/invisible-watermark").glob("*.png"):
            y_true.append(1)
            pred = self.watermark_processor.detect_from_file(str(image_path))
            y_pred.append(pred)

        # Process distorted watermarked images
        distortion_types = ["blurred", "compressed", "cropped"]
        scaling_increments = range(5, 205, 5)
        other_increments = range(5, 100, 5)

        for distortion_method in distortion_types:
            for increment in other_increments:
                # Assuming image numbers go from 1-100
                for img_num in range(1, 101):
                    file_name = f"{img_num}-{distortion_method}-{increment}%.png"
                    image_path = Path("input/images/invis-watermark") / file_name
                    if image_path.exists():
                        y_true.append(1)
                        pred = self.watermark_processor.detect_from_file(str(image_path))
                        y_pred.append(pred)
        
        # Process scaled images separately due to different increment range
        for increment in scaling_increments:
            for img_num in range(1, 201):
                file_name = f"{img_num}-scaled-{increment}%.png"
                image_path = Path("input/images/invis-watermark") / file_name
                if image_path.exists():
                    y_true.append(1)
                    pred = self.watermark_processor.detect_from_file(str(image_path))
                    y_pred.append(pred)

        # DEBUG: print(f"Prepared {len(y_true)} true labels and {len(y_pred)} predicted labels.")
        return y_true, y_pred
    
# Main execution block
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
    