from modules.videoseal_watermark import VideoSealWatermark
from modules.base.watermark_processor import WatermarkProcessor
from .base_benchmark import BaseConfusionMatrixBenchmark, ConfusionMatrixConfig
from pathlib import Path
from typing import Optional
from utils.benchmark_helper import DISTORTION_TYPES_VID

import matplotlib.pyplot as plt

class VideoSealWatermarkBenchmark(BaseConfusionMatrixBenchmark):
    """
    Benchmark for evaluating the performance of the VideoSealWatermark class.
    This benchmark will prepare data, compute predictions, and evaluate the watermark detection.
    """
    def __init__(self, subset: str = "overall", config: Optional[ConfusionMatrixConfig] = None):
        """
        Initialize the benchmark with a configuration.
        If no configuration is provided, a default one will be used.
        """
        super().__init__(config or ConfusionMatrixConfig(), include_videos=True)
        self.subset = subset
        self.watermark_detector = VideoSealWatermark()
        self.watermark_processor = WatermarkProcessor(self.watermark_detector)
        self.real_dir = Path("input/videos/real")
        self.wm_dir = Path("input/videos/video_seal")

if __name__ == "__main__":
    cfg = ConfusionMatrixConfig(labels=[0, 1])
    scenarios = [
        # ("overall", "Overall"),
        ("undistorted", "Undistorted"),
        # ("distorted_combined", "Distorted Combined"),
        # *[(f"distorted_type:{dtype}", f"Distorted {dtype.capitalize()}") for dtype in DISTORTION_TYPES_VID],
        # ("distorted_type:blurred", "Blurred"),
    ]

    out_dir = Path("out")
    out_dir.mkdir(parents=True, exist_ok=True)

    for key, title in scenarios:
        try:
            bench = VideoSealWatermarkBenchmark(subset=key, config=cfg).run()

            cm = bench.compute()
            acc = bench.accuracy()
            rep = bench.report()

            print(f"\n===== {title} =====")
            print("Confusion Matrix:\n", cm)
            print("Accuracy:", acc)
            print(rep)

            base_name = f"stable_signature_{key.replace(':', '_')}"
            report_path = out_dir / f"{base_name}.txt"
            with report_path.open("w", encoding="utf-8") as f:
                f.write("===== Stable Signature Watermark Benchmark Results =====\n")
                f.write(f"Subset: {bench.subset}\n")
                f.write(f"Confusion Matrix:\n{cm}\n")
                f.write(f"Accuracy: {acc}\n")
                f.write(f"Report:\n{rep}\n")
                f.write(f"Watermark Detector: {bench.watermark_detector.__class__.__name__}\n")

            fig, ax = bench.plot(title=f"{title} - {bench.watermark_detector.__class__.__name__}")
            ax.set_xlabel("Predicted")
            ax.set_ylabel("True")
            plt.tight_layout()
            fig.savefig(out_dir / f"{base_name}.png", dpi=150)
            plt.close(fig)

        except Exception as e:
            print(f"Error running scenario '{key}': {e}")