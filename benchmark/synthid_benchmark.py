from .base_benchmark import BaseConfusionMatrixBenchmark, ConfusionMatrixConfig
from modules.synthid_watermark import SynthIDWatermark
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt

class SynthIdWatermarkBenchmark(BaseConfusionMatrixBenchmark):
    """
    Benchmark for evaluating the performance of the VideoSealWatermark class.
    This benchmark will prepare data, compute predictions, and evaluate the watermark detection.
    """
    def __init__(self, subset: str = "overall", config: Optional[ConfusionMatrixConfig] = None):
        """
        Initialize the benchmark with a configuration.
        If no configuration is provided, a default one will be used.
        """
        super().__init__(config or ConfusionMatrixConfig())
        self.subset = subset
        self.watermark_detector = SynthIDWatermark()
        self.real_dir = Path.cwd() / Path("input/images/test/real")
        self.wm_dir = Path.cwd() / Path("input/images/test/wm")

if __name__ == "__main__":
    cfg = ConfusionMatrixConfig(labels=[0, 1])
    scenarios = [
        ("overall", "Overall"),
        # ("undistorted", "Undistorted"),
    ]

    out_dir = Path("out")
    out_dir.mkdir(parents=True, exist_ok=True)

    for key, title in scenarios:
        try:
            bench = SynthIdWatermarkBenchmark(subset=key, config=cfg).run()

            cm = bench.compute()
            acc = bench.accuracy()
            rep = bench.report()

            print(f"\n===== {title} =====")
            print("Confusion Matrix:\n", cm)
            print("Accuracy:", acc)
            print(rep)

            base_name = f"synthid_{key.replace(':', '_')}"
            report_path = out_dir / f"{base_name}.txt"
            with report_path.open("w", encoding="utf-8") as f:
                f.write("===== SynthID Watermark Benchmark Results =====\n")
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
            print(f"Error during benchmark for {title}: {e}")