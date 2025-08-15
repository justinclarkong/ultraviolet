from modules.stable_signature_watermark import StableSignatureWatermark
from modules.base.watermark_processor import WatermarkProcessor
from .base_benchmark import BaseConfusionMatrixBenchmark, ConfusionMatrixConfig
from pathlib import Path
from typing import Any, Iterable, Optional, Tuple, List
import matplotlib.pyplot as plt
from utils.benchmark_helper import iter_images, infer_distortion_type, DISTORTION_TYPES
import sys

class StableSignatureWatermarkBenchmark(BaseConfusionMatrixBenchmark):
    """
    Benchmark for evaluating the performance of the StableSignatureWatermark class.
    This benchmark will prepare data, compute predictions, and evaluate the watermark detection.
    """

    def __init__(self, subset: str = "overall", config: Optional[ConfusionMatrixConfig] = None):
        """
        Initialize the benchmark with a configuration.
        If no configuration is provided, a default one will be used.
        """
        super().__init__(config or ConfusionMatrixConfig())
        self.subset = subset
        self.watermark_detector = StableSignatureWatermark()
        self.watermark_processor = WatermarkProcessor(self.watermark_detector)

        self.real_dir = Path("input/images/real")
        self.wm_dir = Path("input/images/stable_signature")

    def _select_paths(self) -> Tuple[List[Path], List[Path]]:
        """
            Return (real_paths, wm_paths) for the benchmark.
        """
        subset = self.subset.lower()

        def select_for_dir(base: Path, want_undistorted: Optional[bool], dtype: Optional[str]) -> List[Path]:
            out: List[Path] = []
            for p in iter_images(base):
                d = infer_distortion_type(p.name)
                if want_undistorted is True and d is not None:
                    continue
                if want_undistorted is False and d is None:
                    continue
                if dtype is not None and d != dtype:
                    continue
                out.append(p)
            return out
        
        if subset == "overall":
            real = list(iter_images(self.real_dir))
            wm = list(iter_images(self.wm_dir))
            return real, wm
        
        if subset == "undistorted":
            real = select_for_dir(self.real_dir, True, None)
            wm = select_for_dir(self.wm_dir, True, None)
            return real, wm
        
        if subset == "distorted_combined":
            real = select_for_dir(self.real_dir, False, None)
            wm = select_for_dir(self.wm_dir, False, None)
            return real, wm
        
        if subset.startswith("distorted_type:"):
            dtype = subset.split(":", 1)[1].strip().lower()
            if dtype not in DISTORTION_TYPES:
                raise ValueError(f"Unknown distortion type: {dtype}. Valid types are: {', '.join(DISTORTION_TYPES)}")
            real = select_for_dir(self.real_dir, False, dtype)
            wm = select_for_dir(self.wm_dir, False, dtype)
            return real, wm
        
        raise ValueError(f"Unknown subset: {subset}. Valid subsets are: overall, undistorted, distorted_combined, distorted_type:<type>")

    def prepare_data(self) -> Tuple[Iterable[Any], Iterable[Any]]:
        """
        Prepare the data for the benchmark. This method should return the true labels and predicted labels.
        """
        y_true: List[int] = []
        y_pred: List[int] = []

        real_paths, wm_paths = self._select_paths()

        print(f"Processing {len(real_paths)} real images...")
        for idx, p in enumerate(real_paths, start=1):
            y_true.append(0)
            pred = self.watermark_processor.detect_from_file(str(p))
            y_pred.append(int(pred) if pred is not None else 0)
            if idx % 10 == 0 or idx == len(real_paths):
                sys.stdout.write(f"\rProcessed {idx}/{len(real_paths)} real images.")
                sys.stdout.flush()
        print()
        
        print(f"Processing {len(wm_paths)} watermarked images...")
        for idx, p in enumerate(wm_paths, start=1):
            y_true.append(1)
            pred = self.watermark_processor.detect_from_file(str(p))
            y_pred.append(int(pred) if pred is not None else 0)
            if idx % 10 == 0 or idx == len(wm_paths):
                sys.stdout.write(f"\rProcessed {idx}/{len(wm_paths)} watermarked images.")
                sys.stdout.flush()
        print()

        print(f"Prepared {len(y_true)} samples: {len(real_paths)} real, {len(wm_paths)} watermarked")
        return y_true, y_pred


if __name__ == "__main__":
    cfg = ConfusionMatrixConfig(labels=[0, 1])
    scenarios = [
        # ("overall", "Overall"),
        ("undistorted", "Undistorted"),
        # ("distorted_combined", "Distorted Combined"),
        # *[(f"distorted_type:{dtype}", f"Distorted {dtype.capitalize()}") for dtype in DISTORTION_TYPES],
    ]

    out_dir = Path("out")
    out_dir.mkdir(parents=True, exist_ok=True)

    for key, title in scenarios:
        try:
            bench = StableSignatureWatermarkBenchmark(subset=key, config=cfg).run()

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