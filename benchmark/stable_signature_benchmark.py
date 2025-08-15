from modules.stable_signature_watermark import StableSignatureWatermark
from modules.base.watermark_processor import WatermarkProcessor
from .base_benchmark import BaseConfusionMatrixBenchmark, ConfusionMatrixConfig
from pathlib import Path
from typing import Any, Iterable, Optional, Tuple, List
from utils.benchmark_helper import iter_images, infer_distortion_type, DISTORTION_TYPES
from concurrent.futures import ThreadPoolExecutor, as_completed

import matplotlib.pyplot as plt
import sys
import csv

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
        results = []

        real_paths, wm_paths = self._select_paths()

        def process_image(p: Path, true_label: int) -> tuple:
                pred = self.watermark_processor.detect_from_file(str(p))
                prediction = int(pred) if pred is not None else 0
                return (str(p), true_label, prediction)
        
        with ThreadPoolExecutor() as executor:
            real_futures = {executor.submit(process_image, p, 0): p for p in real_paths}
            wm_futures = {executor.submit(process_image, p, 1): p for p in wm_paths}

            real_done = 0
            total_real = len(real_futures)
            for future in as_completed(real_futures):
                results.append(future.result())
                real_done += 1
                sys.stdout.write(f"\rProcessed {real_done}/{total_real} real images")
                sys.stdout.flush()
            print()

            wm_done = 0
            total_wm = len(wm_futures)
            for future in as_completed(wm_futures):
                results.append(future.result())
                wm_done += 1
                sys.stdout.write(f"\rProcessed {wm_done}/{total_wm} watermarked images")
                sys.stdout.flush()
            print()

        for _, t, pred in results:
            y_true.append(t)
            y_pred.append(pred)

        csv_filename = f"labels_{self.subset}.csv"
        with open(csv_filename, "w", newline="", encoding="utf-8") as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow(["image_path", "true_label", "predicted_label"])
            for path, true_label, predicted_label in results:
                writer.writerow([path, true_label, predicted_label])
        print(f"Results saved to {csv_filename}")

        print(f"Prepared {len(y_true)} samples: {len(real_paths)} real, {len(wm_paths)} watermarked")
        return y_true, y_pred


if __name__ == "__main__":
    cfg = ConfusionMatrixConfig(labels=[0, 1])
    scenarios = [
        # ("overall", "Overall"),
        # ("undistorted", "Undistorted"),
        # ("distorted_combined", "Distorted Combined"),
        # *[(f"distorted_type:{dtype}", f"Distorted {dtype.capitalize()}") for dtype in DISTORTION_TYPES],
        ("distorted_type:blurred", "Blurred"),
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