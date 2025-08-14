from modules.stable_signature_watermark import StableSignatureWatermark
from modules.base.watermark_processor import WatermarkProcessor
from .base_benchmark import BaseConfusionMatrixBenchmark, ConfusionMatrixConfig
from pathlib import Path
from typing import Any, Iterable, Optional, Tuple, List
import re
import matplotlib.pyplot as plt

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp")
DISTORTION_TYPES = ("cropped", "blurred", "compressed", "scaled")
DISTORTION_RX = re.compile(r"(cropped|blurred|compressed|scaled)", re.IGNORECASE)

def infer_distortion_type(filename: str) -> str:
    """
    Infer the distortion type from the filename.
    If no distortion type is found, return 'unknown'.
    """
    match = DISTORTION_RX.search(filename)
    if not match:
        return None
    return match.group(1).lower()

def iter_images(dir_path: Path) -> Iterable[Path]:
    """
    Iterate over all image files in the given directory.
    This will yield paths to images with specified extensions.
    """
    for p in dir_path.iterdir():
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            yield p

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

        for p in real_paths:
            y_true.append(0)
            pred = self.watermark_processor.detect_from_file(str(p))
            y_pred.append(int(pred) if pred is not None else 0)
        
        for p in wm_paths:
            y_true.append(1)
            pred = self.watermark_processor.detect_from_file(str(p))
            y_pred.append(int(pred) if pred is not None else 0)
        
        print(f"Prepared {len(y_true)} samples: {len(real_paths)} real, {len(wm_paths)} watermarked")
        return y_true, y_pred


if __name__ == "__main__":
    cfg = ConfusionMatrixConfig(labels=[0, 1])

    scenarios = [
        ("overall", "Overall"),
        ("undistorted", "Undistorted"),
        ("distorted_combined", "Distorted Combined"),
        *[(f"distorted_type:{dtype}", f"Distorted {dtype.capitalize()}") for dtype in DISTORTION_TYPES]
    ]

    # Run overall
    bench = StableSignatureWatermarkBenchmark(subset="overall", config=cfg).run()
    print("\n===== Overall =====")
    print("Confusion Matrix:\n", bench.compute())
    print("Accuracy:", bench.accuracy())
    print(bench.report())
    fig, ax = bench.plot(title=f"Overall - {bench.watermark_detector.__class__.__name__}")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    plt.tight_layout()
    plt.show()

    # Run for undistorted only
    # bench = StableSignatureWatermarkBenchmark(subset="undistorted", config=cfg).run()
    # print("\n===== Undistorted =====")
    # print("Confusion Matrix:\n", bench.compute())
    # print("Accuracy:", bench.accuracy())
    # print(bench.report())
    # fig, ax = bench.plot(title=f"Undistorted - {bench.watermark_detector.__class__.__name__}")
    # ax.set_xlabel("Predicted")
    # ax.set_ylabel("True")
    # plt.tight_layout()
    # plt.show()

    # # Run for blurred only
    # bench = StableSignatureWatermarkBenchmark(subset="distorted_type:blurred", config=cfg).run()
    # print("\n===== Distorted Blurred =====")
    # print("Confusion Matrix:\n", bench.compute())
    # print("Accuracy:", bench.accuracy())
    # print(bench.report())
    # fig, ax = bench.plot(title=f"Distorted Blurred - {bench.watermark_detector.__class__.__name__}")
    # ax.set_xlabel("Predicted")
    # ax.set_ylabel("True")
    # plt.tight_layout()
    # plt.show()

    # Run for cropped only
    # bench = StableSignatureWatermarkBenchmark(subset="distorted_type:cropped", config=cfg).run()
    # print("\n===== Distorted Cropped =====")
    # print("Confusion Matrix:\n", bench.compute())
    # print("Accuracy:", bench.accuracy())
    # print(bench.report())
    # fig, ax = bench.plot(title=f"Distorted Cropped - {bench.watermark_detector.__class__.__name__}")
    # ax.set_xlabel("Predicted")
    # ax.set_ylabel("True")
    # plt.tight_layout()
    # plt.show()

    # Run for scaled only
    # bench = StableSignatureWatermarkBenchmark(subset="distorted_type:scaled", config=cfg).run()
    # print("\n===== Distorted Scaled =====")
    # print("Confusion Matrix:\n", bench.compute())
    # print("Accuracy:", bench.accuracy())
    # print(bench.report())
    # fig, ax = bench.plot(title=f"Distorted Scaled - {bench.watermark_detector.__class__.__name__}")
    # ax.set_xlabel("Predicted")
    # ax.set_ylabel("True")
    # plt.tight_layout()
    # plt.show()

    # Run for compressed only
    # bench = StableSignatureWatermarkBenchmark(subset="distorted_type:compressed", config=cfg).run()
    # print("\n===== Distorted Compressed =====")
    # print("Confusion Matrix:\n", bench.compute())
    # print("Accuracy:", bench.accuracy())
    # print(bench.report())
    # fig, ax = bench.plot(title=f"Distorted Compressed - {bench.watermark_detector.__class__.__name__}")
    # ax.set_xlabel("Predicted")
    # ax.set_ylabel("True")
    # plt.tight_layout()
    # plt.show()

    # Run for distorted scenarios only
    # scenarios = [
    #    ("distorted_type:blurred", "Distorted Blurred"),
    #   ("distorted_type:cropped", "Distorted Cropped"),
    #   ("distorted_type:scaled", "Distorted Scaled"),
    #   ("distorted_type:compressed", "Distorted Compressed"),
    # ]
    # Uncomment the following lines to run all scenarios
    # for key, title in scenarios:
    #     bench = StableSignatureWatermarkBenchmark(subset=key, config=cfg).run()
    #     print(f"\n===== {title} =====")
    #    print("Confusion Matrix:\n", bench.compute())
    #   print("Accuracy:", bench.accuracy())
    #   print(bench.report())    

    # for key, title in scenarios:
    #     bench = StableSignatureWatermarkBenchmark(subset=key, config=cfg).run()
    #     print(f"\n===== {title} =====")
    #     print("Confusion Matrix:\n", bench.compute())
    #     print("Accuracy:", bench.accuracy())
    #     print(bench.report())

    #     fig, ax = bench.plot(title=f"{title} - {bench.watermark_detector.__class__.__name__}")
    #     ax.set_xlabel("Predicted")
    #     ax.set_ylabel("True")
    #     plt.tight_layout()
    #     plt.show()