from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, Iterable, Optional, Sequence, Tuple, List
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from utils.benchmark_helper import (
    iter_media,
    infer_distortion_type,
    DISTORTION_TYPES,
    DISTORTION_TYPES_VID,
)

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

import numpy as np
import sys
import csv

@dataclass
class ConfusionMatrixConfig:
    """
    Configuration for confusion matrix benchmarking.

    - labels: optional fixed label order. If None, inferred from data union.
    - normalize: None, "true", "pred", or "all" (as in sklearn.metrics.confusion_matrix).
    - zero_division: passed to precision/recall/f-score computations.
    """
    labels: Optional[Sequence[Any]] = None
    normalize: Optional[str] = None  # 'true' | 'pred' | 'all' | None
    zero_division: int | float | str = 0


class BaseConfusionMatrixBenchmark(ABC):
    """
    Extensible base class to compute and work with a confusion matrix.

    Subclasses must implement prepare_data() to provide y_true and y_pred.
    Optionally override on_after_compute() to run custom post-processing.
    """
    SCENARIOS: dict[str, str] = {
        "overall": "Overall",
        "undistorted": "Undistorted",
        "distorted_combined": "Distorted Combined",
        **{f"distorted_type:{dtype}": f"Distorted {dtype.capitalize()}" for dtype in DISTORTION_TYPES},
    }

    def __init__(self, config: Optional[ConfusionMatrixConfig] = None, include_videos: bool = False, use_tqdm: bool = False) -> None:
        self.config = config or ConfusionMatrixConfig()
        self.y_true_: Optional[np.ndarray] = None
        self.y_pred_: Optional[np.ndarray] = None
        self._labels_: Optional[np.ndarray] = None
        self.cm_: Optional[np.ndarray] = None
        self.real_dir: Optional[Path] = None
        self.wm_dir: Optional[Path] = None
        self.include_videos: bool = include_videos
        self.use_tqdm: bool = use_tqdm

    @classmethod
    def scenarios(cls) -> List[Tuple[str, str]]:
        return list(cls.SCENARIOS.items())
    
    @classmethod
    def scenario_keys(cls) -> list[str]:
        return list(cls.SCENARIOS.keys())
    
    @classmethod
    def scenario_help(cls) -> str:
        return ", ".join(f"{k} ({v})" for k, v in cls.SCENARIOS.items())

    def _select_paths(self) -> Tuple[List[Path], List[Path]]:
        """
        Default implementation for selecting media paths (images/videos) based on the subset.
        Uses self.real_dir, self.wm_dir, and self.subset. Controlled by self.include_videos.
        Subclasses may override if necessary.
        """
        if self.real_dir is None or self.wm_dir is None:
            raise ValueError("real_dir and wm_dir must be set.")
        
        subset = self.subset.lower()
        valid_distortions = set(DISTORTION_TYPES) | set(DISTORTION_TYPES_VID)

        def select_for_dir(base: Path, want_undistorted: Optional[bool], dtype: Optional[str]) -> List[Path]:
            out: List[Path] = []
            for p in iter_media(base, include_videos=self.include_videos):
                d = infer_distortion_type(p.name)
                if want_undistorted is True and d is not None:
                    continue
                if want_undistorted is False and d is None:
                    continue
                if dtype is not None and d != dtype:
                    continue
                out.append(p)
            if not out:
                print(f"Warning: No media found in {base} with want_undistorted={want_undistorted} and dtype={dtype}")
            return out
        
        if subset == "overall":
            real = list(iter_media(self.real_dir, include_videos=self.include_videos))
            wm = list(iter_media(self.wm_dir, include_videos=self.include_videos))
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
            if dtype not in valid_distortions:
                raise ValueError(
                    f"Unknown distortion type: {dtype}. "
                    f"Valid types: {', '.join(sorted(valid_distortions))}"
                )
            real = select_for_dir(self.real_dir, False, dtype)
            wm = select_for_dir(self.wm_dir, False, dtype)
            return real, wm
        
        raise ValueError(
            f"Unknown subset: {subset}. Valid options are: overall, undistorted, "
            "distorted_combined, distorted_type:<type>"
        )

    def prepare_data(self) -> Tuple[Iterable[Any], Iterable[Any]]:
        """
        Default implementation that loops over the selected image dataset in parallel.
        It calls the watermark processor's detect_from_file to get the prediction,
        and saves the results to a CSV file.
        """
        y_true: List[int] = []
        y_pred: List[int] = []
        results = []

        real_paths, wm_paths = self._select_paths()

        def process_image(p: Path, true_label: int) -> tuple:
            try:
                pred = self.watermark_detector.detect_from_file(str(p))
            except Exception as e:
                pred = 0
            prediction = int(pred) if pred is not None else 0
            return (str(p), true_label, prediction)

        use_tqdm = bool(self.use_tqdm)
        tqdm_cls = None
        if use_tqdm:
            try:
                from tqdm.auto import tqdm as tqdm_cls
            except Exception:
                use_tqdm = False

        with ThreadPoolExecutor() as executor:
            real_futures = {executor.submit(process_image, p, 0): p for p in real_paths}
            wm_futures = {executor.submit(process_image, p, 1): p for p in wm_paths}

            # Real
            if use_tqdm:
                pbar_real = tqdm_cls(total=len(real_futures), desc="Real", unit="img")
            real_done = 0
            total_real = len(real_futures)
            for future in as_completed(real_futures):
                results.append(future.result())
                real_done += 1
                if use_tqdm:
                    pbar_real.update(1)
                else:
                    sys.stdout.write(f"\rProcessed {real_done}/{total_real} real images")
                    sys.stdout.flush()
            if use_tqdm:
                pbar_real.close()
            else:
                print()

            # Watermarked
            if use_tqdm:
                pbar_wm = tqdm_cls(total=len(wm_futures), desc="Watermarked", unit="img")
            wm_done = 0
            total_wm = len(wm_futures)
            for future in as_completed(wm_futures):
                results.append(future.result())
                wm_done += 1
                if use_tqdm:
                    pbar_wm.update(1)
                else:
                    sys.stdout.write(f"\rProcessed {wm_done}/{total_wm} watermarked images")
                    sys.stdout.flush()
            if use_tqdm:
                pbar_wm.close()
            else:
                print()

        for _, t, pred in results:
            y_true.append(t)
            y_pred.append(pred)

        if self.subset == "overall":
            csv_filename = f"labels_benchmark_overall_{self.watermark_detector.__class__.__name__}.csv"
        elif self.subset.startswith("distorted_type:"):
            csv_filename = f"labels_benchmark_{self.subset.split(':')[1]}_{self.watermark_detector.__class__.__name__}.csv"
        else:
            csv_filename = f"labels_benchmark_{self.subset}_{self.watermark_detector.__class__.__name__}.csv"
        with open(csv_filename, "w", newline="", encoding="utf-8") as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow(["image_path", "true_label", "predicted_label"])
            for path, true_label, predicted_label in results:
                writer.writerow([path, true_label, predicted_label])
        print(f"Results saved to {csv_filename}")

        print(f"Prepared {len(y_true)} samples: {len(real_paths)} real, {len(wm_paths)} watermarked")
        return y_true, y_pred
    
    def on_after_compute(self) -> None:
        """
        Hook called after confusion matrix is computed. Subclasses may override.
        """
        pass

    def run(self) -> "BaseConfusionMatrixBenchmark":
        """
        Execute the full pipeline: prepare data, compute confusion matrix, and run hooks.
        """
        y_true, y_pred = self.prepare_data()
        self.set_data(y_true, y_pred)
        self.compute()
        return self

    def set_data(self, y_true: Iterable[Any], y_pred: Iterable[Any]) -> None:
        yt = np.asarray(list(y_true))
        yp = np.asarray(list(y_pred))
        if yt.shape[0] != yp.shape[0]:
            raise ValueError(f"y_true and y_pred must have the same length, got {yt.shape[0]} and {yp.shape[0]}")
        self.y_true_ = yt
        self.y_pred_ = yp
        
        # Infer labels if not provided. Preserve insertion order from y_true then y_pred.
        if self.config.labels is None:
            seen = dict.fromkeys(np.concatenate([yt, yp]).tolist())
            self._labels_ = np.array(list(seen.keys()), dtype=object)
        else:
            self._labels_ = np.array(list(self.config.labels), dtype=object)
        self.cm_ = None  # reset

    def compute(self) -> np.ndarray:
        """
        Compute and cache the confusion matrix. Returns the matrix.
        """
        self._ensure_data()
        self.cm_ = confusion_matrix(
            self.y_true_,
            self.y_pred_,
            labels=self._labels_.tolist(),
            normalize=self.config.normalize,
        )
        self.on_after_compute()
        return self.cm_

    def accuracy(self) -> float:
        self._ensure_data()
        return float(accuracy_score(self.y_true_, self.y_pred_))

    def prf(
        self,
        average: Optional[str] = None,
        labels: Optional[Sequence[Any]] = None,
    ) -> Dict[str, Any]:
        """
        Precision/Recall/F1 and support. If average is None, returns per-class arrays.
        """
        self._ensure_data()
        lbls = list(labels) if labels is not None else self._labels_.tolist()
        p, r, f1, s = precision_recall_fscore_support(
            self.y_true_,
            self.y_pred_,
            labels=lbls,
            average=average,
            zero_division=self.config.zero_division,
        )
        if average is None:
            return {"labels": lbls, "precision": p, "recall": r, "f1": f1, "support": s}
        return {"average": average, "precision": float(p), "recall": float(r), "f1": float(f1), "support": int(s)}

    def report(self, digits: int = 4) -> Dict[str, Any]:
        """
        Classification report as a dict, aligned with sklearn's output_dict=True.
        """
        self._ensure_data()
        return classification_report(
            self.y_true_,
            self.y_pred_,
            labels=self._labels_.tolist(),
            target_names=[str(l) for l in self._labels_],
            zero_division=self.config.zero_division,
            output_dict=False,
            digits=digits,
        )

    @property
    def labels(self) -> np.ndarray:
        if self._labels_ is None:
            return np.array([], dtype=object)
        return self._labels_

    def to_dataframe(self):
        """
        Return the confusion matrix as a pandas DataFrame for convenience.
        """
        self._ensure_computed()
        try:
            import pandas as pd 
        except Exception as exc:
            raise ImportError("pandas is required for to_dataframe()") from exc
        return pd.DataFrame(self.cm_, index=self.labels, columns=self.labels)

    def plot(
        self,
        cmap: str = "Blues",
        values_fmt: Optional[str] = None,
        title: Optional[str] = None,
        ax=None,
        colorbar: bool = True,
        rotate_xticks: int = 45,
        fontsize: int = 10,
    ):
        """
        Plot the confusion matrix using matplotlib. Returns (fig, ax).
        """
        self._ensure_computed()
        try:
            import matplotlib.pyplot as plt
        except Exception as exc:
            raise ImportError("matplotlib is required for plot()") from exc

        fig, ax = (None, ax)
        if ax is None:
            fig, ax = plt.subplots(figsize=(6, 5))

        im = ax.imshow(self.cm_, interpolation="nearest", cmap=cmap)
        if colorbar:
            ax.figure.colorbar(im, ax=ax)

        ax.set(
            xticks=np.arange(len(self.labels)),
            yticks=np.arange(len(self.labels)),
            xticklabels=[str(l) for l in self.labels],
            yticklabels=[str(l) for l in self.labels],
            ylabel="True label",
            xlabel="Predicted label",
        )
        if title:
            ax.set_title(title)

        if values_fmt is None:
            values_fmt = ".2f" if self.config.normalize else "d"
        for i in range(self.cm_.shape[0]):
            for j in range(self.cm_.shape[1]):
                ax.text(
                    j,
                    i,
                    format(self.cm_[i, j], values_fmt),
                    ha="center",
                    va="center",
                    color="black",
                    fontsize=fontsize,
                )

        plt.setp(ax.get_xticklabels(), rotation=rotate_xticks, ha="right", rotation_mode="anchor")
        ax.set_ylim(self.cm_.shape[0] - 0.5, -0.5)
        return (fig, ax)

    def _ensure_data(self) -> None:
        if self.y_true_ is None or self.y_pred_ is None or self._labels_ is None:
            raise RuntimeError("Data not set. Call set_data(...) or run().")

    def _ensure_computed(self) -> None:
        if self.cm_ is None:
            raise RuntimeError("Confusion matrix not computed. Call compute() or run().")