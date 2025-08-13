from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, Iterable, Optional, Sequence, Tuple

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
import numpy as np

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

    def __init__(self, config: Optional[ConfusionMatrixConfig] = None) -> None:
        self.config = config or ConfusionMatrixConfig()
        self.y_true_: Optional[np.ndarray] = None
        self.y_pred_: Optional[np.ndarray] = None
        self._labels_: Optional[np.ndarray] = None
        self.cm_: Optional[np.ndarray] = None

    @abstractmethod
    def prepare_data(self) -> Tuple[Iterable[Any], Iterable[Any]]:
        """
        Return (y_true, y_pred). Implement this in subclasses to fetch/compute predictions.
        """
        raise NotImplementedError
    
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
        average: Optional[str] = None,  # None|'micro'|'macro'|'weighted'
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
            import pandas as pd  # lazy import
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