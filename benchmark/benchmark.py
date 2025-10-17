import argparse

from .stable_signature_benchmark import StableSignatureWatermarkBenchmark
from .invis_watermark_benchmark import InvisibleWatermarkBenchmark
from .videoseal_benchmark import VideoSealWatermarkBenchmark
from .synthid_benchmark import SynthIdWatermarkBenchmark
from benchmark.base_benchmark import ConfusionMatrixConfig
from benchmark.base_benchmark import BaseConfusionMatrixBenchmark

from pathlib import Path
from typing import List, Tuple
from tqdm.auto import tqdm

import matplotlib.pyplot as plt

def benchmark(argv=None):
    cfg = ConfusionMatrixConfig(labels=[0, 1])
    parser = argparse.ArgumentParser(description="Run watermark detection benchmarks.")

    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("out"),
        help="Directory to save benchmark results.",
    )

    parser.add_argument(
        "--model",
        type=str,
        default="invisible_watermark",
        choices=["invisible_watermark", "stable_signature", "videoseal", "synthid"],
        help="Watermark model to benchmark. Options: invisible_watermark, stable_signature, videoseal, synthid.",
    )

    parser.add_argument(
        "--scenario",
        type=str,
        default="undistorted",
        choices=BaseConfusionMatrixBenchmark.scenario_keys(),
        help="Scenario to run. Options: {}"
             .format(", ".join(BaseConfusionMatrixBenchmark.scenario_keys())),
    )

    args = parser.parse_args(argv)

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    model = args.model

    model_map = {
        "invisible_watermark": InvisibleWatermarkBenchmark,
        "stable_signature": StableSignatureWatermarkBenchmark,
        "videoseal": VideoSealWatermarkBenchmark,
        "synthid": SynthIdWatermarkBenchmark,
    }

    tasks: List[Tuple[str, object, str, str]] = []
    if model in model_map:
        BenchClass = model_map[model]
        tasks.append((model, BenchClass, args.scenario, BenchClass.SCENARIOS.get(args.scenario, args.scenario)))
    else:
        print(f"Unknown model: {model}")
        return
    
    failures = []
    with tqdm(total=len(tasks), desc="Benchmarks", unit="job") as pbar:
        for slug, BenchClass, subset_key, title in tasks:
            try:
                bench = BenchClass(subset=subset_key, config=cfg)
                bench.use_tqdm = True

                bench.run()

                cm = bench.compute()
                acc = bench.accuracy()
                rep = bench.report()

                print(f"\n===== {title} =====")
                print("Confusion Matrix:\n", cm)
                print("Accuracy:", acc)
                print(rep)

                base_name = f"{slug}_{subset_key.replace(':', '_')}"
                report_path = out_dir / f"{base_name}.txt"
                with report_path.open("w", encoding="utf-8") as f:
                    f.write(f"===== {BenchClass.__name__} Benchmark Results =====\n")
                    f.write(f"Subset: {bench.subset}\n")
                    f.write(f"Confusion Matrix:\n{cm}\n")
                    f.write(f"Accuracy: {acc}\n")
                    f.write(f"Report:\n{rep}\n")
                    f.write(f"Watermark Detector: {bench.watermark_detector.__class__.__name__}\n")

                fig, ax = bench.plot(title=f"{title} - {bench.watermark_detector.__class__.__name__}")
                fig_path = out_dir / f"{base_name}_confusion_matrix.png"
                fig.savefig(fig_path)
                plt.close(fig)

            except Exception as e:
                print(f"Benchmark failed for {slug} - {subset_key}: {e}")
                failures.append((slug, subset_key, str(e)))
            finally:
                pbar.update(1)

    if failures:
        print("\nSome scenarios failed:")
        for slug, subset_key, error in failures:
            print(f"- {slug} ({subset_key}): {error}")

if __name__ == "__main__":
    benchmark()