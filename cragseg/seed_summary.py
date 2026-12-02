"""Equal-weight averages of split-level metrics from three independent runs."""
import math
from pathlib import Path
from statistics import fmean

from .io import write_csv
from .metrics import NAMES


METRIC_FIELDS = (
    "loss", "miou", "foreground_miou", "macro_recall", "macro_f1", "pixel_accuracy",
    *(f"{name}_{metric}" for name in NAMES for metric in ("iou", "f1", "precision", "recall")),
    "boundary_precision", "boundary_recall", "boundary_f1",
    "small_fire_recall_le4", "small_fire_recall_5to16", "small_fire_recall_le16",
    "pure_bg_fg_rate", "pure_bg_fire_rate",
)


def write_three_seed_mean(output_dir, split, seeds, summaries) -> None:
    """Write a mean only after all three seeds have evaluated the same split."""
    if len(seeds) != 3 or len(set(seeds)) != 3:
        raise ValueError("The three-seed mean requires exactly three distinct seeds.")
    if len(summaries) != 3 or {row.get("seed") for row in summaries} != set(seeds):
        raise ValueError("Expected one completed evaluation for each of the three seeds.")
    if any(row.get("split") != split for row in summaries):
        raise ValueError(f"Cannot mix evaluation splits when averaging {split}.")

    sample_counts = {row.get("samples") for row in summaries}
    if len(sample_counts) != 1:
        raise ValueError("All three seeds must evaluate the same number of samples.")
    sample_count = sample_counts.pop()
    if not isinstance(sample_count, int) or sample_count <= 0:
        raise ValueError("Each evaluation must report a positive sample count.")

    result = {"num_seeds": len(seeds), "samples_per_seed": sample_count}
    for index, seed in enumerate(seeds, start=1):
        result[f"seed_{index}"] = seed
    for name in METRIC_FIELDS:
        if any(name not in row for row in summaries):
            raise ValueError(f"Missing metric {name} in a {split} evaluation.")
        values = [row[name] for row in summaries]
        # An undefined seed-level value makes the three-seed mean undefined.
        if all(value is not None and math.isfinite(value) for value in values):
            result[name] = fmean(values)
        else:
            result[name] = None

    write_csv(Path(output_dir) / f"{split}_mean.csv", [result])
