"""Resolve the seeds for a new experiment, checkpoint evaluation, or resumed training."""
import json
import tempfile
from pathlib import Path
from random import SystemRandom


def _checked_seeds(values, source):
    if not isinstance(values, (list, tuple)) or not values:
        raise ValueError(f"{source} must contain at least one integer seed.")
    if any(type(seed) is not int or not 0 <= seed < 2**32 for seed in values):
        raise ValueError(f"{source} must contain integers between 0 and {2**32 - 1}.")
    if len(set(values)) != len(values):
        raise ValueError(f"{source} contains duplicate seeds.")
    return list(values)


def resolve_seed_run(phase, output_dir, explicit_seeds, resume, config):
    """Return the output directory and the original seed order for this invocation."""
    output_dir = Path(output_dir)
    manifest = output_dir / "seeds.json"
    fresh_training = phase in ("train", "all") and not resume
    if manifest.is_file():
        if fresh_training:
            raise ValueError(f"{output_dir} already contains a recorded experiment. "
                             "Pass --resume to continue it or choose a new output directory.")
        try:
            recorded = json.loads(manifest.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ValueError(f"Cannot read the seed manifest {manifest}: {exc}") from exc
        if not isinstance(recorded, dict):
            raise ValueError(f"Invalid seed manifest {manifest}: expected an object with a seeds list.")
        saved = _checked_seeds(recorded.get("seeds"), str(manifest))
        if explicit_seeds is None:
            return output_dir, saved
        requested = _checked_seeds(explicit_seeds, "--seeds")
        if len(requested) == 1 and requested[0] in saved:
            return output_dir, requested
        if set(requested) != set(saved):
            raise ValueError(f"Use one recorded seed or the complete set from {manifest}: {saved}.")
        return output_dir, saved

    if explicit_seeds is not None:
        return output_dir, _checked_seeds(explicit_seeds, "--seeds")
    if "num_seeds" not in config and config.get("seeds"):
        return output_dir, _checked_seeds(config["seeds"], "config seeds")
    if not fresh_training:
        raise ValueError(f"No seeds.json found in {output_dir}. Point --output-dir at the "
                         "previous batch directory, or pass --seeds for an explicit fixed-seed run.")

    count = config.get("num_seeds", 3)
    if type(count) is not int or not 1 <= count <= 2**31:
        raise ValueError("num_seeds must be a positive integer no larger than 2**31.")
    seeds = SystemRandom().sample(range(2**31), count)
    output_dir.mkdir(parents=True, exist_ok=True)
    batch_dir = Path(tempfile.mkdtemp(prefix="batch_", dir=output_dir))
    temporary = batch_dir / "seeds.json.tmp"
    temporary.write_text(json.dumps({"seeds": seeds}, indent=2) + "\n", encoding="utf-8")
    temporary.replace(batch_dir / "seeds.json")
    return batch_dir, seeds
