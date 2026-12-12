# CRAGSeg

**Cross-Modal Region Aggregation for Fire and Smoke Segmentation with Evidence-Guided Graphs**

CRAGSeg segments background, smoke, and fire in paired aerial RGB and infrared images. The graph connects corresponding regions and adds reciprocal cross-position neighbors. Image evidence and preliminary class predictions guide the aggregation of neighboring features before multiscale fusion and decoding.

## Installation

The reference experiments used Python 3.12, PyTorch 2.5.1 and torchvision 0.20.1 with CUDA 12.4. For that configuration, run the following commands in a Python environment from the repository root.

```bash
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
```

## Dataset

Download `CRAGSeg_FLAME2_data.zip` from [Baidu Netdisk](https://pan.baidu.com/s/1yDVbnnljm8W9ebgsmAxRhw?pwd=69wv) using the extraction code `69wv`. Extract the archive at the repository root. The archive contains the paired images, segmentation masks, and fixed split used in the experiments.

```text
data/
  FLAME2/images/                 # RGB, infrared, and ground-truth PNG files
  lists/egr_fs_grouped_20261113/  # Split lists and group assignments
  DATA_SOURCES.md
```

The split contains 566 training, 131 validation, and 205 test pairs. The exclusion list records 90 additional frame IDs used as buffers between splits. In the source masks, grayscale values 0, 125, and 255 denote background, smoke, and fire. The loader maps them to class IDs 0, 1, and 2. To store the data elsewhere, pass the enclosing `data` directory with `--data-dir`.

## Training and evaluation

Check the fixed dataset split and start a new three-seed experiment:

```bash
python main.py audit --data-dir data
python main.py all --data-dir data --device cuda
```

Each new default `all` or `train` invocation draws three distinct seeds before training and saves them in `runs/batch_<id>/seeds.json`. The program prints the exact batch path. Each seed trains independently on the same data split. Its checkpoint is selected by validation mIoU and evaluated on the held-out test set. A fresh draw can yield different scores.

The `all` command writes each seed's metrics to `seed_<seed>/test/summary.csv` within the batch and their equally weighted arithmetic means to `test_mean.csv`. The validation results follow the same convention. A metric undefined for any of the three seeds is left blank in the mean. The summary averages the three per-seed dataset metrics in their original units.

To repeat testing or resume the same batch, substitute the printed path for `runs/batch_<id>`:

```bash
python main.py test --data-dir data --device cuda --output-dir "runs/batch_<id>"
python main.py all --resume --data-dir data --device cuda --output-dir "runs/batch_<id>"
```

To replay known seeds, pass them with `--seeds` and choose a separate output directory. For example, the following uses illustrative values:

```bash
python main.py all --data-dir data --device cuda --seeds 11 22 33 --output-dir runs/fixed_example
```

For comparison with a particular experiment, use its recorded seeds and configuration. Individual seeds can also be evaluated with `--seeds`. For checkpoints trained before randomized batches were introduced, use the original training configuration with `--config` when resuming.

The default input size is 256 × 256 and the effective batch size is 8. Training uses AdamW with an initial warmup and a cosine learning-rate schedule.

## Data attribution and licenses

The third-party data used with CRAGSeg retain their original licenses:

- **FLAME 2 RGB and infrared images:** Hopkins et al., IEEE DataPort, 2022; [dataset DOI](https://doi.org/10.21227/swyw-6j78). Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); the [complete license text](licenses/CC-BY-4.0.txt) is included in this repository.
- **Segmentation masks:** the RoboFireFuseNet annotation release by Fotiou, Mygdalis, and Pitas; [paper](https://doi.org/10.1016/j.patrec.2026.04.024) and [source repository](https://github.com/dimfot3/RoboFireFuseNet). The masks are covered by the [MIT License and upstream data notices](licenses/RoboFireFuseNet-MIT.txt), including `Copyright (c) 2026 Fotiou Dimitrios`.

See [Data licenses and attribution](DATA_LICENSES.md) for the original sources, license scope, processing details, and a pinned upstream license revision. The linked data archive also includes its own `DATA_SOURCES.md` attribution record. Keep the relevant notices with redistributed data and identify any modifications.

These licenses cover the third-party images and masks; they do not assign a license to the original CRAGSeg implementation.
