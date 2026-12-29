# sw/: Training, Quantization, Golden Models, and Test Vectors

Phase 1 software pipeline for `snn-vs-ann-fpga` (covering Issues **#6–#11**), aligned with [`docs/spec.md`](../docs/spec.md), [`docs/assumptions.md`](../docs/assumptions.md), and [`config/network.json`](../config/network.json).

---

## Setup

Python 3.10–3.12 recommended (also verified on Python 3.13.7 on Windows).

```bash
cd sw
python -m venv .venv
source .venv/bin/activate        # Windows (Git Bash): source .venv/Scripts/activate
                                 # Windows (PowerShell): .venv\Scripts\Activate.ps1
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

Drop `--extra-index-url` for CUDA builds of PyTorch.

---

## Datasets

```bash
python -m scripts.download_data                # MNIST (~60 MB) + N-MNIST (~1 GB)
python -m scripts.download_data --only mnist   # just MNIST
python -m scripts.download_data --only nmnist  # just N-MNIST
```

Data lands in `sw/data/` (git-ignored). Set `SNN_DATA_DIR` or pass `--data-dir` to override.


## How to Use It

### 1. Run Tests
```bash
cd sw
pytest
```
Tests marked `data` (`tests/test_download_data.py`, `test_datasets.py`, `test_ann.py`, `test_snn.py`) automatically run against `sw/data/` when MNIST/N-MNIST are downloaded and skip cleanly in CI otherwise.

### 2. Train, Evaluate, and Export Models
```bash
# Train ANN (QAT enabled by default) on MNIST and export weights + (M, S)
python -m ann.train --epochs 10 --export

# Train SNN on MNIST (LFSR rate-coded) and export weights + thresholds
python -m snn.train --dataset mnist --epochs 10 --export

# Train & evaluate SNN on N-MNIST (without overwriting MNIST export files)
python -m snn.train --dataset nmnist --epochs 10
```

### 3. Generate RTL Test Vectors
```bash
# Small 16-8-4 (T=4) CI vectors -> hw/src/test/resources/vectors/{ann,snn}_tiny.json
python -m scripts.gen_vectors --tiny

# Full 784-128-10 (T=25) MNIST vectors -> sw/data/vectors/ (git-ignored)
python -m scripts.gen_vectors --mnist --num 20
```

---

## Where Outputs, Exports & Results Are Found

| Output | Location | Notes |
|---|---|---|
| **Exported weights** | `weights/ann_l*_b*.hex`, `weights/snn_l*_b*.hex` | Two's-complement `int8` hex files written by `--export`. |
| **Exported scales & thresholds** | [`config/network.json`](../config/network.json) (`export.ann`, `export.snn`) | `weight_scale`, `requant_m`, `requant_s` (ANN) and `threshold` (SNN). |
| **Tiny CI test vectors** | [`hw/src/test/resources/vectors/`](../hw/src/test/resources/vectors/) | `ann_tiny.json` and `snn_tiny.json` (`16-8-4`, `T=4`, committed for CI). |
| **Full MNIST test vectors** | `sw/data/vectors/` | `ann_mnist.json` and `snn_mnist.json` (`784-128-10`, git-ignored under `sw/data/`). |
| **Evaluation results** | Printed to console by `ann.train` / `snn.train` | Float vs. quantized/golden accuracy (`10,000` test samples):<br>• ANN MNIST (QAT 8-bit): `97.65%` float \| `97.67%` golden<br>• SNN MNIST (`T=25`): `97.46%` float \| `97.37%` golden<br>• SNN N-MNIST (`T=25`): `94.11%` float \| `93.96%` golden |
