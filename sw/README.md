# sw/: training, quantization and golden models

## Setup

Python 3.10–3.12 recommended.

```bash
cd sw
python -m venv .venv
source .venv/bin/activate        # Windows (Git Bash): source .venv/Scripts/activate
                                 # Windows (PowerShell): .venv\Scripts\Activate.ps1
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

Drop the `--extra-index-url` part if you want CUDA builds of torch.

## Datasets

```bash
python -m scripts.download_data                # MNIST (~60 MB) + N-MNIST (~1 GB)
python -m scripts.download_data --only mnist   # just MNIST
```

Data goes to `sw/data/` (git-ignored). Set `SNN_DATA_DIR` or pass
`--data-dir` to put it somewhere else.

## Tests

```bash
pytest
```

CI runs the same tests on every push. Tests marked `data` are skipped when the
datasets aren't downloaded.

## Layout

| Folder     | Contents                                   |
|------------|--------------------------------------------|
| `common/`  | Shared helpers (paths, fixed-point)  |
| `ann/`     | ANN training and quantization              |
| `snn/`     | SNN training (snnTorch)                    |
| `scripts/` | Command-line entry points                  |
| `tests/`   | pytest tests                               |
