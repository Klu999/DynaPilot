# Getting Started

## Installation

```bash
git clone https://github.com/Klu999/DynaPilot_github_release.git DynaPilot
cd DynaPilot
bash scripts/setup_env.sh
source .venv/bin/activate
```

For NVIDIA GPU use, run `TORCH_FLAVOR=cu121 bash scripts/setup_env.sh` in place of the default setup command. Other wheel options are listed in `scripts/setup_env.sh`.

## Data inputs

Obtain nuScenes images and annotations under the dataset terms. Input metadata contains image sequences, route commands, camera calibration and trajectory targets.

## Evaluation and visualization

```bash
python evaluate.py --checkpoint /path/to/model \
  --data-root /path/to/nuscenes --split /path/to/evaluation.json \
  --device cuda --batch-size 8 --workers 2 --output outputs/evaluation
python visualize.py --checkpoint /path/to/model \
  --data-root /path/to/nuscenes --split /path/to/evaluation.json \
  --device cuda --max-samples 20 --output outputs/visualization
```

## Training

```bash
python train_core.py --help
```

## Software checks

```bash
python -m unittest discover -s tests -v
python tools/smoke_test.py --skip-selector --output outputs/smoke
```

## Local page preview

```bash
python -m http.server 8000 --directory docs
```

Open `http://localhost:8000`.
