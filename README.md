# Frozen-Semantic-Atlas

Minimal research repository for the thesis framework on explainable log anomaly detection with a frozen semantic atlas, three-channel spatio-temporal rasterization, and lightweight CNN-based detection.

## What is included
- `train.py`: train the main model with chronological validation
- `eval.py`: evaluate a trained checkpoint
- `run_ablations.py`: run the controlled ablation experiments
- `generate_thesis_eval.py`: generate thesis-aligned summary metrics
- `generate_explainability.py`: produce Grad-CAM explainability outputs
- `generate_paper_figures.py`: regenerate thesis and paper figures
- `frozen_semantic_atlas/`: core implementation package
- `results/`: selected thesis-facing result artifacts
- `tests/`: lightweight regression and smoke tests

## Installation
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

## Main commands
```bash
python train.py
python eval.py
python run_ablations.py
python generate_thesis_eval.py
python generate_explainability.py
python generate_paper_figures.py
```

## Data note
Large datasets, tensor artifacts, and model checkpoints are intentionally excluded from this repository. Add your dataset preparation instructions separately or place download details in the repository description/wiki.
