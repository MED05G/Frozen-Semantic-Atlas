# Frozen-Semantic-Atlas

<p align="center">
  Lightweight, explainable log anomaly detection built around a frozen semantic atlas,
  three-channel spatio-temporal rasterization, and a compact CNN that stays practical on CPU.
</p>

<p align="center">
  <img src="figures/thesis/fig03_three_channel_rasterization.png" alt="Three-channel rasterization overview" width="92%">
</p>

## Why this repository exists

This repository packages the core implementation behind the thesis framework for explainable
log anomaly detection. The central idea is simple:

- parse raw logs into stable templates
- place those templates in a frozen 2-D semantic atlas
- rasterize each causal log window into three channels: **structure**, **rhythm**, and **meaning**
- score the grid with a lightweight CNN
- reverse-map Grad-CAM activations back to analyst-facing log evidence

The result is a pipeline that aims to stay both operationally light and visually interpretable.

## Visual overview

<table>
  <tr>
    <td align="center" width="50%">
      <img src="figures/thesis/fig12_log_parsing_process.png" alt="Drain log parsing process" width="100%">
      <br>
      <sub><b>Drain parsing</b>: raw log lines are converted into reusable templates.</sub>
    </td>
    <td align="center" width="50%">
      <img src="figures/thesis/fig03_three_channel_rasterization.png" alt="Three-channel semantic grid" width="100%">
      <br>
      <sub><b>Three-channel grid</b>: each window becomes a structure-rhythm-meaning tensor.</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="figures/thesis/visual_evidence.png" alt="Grad-CAM evidence localization" width="100%">
      <br>
      <sub><b>Reverse-mapped evidence</b>: Grad-CAM highlights are translated back into concrete templates.</sub>
    </td>
    <td align="center" width="50%">
      <img src="figures/thesis/efficiency_frontier.png" alt="Efficiency frontier" width="100%">
      <br>
      <sub><b>Efficiency context</b>: the final no-gate CNN was positioned as a lightweight operating point.</sub>
    </td>
  </tr>
</table>

## Reported thesis numbers

These are the canonical values shipped in the repository result artifacts.

| Category | Value |
| --- | --- |
| HDFS test AUROC | `0.9608` |
| HDFS test AUPRC | `0.7734` |
| Operational threshold | `tau = 0.90` |
| F1 / Precision / Recall | `0.8018 / 0.8939 / 0.7269` |
| CPU latency | `0.4514 ms/sample` |
| Trainable parameters | `23,873` |
| Explainability Precision@3 / @5 / @10 | `0.720 / 0.703 / 0.713` |

## Repository layout

```text
Frozen-Semantic-Atlas/
├── train.py
├── eval.py
├── run_ablations.py
├── generate_thesis_eval.py
├── generate_explainability.py
├── generate_paper_figures.py
├── frozen_semantic_atlas/
│   ├── semantic_atlas.py
│   ├── log_parser.py
│   ├── rasterizer.py
│   ├── model.py
│   ├── xai.py
│   ├── pipeline.py
│   ├── data_loader.py
│   ├── data_engine.py
│   ├── metrics.py
│   └── experiment.py
├── results/
├── tests/
└── figures/thesis/
```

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

## What each script does

- `train.py` trains the main lightweight detector with chronological validation.
- `eval.py` evaluates a trained checkpoint and reports core operating metrics.
- `run_ablations.py` reproduces the channel and fusion ablation study.
- `generate_thesis_eval.py` consolidates the thesis-facing evaluation outputs.
- `generate_explainability.py` produces Grad-CAM localization artifacts and template evidence.
- `generate_paper_figures.py` regenerates the figure set used in the thesis and paper materials.

## Key result artifacts

- `results/reconciled_eval_tau090.json`: canonical threshold-independent and operational metrics
- `results/explainability_results.json`: Grad-CAM localization and reverse-mapped evidence audit
- `results/stability_results.json`: atlas stability and chronological drift summaries
- `results/baseline_mlp.json`: statistical baseline summary
- `results/baseline_knn.json`: kNN baseline summary

## Data note

Large datasets, tensor caches, and heavyweight checkpoints are intentionally excluded from the
repository. The codebase is structured for reproducibility, but dataset acquisition and local
artifact preparation should be handled separately.
