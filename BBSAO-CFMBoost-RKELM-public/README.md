# BBSAO-CFMBoost-RKELM: Public Reproducible Core Code

This repository provides a **public, review-oriented implementation** of the main algorithmic workflow described in the manuscript:

> Adaptive Multi-Level Ensemble Intelligent Framework for Rapid Seismic Damage-State Classification of Mega-Sub Controlled Structural Systems under Data-Scarce Conditions.

The released code is intended to help reviewers and researchers inspect and reproduce the core mechanism of the proposed framework. It does **not** include confidential finite-element models, raw structural response files, proprietary data-processing scripts, or the full experimental dataset.

## Implemented Mechanisms

The public version keeps the following algorithmic components:

1. **RKELM base classifier**  
   Regularized Kernel Extreme Learning Machine constructs a nonlinear classification boundary using an RBF kernel and a regularization coefficient.

2. **BBSAO parameter optimization**  
   Bidirectional Beetle Swarm Adaptive Optimization searches the RKELM kernel parameter and regularization coefficient through bidirectional subpopulation cooperative search and adaptive step-size adjustment.

3. **CFMBoost ensemble learning**  
   Confusion-focused multi-class boosting updates sample weights according to class-confidence vectors and a pseudo-loss function, allowing subsequent RKELM base learners to focus on easily confused samples.

## Repository Structure

```text
BBSAO-CFMBoost-RKELM-public/
├── data/
│   └── README.md
├── examples/
│   └── run_public_demo.py
├── src/
│   └── bbsao_cfmboost_rkelm/
│       ├── __init__.py
│       ├── bbsao.py
│       ├── cfmboost.py
│       ├── data_utils.py
│       ├── kernels.py
│       ├── metrics.py
│       └── rkelm.py
├── tests/
│   └── test_smoke.py
├── .gitignore
├── LICENSE
├── pyproject.toml
└── requirements.txt
```

## Installation

```bash
git clone <your-repository-url>
cd BBSAO-CFMBoost-RKELM-public
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/Mac:
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

## Quick Start: Synthetic Public Demo

The default demo uses a synthetic 42-feature, 5-class dataset. This is only for code verification and does not represent the confidential MSCSS/MFS dataset.

```bash
python examples/run_public_demo.py
```

Demo-scale settings are intentionally small for fast execution. To increase the search budget:

```bash
python examples/run_public_demo.py --n-estimators 5 --bbsao-pop-size 10 --bbsao-max-iter 8
```

## Use Your Own Dataset

Place a CSV/XLSX file in `data/` and ensure that all feature columns are numerical. The label column can be named `label` or specified by `--label-col`.

```bash
python examples/run_public_demo.py --data data/your_dataset.csv --label-col label
```

## Reproducibility Notes

- Random seeds are exposed through `--seed`.
- No absolute local path is hard-coded.
- No personal or institution-specific directory is included.
- The original confidential dataset and full batch experiment scripts are not released at this stage.
- The public implementation focuses on algorithmic transparency rather than reproducing every numerical value in the manuscript.

## Citation / Use Statement

If this repository is used for review, please note that it is a **partial public implementation** released for reproducibility verification. The complete experimental scripts and non-confidential supplementary materials may be further organized after manuscript acceptance, subject to data-sharing restrictions.
