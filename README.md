# ecog_stability_r1

**ECoG Modeling Experiments: Architecture Exploration and Representation Learning (R1)**

## Overview

This repository explores novel neural network architectures for ECoG-based speech decoding, building on the foundation established in `ecog_stability`. Focus areas include VQVAE-based representation learning, advanced architectures, and systematic marginal effects analysis.

## Relationship to ecog_stability

- **Data dependency**: Uses processed ECoG data from `ecog_stability` ETL pipeline
- **Code base**: Self-contained migration of essential modeling infrastructure
- **Philosophy**: Backwards compatible via duplication; can be shared as standalone repo

## MVP Goal

Reproduce ventral electrode experimental results from ecog_stability:
- ✅ exp0: HGLP (High Gamma Log Power) VAD - Target F1 ~87%
- ✅ exp1: HG-C (High Gamma Correlation) VAD - Target F1 ~88%  
- ✅ exp2: HG-PC (High Gamma Partial Correlation) VAD - Target F1 ~89%
- ✅ Marginal effects analysis for all three feature types

## Project Structure

```
ecog_stability_r1/
├── src/
│   ├── models/
│   │   ├── exp0/          # HGLP experiments
│   │   ├── exp1/          # HG-C experiments
│   │   ├── exp2/          # HG-PC experiments
│   │   └── shared/        # Shared utilities
│   ├── utils/             # General utilities
│   ├── data/              # Data loading
│   ├── workflow/          # Numbered workflow scripts
│   └── visualization/     # Visualization tools
├── config/                # Configuration files
├── models/                # Trained models (OneDrive synced, not in git)
├── data/                  # Data directory (points to ecog_stability data)
├── notebooks/             # Jupyter notebooks
├── reports/               # Results and reports (OneDrive synced)
└── tests/                 # Unit and integration tests
```

## Setup

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # or venv\Scripts\activate on Windows

# Install dependencies
pip install -r requirements.txt

# Install package in development mode
pip install -e .
```

## Data Access

This repo (`ecog_stability_r1`) uses data from the sibling `ecog_stability` repository:

```
# Mac structure:
/Users/kag/Development/Projects/
├── ecog_stability/          # Data repo (sibling)
│   └── data/processed/angrick_hglp/trial_data/
└── ecog_stability_r1/       # Code repo (this one)

# AWS structure:
/home/ubuntu/
├── ecog_stability/          # Data repo (sibling)
│   └── data/processed/angrick_hglp/trial_data/
└── ecog_stability_r1/       # Code repo (this one)
```

Scripts auto-detect paths using `get_data_root()`:
```python
from src.utils.paths import get_project_root, get_data_root

base_dir = get_project_root()  # ecog_stability_r1 (auto-detected)
data_dir = get_data_root()     # ecog_stability/data (sibling, auto-detected)
```

## Workflow Scripts

### Baseline VAD Experiments
- `src/workflow/03-kag-vad-model-exp0-ventral.py` - HGLP ventral electrodes
- `src/workflow/03-kag-vad-model-exp1-ventral.py` - HG-C ventral electrodes
- `src/workflow/03-kag-vad-model-exp2-ventral-pcorr.py` - HG-PC ventral electrodes

### Marginal Effects Analysis
- `src/workflow/04-kag-vad-marginal-effects-exp0-ventral.py`
- `src/workflow/04-kag-vad-marginal-effects-exp1-ventral.py`
- `src/workflow/04-kag-vad-marginal-effects-exp2-ventral-pcorr.py`

## Future Directions

- VQVAE integration for learned representations
- Transformer architectures
- Multi-task learning (VAD + classification)
- Architecture search and optimization

## License

MIT

## Author

kag


