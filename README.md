# TransGP: A Hybrid Framework for Antigen-Antibody Interaction

## Overview

This repository contains the implementation of TransGP, a novel hybrid framework combining Transformer-based sequence modeling with Gaussian Processes (GP) for high-affinity classification of antigen-antibody interactions. The main script `TransGP.py` is used to train the model.

## Requirements

Before running the TransGP model, ensure you have the following dependencies installed:

- Python 3.8 or later
- ESM (Evolutionary Scale Modeling)
- Antiberty
- IgFold
- Other common Python packages such as numpy, pandas, scipy, etc.

### Installation

```bash
git clone https://github.com/yourusername/TransGP.git
cd TransGP

python -m venv transgp-env
source transgp-env/bin/activate  # On Windows use `transgp-env\Scripts\activate

To train the model with default settings：
python TransGP.py
