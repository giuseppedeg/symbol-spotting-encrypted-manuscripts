# Unsupervised Domain Adaptation for Symbol Spotting in Historical Encrypted Manuscripts

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Paper](https://img.shields.io/badge/Paper-IWCP--ICDAR%20Workshop-blue)](<PAPER_LINK>)
[![Model](https://img.shields.io/badge/Model-HuggingFace-orange)](<HUGGINGFACE_LINK>)

Official implementation of the paper:

> **Unsupervised Domain Adaptation for Symbol Spotting in Historical Encrypted Manuscripts**  
> *[Authors]* —  IWCP: 4th International Workshop on Computational Paleography 2026

---

## Overview

We address the problem of **zero-shot symbol spotting** in historical encrypted  manuscripts: given a candidate alphabet specified only as a set of rendered font glyphs, determine whether and where its characters appear in an unseen handwritten document, without any labelled examples from the target script.

Our pipeline consists of three stages:

1. **Symbol extraction and rendering** — glyphs are extracted from manuscript pages via connected-component analysis; candidate alphabet symbols are rendered from Unicode fonts.
2. **Domain-adaptive representation learning** — a joint SimCLR+DANN encoder produces domain-invariant embeddings, combining supervised contrastive learning on labelled font glyphs with adversarial domain alignment.
3. **Embedding-space style adaptation** — at retrieval time, each font query is shifted towards the local style manifold of the target document, closing the residual domain gap without any re-training.

![Architecture](docs/imgs/architecture.png)

---


## Installation

```bash
git clone https://github.com/<your-username>/symbol-spotting-encrypted-manuscripts
cd symbol-spotting-encrypted-manuscripts
conda env create -f environment.yml
conda activate symbspotting
```

---

## Dataset

We evaluate on **14 pages from 7 encrypted manuscript collections**, all sourced from the [DECODE dataset](https://de-crypt.org/decrypt-web/RecordsList).

| Collection | Record ID | Image IDs |
|---|---|---|
| ASV | 19 | 112, 114 |
| Copiale | 2 | 55 (pp. 102–103) |
| Borg | 210 | 1662, 1663 |
| Maximilian | 1471 | 6694, 6698 |
| Ramanacoil | 1564 | 6996, 6998 |
| Runicus | Codex Runicus | pp. 30, 97 |
| Vaticans | 47 | 249, 250 |

After downloading the images from DECODE, place them in `data/documents/` and follow the [data preparation guide](docs/01_data_preparation.md).

---

## Pretrained Model

Download the pretrained encoder from HuggingFace:

```python
from src.spotting.spotter import SymbolSpotter

spotter = SymbolSpotter(
    model_path='<HUGGINGFACE_LINK>',
    backbone='resnet50'
)
```

Or manually download the weights and place them in `checkpoints/weights/`.

---

## Quick Start

### 1. Prepare the data
```bash
python scripts/01_extract_symbols.py
python scripts/02_generate_font_symbols.py
```

### 2. Train the model
```bash
# Full method (SimCLR + DANN)
python scripts/04a_train_simclr_dann.py

# Baselines
python scripts/04b_train_dann.py       # DANN only
python scripts/04c_train_simclr.py     # SimCLR only
python scripts/04d_train_resnet.py     # Supervised ResNet
```

### 3. Run retrieval
```bash
# Our method
python scripts/05a_retrieval.py

# Zero-shot baselines (DINOv2, CLIP)
python scripts/05b_retrieval_baselines.py
```

### 4. Evaluate
```bash
python scripts/21_threshold_evaluation.py
python scripts/22_threshold_plot.py
python scripts/23_result_analysis.py
```

For the full step-by-step guide, see [docs/](docs/).

---

## Ground Truth Building

The `html_tools/` folder contains interactive browser-based tools for building the evaluation ground truth. See [html_tools/README.md](html_tools/README.md) for the full guide.

---

## Citation

If you use this code, please cite:

```bibtex
@inproceedings{yourname2026symbol,
  title     = {Unsupervised Domain Adaptation for Symbol Spotting in Historical Encrypted Manuscripts},
  author    = {[Authors]},,
  year      = {2026}
}
```


