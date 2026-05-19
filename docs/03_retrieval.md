# Step 3 — Retrieval

This guide describes how to run the retrieval pipeline using either our trained encoder or the zero-shot baseline models (DINOv2, CLIP).

---

## Overview

At retrieval time, given a manuscript gallery $G$ and a query font glyph $F_c$,
the system:

1. Encodes both the gallery symbols and the query with the trained encoder
2. Applies **embedding-space style adaptation** to shift the font query
   towards the local style of the target document
3. Ranks gallery symbols by cosine similarity to the adapted query
4. Saves results as a JSON file for each document

The style adaptation formula is:

$$
Q = α · E(F_c) + (1 - α) · μ_{style}
$$

where $μ_{style}$ is the centroid of the $k$ nearest gallery neighbours of $E(F_c)$.
With $α=0.7$ the query retains 70% of its original identity while shifting
30% towards the document's local style.

---

## 3.1 Run Retrieval with Our Method

```bash
python scripts/05a_retrieval.py
```

Key parameters at the top of the script:

```python
model_path   = 'checkpoints/weights/SimCLR+DANN.pth'
BACKBONE     = 'resnet50'
TH_RECOVERY  = 0.01   # minimum cosine similarity to record a match
k            = 50     # neighbours for style adaptation
k_ret        = 25     # maximum results to keep per query
ALPHA        = 0.7    # adaptation weight (1=no adapt, 0=full style)
```

Output — one JSON file per document:
```
output/results/
└── report_retrieval_SimCLR+DANN/
    ├── results_ASV_112.json
    ├── results_ASV_114.json
    ├── results_Copiale_IMG_R2_I55_copiale150-053_L.json
    ...
```

Each JSON contains retrieval results for both `no_adaptation` and `adaptation` methods, allowing direct comparison.

---

## 3.2 Run Zero-Shot Baselines (DINOv2 / CLIP)

```bash
python scripts/05b_retrieval_baselines.py
```

Select the backend by uncommenting the desired block at the top of the script:

```python
# DINOv2-base (recommended)
SPOTTER_TYPE    = 'dinov2'
SPOTTER_VARIANT = 'dinov2-base'

# DINOv2-large
# SPOTTER_TYPE    = 'dinov2'
# SPOTTER_VARIANT = 'dinov2-large'

# CLIP ViT-B/32
# SPOTTER_TYPE    = 'clip'
# SPOTTER_VARIANT = 'clip-vit-base-32'

# CLIP ViT-L/14
# SPOTTER_TYPE    = 'clip'
# SPOTTER_VARIANT = 'clip-vit-large-14'
```

Models are downloaded automatically from HuggingFace on first run (~330MB for DINOv2-base, ~1.7GB for CLIP ViT-L/14).

> **Dependency:** Install `transformers` before running baselines:
> ```bash
> pip install transformers
> ```

---

## 3.3 Using the Pretrained Model

If you want to run retrieval with our pretrained weights without re-training,
download them from HuggingFace and use `SymbolSpotter` directly:

```python
from src.spotting.spotter import SymbolSpotter
from PIL import Image

# Load pretrained encoder
spotter = SymbolSpotter(
    model_path = 'checkpoints/weights/SimCLR+DANN.pth',
    backbone   = 'resnet50'
)

# Get embedding for a single image
img = Image.open('path/to/symbol.png')
embedding = spotter.get_embedding(img)

# Get embeddings for a whole folder (gallery)
gallery_embs, gallery_paths = spotter.get_gallery_embs('path/to/gallery/')

# Retrieve top-k similar symbols
matches, neighbour_embs = spotter.retrieve_similar_symbols(
    embedding, gallery_embs, k=50
)

# Apply style adaptation
adapted_query = spotter.dapt_query_embedding(
    embedding, gallery_embs, alpha=0.7
)
```

---

## 3.4 Output Format

Each result JSON has the following structure:

```json
{
  "documents": {
    "ASV_112": {
      "alphabets": {
        "arabic01": {
          "queries": {
            "data/symbols/from_font/manuscripts_alphabets/ASV/ث.png": {
              "methods": {
                "no_adaptation": [
                  {"path": "data/symbols/.../symbol_00042.png",
                   "score": 0.847, "false": false}
                ],
                "adaptation": [
                  {"path": "data/symbols/.../symbol_00042.png",
                   "score": 0.864, "false": false}
                ]
              }
            }
          }
        }
      }
    }
  },
  "last_threshold": 0.0
}
```

The `false` field is initially `false` for all results and can be updated
manually via the HTML reporter tool (see [04_evaluation.md](04_evaluation.md)).

---

**Next step →** [04_evaluation.md](04_evaluation.md)