# Step 2 — Training

This guide describes how to train the encoder in all supported modes, including the full SimCLR+DANN method and all ablation baselines.

---

## Architecture Overview

The encoder is a **ResNet-50** backbone with three attached heads:

| Component | Symbol | Output | Loss |
|---|---|---|---|
| Encoder | E(·) | h ∈ ℝ²⁰⁴⁸ | — |
| Projection Head | P(·) | z ∈ ℝ¹²⁸ | L_SupCon |
| Classifier | C(·) | class logits | L_cls |
| Domain Discriminator | D(·) | domain logits | L_dom |

The classifier and domain discriminator are both attached directly to `h`.
The projection head output `z` is used exclusively for the contrastive loss
and discarded at retrieval time.

---

## Training Modes

The trainer supports four modes, enabling a complete ablation study:

| Mode | SupCon | Classification | DANN | Purpose |
|---|---|---|---|---|
| `font_supervised` | ✗ | ✓ | ✗ | Classic baseline |
| `simclr_only` | ✓ | ✓ | ✗ | Ablation: DANN contribution |
| `dann_only` | ✗ | ✓ | ✓ | Ablation: SupCon contribution |
| `full` | ✓ | ✓ | ✓ | **Our main method** |

---

## 2.1 Train the Full Method (SimCLR + DANN)

```bash
python scripts/04a_train_simclr_dann.py
```

This calls `train_encoder` with `mode='full'`:

```python
from src.style_transfer.encoder_DANN_trainer import train_encoder

train_encoder(
    font_dir       = 'data/symbols/from_font/generated_symbols',
    manuscript_dir = 'data/symbols/from_docs/extracted_symbols',
    backbone       = 'resnet50',
    mode           = 'full',
    epochs         = 250,
    batch_size     = 192,   # yields K=32 classes × S=4 samples per batch
    img_size       = 64,
    lr             = 1e-3,
    warmup_epochs  = 50,    # Stage 1: no DANN; Stage 2: DANN enabled
    patience       = 25,
    checkpoints    = 'checkpoints/sym_encoder_SimCLR+DANN',
)
```

Checkpoints are saved to `checkpoints/sym_encoder_SimCLR+DANN/`:
- `best_model.pth` — best checkpoint by composite score
- `last_model.pth` — last epoch checkpoint
- `training_log.csv` — per-epoch losses

---

## 2.2 Train Ablation Baselines

**DANN only** (no contrastive loss):
```bash
python scripts/04b_train_dann.py
```

**SimCLR only** (no domain adversarial loss):
```bash
python scripts/04c_train_simclr.py
```

**Supervised ResNet** (classification on font images only):
```bash
python scripts/04d_train_resnet.py
```

---

## 2.3 Training Details

### Batch construction

Standard random sampling fails for SupCon with many classes (ASCII code): For example, in the paper with 647 classes and a random batch of 192 images, the probability of two same-class font images landing in the same batch is near zero — SupCon degenerates to NT-Xent.

We use a **class-balanced sampler** that guarantees same-class positives:

```
K = ⌊2B / 3S⌋ font classes per batch, S samples each
→ font images per batch: K × S
→ manuscript images per batch: ≈ K × S / 2
→ total batch size: ≈ B
```

With `B=192` and `S=4`: `K=32` classes × 4 samples = 128 font images + ~64 manuscript images = ~192 total.

Manuscript images are **never** treated as positives (no labels) but contribute
as hard negatives in the SupCon denominator.

### Two-stage training

| Stage | Epochs | Active losses |
|---|---|---|
| 1 (warmup) | 0 → T_w | L_SupCon + L_cls |
| 2 | T_w → end | L_SupCon + L_cls + L_dom |

The warmup lets the encoder build meaningful features before the Gradient Reversal Layer starts aligning the two domains.

### Early stopping score

```
score = L_cls + |ln2 - L_dom|
```

This jointly minimises classification error and drives the domain discriminator towards its theoretical chance-level entropy `ln2 ≈ 0.693` — the point at which the encoder has successfully confused the discriminator.

### Monitoring training

Watch these signals in `training_log.csv`:

| Signal | Healthy | Problem |
|---|---|---|
| `cls_loss` | Decreasing steadily | Plateaus immediately → reduce lr |
| `dom_loss` | Converges to ~0.693 | Stays near 0 → discriminator won; try stronger GRL |
| `supcon_loss` | Decreasing from ~4–5 | Flat at ~1 → batch too easy; increase `batch_size` |

---

## 2.4 Hyperparameters Reference

| Parameter | Value | Description |
|---|---|---|
| `backbone` | `resnet50` | ResNet-50 pretrained on ImageNet |
| `img_size` | 64 | Input image size (pixels) |
| `batch_size` | 192 | Target batch size (→ K=32, S=4) |
| `lr` | 1e-3 | Adam learning rate |
| `warmup_epochs` T_w | 50 | Epochs before DANN is enabled |
| `epochs` | 250 | Maximum training epochs |
| `patience` | 25 | Early stopping patience |
| τ (temperature) | 0.5 | SupCon temperature |
| ε (label smoothing) | 0.2 | Cross-entropy label smoothing |
| λ_s (SupCon weight) | 0.2 | Weight of L_SupCon in total loss |

---

**Next step →** [03_retrieval.md](03_retrieval.md)