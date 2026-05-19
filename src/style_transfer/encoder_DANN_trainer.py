import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import torchvision.transforms as T
from torchvision.models import resnet18, resnet50
from PIL import Image
import os
import numpy as np
from tqdm import tqdm
from pathlib import Path
import csv


####
####  ~checkpoints/sym_encoder_SimCLR_03
####  ~checkpoints/sym_encoder_SimCLR+DANN_03
####


# ==========================================
# Training modes
# ==========================================
# 'full'             → SupCon + Classification + DANN   (main method)
# 'simclr_only'      → SupCon + Classification, no DANN (ablation: DANN contribution)
# 'dann_only'        → Classification + DANN, no SupCon (ablation: SupCon contribution)
# 'font_supervised'  → Classification only, font images only (classic baseline)
VALID_MODES = ('full', 'simclr_only', 'dann_only', 'font_supervised')


# ==========================================
# Gradient Reversal Layer (GRL)
# ==========================================
class GradientReversal(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.neg() * ctx.alpha, None

def grad_reverse(x, alpha=1.0):
    return GradientReversal.apply(x, alpha)


# ==========================================
# Model DANN + SimCLR
# ==========================================
# Embedding dimensionality for each supported backbone
BACKBONE_EMB_DIM = {
    'resnet18': 512,
    'resnet50': 2048,
}

class DANN_SimCLR(nn.Module):
    def __init__(self, num_classes, projection_dim=128, backbone='resnet18'):
        super().__init__()

        # Encoder: ResNet18 or ResNet50
        emb_dim = BACKBONE_EMB_DIM[backbone]
        if backbone == 'resnet18':
            self.encoder = resnet18(weights='IMAGENET1K_V1')
        elif backbone == 'resnet50':
            self.encoder = resnet50(weights='IMAGENET1K_V1')
        else:
            raise ValueError(f"Unsupported backbone '{backbone}'. Choose 'resnet18' or 'resnet50'.")
        self.encoder.fc = nn.Identity()

        # Projection Head for contrastive learning (SupCon)
        self.projection_head = nn.Sequential(
            nn.Linear(emb_dim, emb_dim, bias=False),
            nn.BatchNorm1d(emb_dim),
            nn.ReLU(),
            nn.Linear(emb_dim, projection_dim, bias=False)
        )

        # Label Predictor (character identity — supervised on font images)
        self.label_classifier = nn.Sequential(
            nn.Linear(emb_dim, emb_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(emb_dim, num_classes)
        )

        # Domain Discriminator (Font vs Handwritten)
        self.domain_classifier = nn.Sequential(
            nn.Linear(emb_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 2)  # 0: Font, 1: Handwritten
        )

    def forward(self, x, alpha=1.0):
        h = self.encoder(x)
        z = self.projection_head(h)
        class_output = self.label_classifier(h)
        reverse_h = grad_reverse(h, alpha)
        domain_output = self.domain_classifier(reverse_h)
        return h, z, class_output, domain_output


# ==========================================
# Loss functions
# ==========================================

def supcon_loss(z1, z2, labels, temperature=0.5):
    """
    Supervised Contrastive Loss (SupCon).

    For font images (labeled), all samples sharing the same class are
    treated as positives. Manuscripts (label == -1) contribute only as
    hard negatives (denominator only).

    Numerical fixes vs. previous version
    ─────────────────────────────────────
    1. Self-mask uses a large negative finite value (-1e9) instead of
       -inf, so logsumexp never sees a row that is all -inf → no NaN.
    2. log_prob is computed with a stable max-subtraction trick that
       explicitly zeros out the self position, avoiding -inf arithmetic.
    3. A final nan_to_num guard zeroes any residual NaN/Inf before the
       mean (safety net, should never trigger after fixes 1+2).

    Args:
        z1, z2      : projected embeddings of the two views, (N, D)
        labels      : class indices (N,). -1 for unlabeled manuscripts.
        temperature : softmax temperature (default 0.5)
    """
    device = z1.device
    N = z1.shape[0]

    # L2-normalise and stack both views → (2N, D)
    z1 = F.normalize(z1, dim=1)
    z2 = F.normalize(z2, dim=1)
    features = torch.cat([z1, z2], dim=0)          # (2N, D)
    labels2  = torch.cat([labels, labels], dim=0)  # (2N,)

    # ── Similarity matrix ──────────────────────────────────────────────
    sim = torch.matmul(features, features.T) / temperature  # (2N, 2N)

    # FIX 1: use large finite negative instead of -inf for the diagonal.
    # logsumexp(-1e9, ...) ≈ max of the rest — no all-inf rows possible.
    self_mask = torch.eye(2 * N, dtype=torch.bool, device=device)
    sim = sim.masked_fill(self_mask, -1e9)

    # ── Positive mask ──────────────────────────────────────────────────
    # (a) Font positives: same label, both labeled, not self
    labeled_mask = labels2 != -1
    label_eq     = labels2.unsqueeze(0) == labels2.unsqueeze(1)
    both_labeled = labeled_mask.unsqueeze(0) & labeled_mask.unsqueeze(1)
    font_pos     = label_eq & both_labeled & ~self_mask

    # (b) Augmentation positives for unlabeled (manuscript) samples:
    #     view i and view i+N are the paired augments of the same image.
    aug_pos = torch.zeros(2 * N, 2 * N, dtype=torch.bool, device=device)
    aug_pos[:N, N:] = torch.eye(N, dtype=torch.bool, device=device)
    aug_pos[N:, :N] = torch.eye(N, dtype=torch.bool, device=device)
    unlabeled_pair  = (~labeled_mask).unsqueeze(0) & (~labeled_mask).unsqueeze(1)
    aug_pos         = aug_pos & unlabeled_pair

    pos_mask = font_pos | aug_pos  # (2N, 2N)

    # Degenerate batch — no positives at all
    if pos_mask.sum() == 0:
        return torch.tensor(0.0, device=device, requires_grad=True)

    # ── Stable log-softmax ─────────────────────────────────────────────
    # FIX 2: subtract per-row max before exp (standard log-sum-exp trick).
    # The self position is already -1e9 so it contributes ~0 to the sum.
    sim_max    = sim.detach().max(dim=1, keepdim=True).values
    exp_sim    = torch.exp(sim - sim_max)
    log_prob   = (sim - sim_max) - torch.log(exp_sim.sum(dim=1, keepdim=True) + 1e-9)

    # ── Loss ───────────────────────────────────────────────────────────
    loss_per_anchor  = -(log_prob * pos_mask).sum(dim=1)
    n_pos_per_anchor = pos_mask.sum(dim=1).clamp(min=1)
    has_positive     = pos_mask.sum(dim=1) > 0

    loss = (loss_per_anchor[has_positive] / n_pos_per_anchor[has_positive])

    # FIX 3: safety net — zero out any residual NaN/Inf
    loss = torch.nan_to_num(loss, nan=0.0, posinf=0.0, neginf=0.0)

    return loss.mean()


# ==========================================
# Dataset
# ==========================================
class MultiDomainDataset(Dataset):
    def __init__(self, font_root, manuscript_root, transform, font_only=False):
        """
        Args:
            font_only (bool): If True, load only font images (font_supervised mode).
        """
        self.transform = transform
        self.samples   = []

        # Font (Source — with labels)
        font_classes = sorted([
            d for d in os.listdir(font_root)
            if os.path.isdir(os.path.join(font_root, d))
        ])
        for cls_name in font_classes:
            cls_idx = int(cls_name)
            cls_dir = os.path.join(font_root, cls_name)
            for f in os.listdir(cls_dir):
                if f.lower().endswith(('.png', '.jpg', '.jpeg')):
                    self.samples.append((os.path.join(cls_dir, f), cls_idx, 0))

        # Handwritten (Target — no labels). Skipped for font_supervised.
        if not font_only:
            for f in os.listdir(manuscript_root):
                if f.lower().endswith(('.png', '.jpg', '.jpeg')):
                    self.samples.append((os.path.join(manuscript_root, f), -1, 1))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label, domain = self.samples[idx]
        img = Image.open(path).convert('RGB')
        v1, v2 = self.transform(img), self.transform(img)
        return v1, v2, label, domain


# ==========================================
# Balanced Batch Sampler
# ==========================================
class BalancedBatchSampler(torch.utils.data.Sampler):
    """
    Guarantees that every batch contains at least n_samples_per_class
    images for each of n_classes randomly selected font classes.

    This is essential for SupCon: the positive mask (font_pos) is only
    non-empty when >=2 samples of the same class land in the same batch.
    With 632 classes and a random sampler the probability of that is ~0;
    this sampler makes it a certainty.

    Structure of each batch
    ───────────────────────
      n_classes x n_samples_per_class  font images  (labeled, domain=0)
      + up to n_classes x n_samples_per_class // 2  manuscript images
        (unlabeled hard negatives for the contrastive denominator)

    Args:
        dataset            : MultiDomainDataset instance
        n_classes          : number of font classes sampled per batch
        n_samples_per_class: images drawn per class (>=2 required for SupCon)
    """
    def __init__(self, dataset, n_classes: int, n_samples_per_class: int):
        super().__init__()
        self.n_classes = n_classes
        self.n_samples = n_samples_per_class

        # Build per-class index lists (font only)
        self.class_indices = {}
        self.ms_indices    = []

        for idx, (_, label, domain) in enumerate(dataset.samples):
            if label != -1:
                self.class_indices.setdefault(label, []).append(idx)
            else:
                self.ms_indices.append(idx)

        self.available_classes = list(self.class_indices.keys())

        # Number of batches per epoch (Option B):
        # Based on the total dataset size (font + manuscript) divided by the
        # effective batch size, so that all modes see the same number of
        # samples per epoch — comparable to WeightedRandomSampler behaviour.
        #
        #   effective_batch = n_classes * n_samples * 1.5
        #                     (font: n_classes*n_samples, ms: half of that)
        #
        # Example: 1292 font + 14640 ms = 15932 total
        #          15932 // (32 * 4 * 1.5) = 15932 // 192 = 83 batches/epoch
        total_font = sum(len(v) for v in self.class_indices.values())
        total_ms   = len(self.ms_indices)
        effective_batch = max(1, self.n_classes * self.n_samples * 3 // 2)
        self._len = max(1, (total_font + total_ms) // effective_batch)

    def __iter__(self):
        for _ in range(self._len):
            batch = []

            # Font samples: n_classes x n_samples_per_class
            chosen_classes = np.random.choice(
                self.available_classes,
                size    = min(self.n_classes, len(self.available_classes)),
                replace = False,
            )
            for cls in chosen_classes:
                idxs = self.class_indices[cls]
                drawn = np.random.choice(
                    idxs,
                    size    = self.n_samples,
                    replace = len(idxs) < self.n_samples,
                )
                batch.extend(drawn.tolist())

            # Manuscript samples: up to 50% of font count
            if self.ms_indices:
                n_ms = min(len(self.ms_indices), len(batch) // 2)
                ms_drawn = np.random.choice(self.ms_indices, size=n_ms, replace=False)
                batch.extend(ms_drawn.tolist())

            yield batch

    def __len__(self):
        return self._len


# ==========================================
# Helpers
# ==========================================
def print_msg(msg, disable_tqdm=False):
    if disable_tqdm:
        print(msg)
    else:
        tqdm.write(msg)


def _compute_score(mode, avg_cls, avg_dom):
    """
    Scalar used to select the best checkpoint.

    full / dann_only : cls + |ln2 - dom|  (minimise cls while keeping domain
                                            discriminator at chance level ~0.693)
    simclr_only      : cls only
    font_supervised  : cls only
    """
    if mode in ('full', 'dann_only'):
        return avg_cls + abs(0.693 - avg_dom)
    return avg_cls


# ==========================================
# Training Loop
# ==========================================
def train_encoder(
    font_dir,
    manuscript_dir,
    mode         = 'full',
    epochs       = 100,
    batch_size   = 32,
    lr           = 1e-3,
    img_size     = 64,
    checkpoints  = 'checkpoints',
    disable_tqdm = False,
    patience      = 20,
    resume_path   = None,
    warmup_epochs = 0,
    backbone      = 'resnet18',
):
    """
    Train the symbol encoder in one of four modes:

        'full'            — SupCon + Classification + DANN  (main method)
        'simclr_only'     — SupCon + Classification         (ablation: DANN contribution)
        'dann_only'       — Classification + DANN           (ablation: SupCon contribution)
        'font_supervised' — Classification only             (classic baseline)

    Two-stage training (warmup_epochs > 0)
    ───────────────────────────────────────
    Stage 1 (epoch < warmup_epochs): DANN is disabled regardless of mode.
      The encoder builds meaningful features from cls_loss (+ SupCon if active)
      without interference from the domain adversarial signal.
    Stage 2 (epoch >= warmup_epochs): DANN is enabled. Alpha restarts its
      sigmoidal ramp from 0 relative to the remaining epochs, so the domain
      alignment pressure grows gradually on top of already-useful features.
    Set warmup_epochs=0 (default) to use the original single-stage behaviour.

    Changes vs. previous version
    ─────────────────────────────
    1. NT-Xent → SupCon (supcon_loss):
       Font label information is now used inside the contrastive loss.
       All same-class font samples in the batch are positives, not just
       the (v1, v2) pair. Manuscripts still act as hard negatives.

    2. Softer ElasticTransform (alpha 50 → 20):
       At 64×64 resolution alpha=50 was destroying stroke structure and
       making positive pairs unrecognisable, preventing contrastive learning.

    3. font_mask guard before SupCon:
       SupCon is only computed when at least 2 font samples are in the batch,
       avoiding degenerate batches from aggressive manuscript oversampling.

    4. BalancedBatchSampler for modes with SupCon (simclr_only, full):
       With 632 classes and random sampling, the probability of two same-class
       font images landing in the same batch is ~0 — font_pos is always empty
       and SupCon degenerates to NT-Xent. The BalancedBatchSampler draws
       n_classes=32 classes per batch with n_samples=4 each, guaranteeing
       3 positives per anchor. dann_only keeps the WeightedRandomSampler.

    Best checkpoint  → <checkpoints>/best_model.pth
    Last checkpoint  → <checkpoints>/last_model.pth
    Training log     → <checkpoints>/training_log.csv
    """
    assert mode in VALID_MODES, f"mode must be one of {VALID_MODES}, got '{mode}'"

    # Weight of SupCon loss relative to cls_loss.
    # SupCon values are naturally larger (~4) than cls (~2), so without
    # weighting it dominates early training and then plateaus.
    # lambda_supcon < 1 lets cls_loss anchor the encoder while SupCon
    # shapes the projection head. Tune between 0.1 and 0.5 if needed.
    LAMBDA_SUPCON = 0.2

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    os.makedirs(checkpoints, exist_ok=True)
    print(f"\n{'='*60}")
    print(f"  Training mode : {mode}")
    print(f"  Device        : {device}")
    print(f"  Checkpoints   : {checkpoints}")
    print(f"{'='*60}\n")

    # ------------------------------------------------------------------
    # Augmentation
    # FIX 2: ElasticTransform alpha reduced 50 → 20 to preserve stroke
    #        structure on small (64×64) symbol images.
    # ------------------------------------------------------------------
    transform = T.Compose([
        T.RandomResizedCrop(img_size, scale=(0.75, 1.0)),   # slightly wider than before
        T.RandomAffine(15, translate=(0.1, 0.1), scale=(0.8, 1.2)),
        T.ElasticTransform(alpha=20.0),                     # ← was 50.0
        T.RandomPerspective(distortion_scale=0.2, p=0.5),
        T.RandomApply([T.GaussianBlur(3, sigma=(0.1, 2.0))], p=0.5),
        T.RandomApply([T.ColorJitter(0.4, 0.4, 0.4, 0.1)], p=0.8),
        T.RandomGrayscale(p=0.2),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # ------------------------------------------------------------------
    # Dataset
    # ------------------------------------------------------------------
    font_only = (mode == 'font_supervised')
    dataset   = MultiDomainDataset(font_dir, manuscript_dir, transform, font_only=font_only)

    # ------------------------------------------------------------------
    # Sampler & DataLoader
    # ------------------------------------------------------------------
    # Modes that use SupCon (simclr_only, full) require a BalancedBatchSampler
    # to guarantee that each batch contains multiple samples per class.
    # Without it, font_pos is almost always empty (632 classes, random draw)
    # and SupCon degenerates to NT-Xent self-supervised — which doesn't learn.
    #
    # Modes without SupCon (dann_only, font_supervised) use a simple
    # WeightedRandomSampler to balance font / manuscript counts.
    # ------------------------------------------------------------------
    if mode in ('simclr_only', 'full'):
        # SupCon requires multiple same-class samples per batch.
        # n_samples_per_class is fixed at 4 (guarantees 3 positives per anchor).
        # n_classes is derived from batch_size so that font samples fill ~2/3
        # of the batch, keeping the effective batch size close to batch_size.
        #
        #   font per batch = n_classes * N_SAMPLES  ~= batch_size * 2/3
        #   ms per batch   ~= font per batch // 2
        #   total          ~= batch_size
        #
        # Example: batch_size=192 -> n_classes=32 -> 128 font + ~64 ms ~= 192 total
        N_SAMPLES_PER_CLASS = 4
        n_classes = max(4, (batch_size * 2) // (3 * N_SAMPLES_PER_CLASS))
        balanced_sampler = BalancedBatchSampler(
            dataset,
            n_classes           = n_classes,
            n_samples_per_class = N_SAMPLES_PER_CLASS,
        )
        dataloader = DataLoader(
            dataset,
            batch_sampler = balanced_sampler,   # replaces batch_size + sampler
            num_workers   = 4,
        )

    elif font_only:
        dataloader = DataLoader(
            dataset,
            batch_size  = batch_size,
            shuffle     = True,
            num_workers = 4,
            drop_last   = True,
        )

    else:  # dann_only — weighted sampler to balance domains
        count_font = len(list(Path(font_dir).rglob('*.png')))
        count_ms   = len(list(Path(manuscript_dir).rglob('*.png')))

        if count_font >= count_ms:
            w_font, w_ms = 1.0, count_font / max(count_ms, 1)
        else:
            w_ms, w_font = 1.0, count_ms / max(count_font, 1)

        domain_labels = [s[2] for s in dataset.samples]
        weights       = [w_ms if d == 1 else w_font for d in domain_labels]
        sampler       = WeightedRandomSampler(weights, len(weights))

        dataloader = DataLoader(
            dataset,
            batch_size  = batch_size,
            sampler     = sampler,
            num_workers = 4,
            drop_last   = True,
        )

    # ------------------------------------------------------------------
    # Model
    # ------------------------------------------------------------------
    num_classes = max(s[1] for s in dataset.samples) + 1
    model = DANN_SimCLR(num_classes=num_classes, backbone=backbone).to(device)

    if resume_path and os.path.exists(resume_path):
        print(f"Loading weights from {resume_path}...")
        model.load_state_dict(torch.load(resume_path, map_location=device))
        print("Weights loaded successfully.")

    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    criterion_class  = nn.CrossEntropyLoss(label_smoothing=0.2)
    criterion_domain = nn.CrossEntropyLoss()

    # ------------------------------------------------------------------
    # CSV log — header reflects which losses are active
    # ------------------------------------------------------------------
    csv_file = os.path.join(checkpoints, 'training_log.csv')
    with open(csv_file, mode='w', newline='') as f:
        writer = csv.writer(f)
        if mode in ('full', 'dann_only'):
            writer.writerow(["epoch", "score", "supcon_loss", "cls_loss", "dom_loss"])
        elif mode == 'simclr_only':
            writer.writerow(["epoch", "score", "supcon_loss", "cls_loss"])
        else:   # font_supervised
            writer.writerow(["epoch", "score", "cls_loss"])

    # ------------------------------------------------------------------
    # Training loop
    # ------------------------------------------------------------------
    best_score       = float('inf')
    patience_counter = 0

    dann_epochs = epochs - warmup_epochs  # epochs in which DANN is active

    for epoch in tqdm(range(epochs), desc=f"Training [{mode}]", disable=disable_tqdm, colour='green'):
        model.train()

        # ── Two-stage: DANN disabled during warmup ────────────────────
        in_warmup = (warmup_epochs > 0) and (epoch < warmup_epochs)
        if warmup_epochs > 0 and epoch == warmup_epochs:
            print_msg(f"  → Stage 2 started: DANN enabled from epoch {epoch+1}", disable_tqdm)

        # DANN alpha: sigmoidal ramp 0 → 1, computed over Stage 2 only.
        # During warmup alpha=0 so grad_reverse passes gradients unchanged.
        if in_warmup or dann_epochs <= 0:
            alpha = 0.0
        else:
            p     = float(epoch - warmup_epochs) / dann_epochs
            alpha = 2. / (1. + np.exp(-10 * p)) - 1

        epoch_supcon = epoch_cls = epoch_dom = 0.0
        loop = tqdm(dataloader, desc=f"Epoch {epoch+1}/{epochs}", disable=disable_tqdm, leave=False)

        for v1, v2, labels, domains in loop:
            v1      = v1.to(device)
            v2      = v2.to(device)
            labels  = labels.to(device)
            domains = domains.to(device)

            optimizer.zero_grad()

            h1, z1, cls_out, dom_out = model(v1, alpha)
            _,  z2, _,       _       = model(v2, alpha)

            font_mask = labels != -1   # True for font samples in this batch

            # ── Loss computation ──────────────────────────────────────
            # SupCon is computed on z = projection_head(h.detach()) so
            # its gradient updates ONLY the projection head, not the encoder.
            # The encoder is updated exclusively by cls_loss (and dom_loss).
            # This mirrors the original SupCon paper design and prevents
            # cls_loss from overwriting the contrastive gradient on h.

            if mode == 'font_supervised':
                loss_cls    = criterion_class(cls_out[font_mask], labels[font_mask]) \
                              if font_mask.any() else torch.tensor(0.0, device=device)
                total_loss  = loss_cls
                loss_supcon = torch.tensor(0.0)
                loss_dom    = torch.tensor(0.0)

            elif mode == 'simclr_only':
                # Stop-gradient on h: SupCon only trains the projection head
                with torch.no_grad():
                    h2_det = model.encoder(v2)
                z1_sg = model.projection_head(h1.detach())
                z2_sg = model.projection_head(h2_det)

                loss_supcon = LAMBDA_SUPCON * supcon_loss(z1_sg, z2_sg, labels) \
                              if font_mask.sum() >= 2 else torch.tensor(0.0, device=device)
                loss_cls    = criterion_class(cls_out[font_mask], labels[font_mask]) \
                              if font_mask.any() else torch.tensor(0.0, device=device)
                total_loss  = loss_supcon + loss_cls
                loss_dom    = torch.tensor(0.0)

            elif mode == 'dann_only':
                loss_cls    = criterion_class(cls_out[font_mask], labels[font_mask]) \
                              if font_mask.any() else torch.tensor(0.0, device=device)
                # Stage 1: skip domain loss during warmup
                loss_dom    = torch.tensor(0.0, device=device) if in_warmup                               else criterion_domain(dom_out, domains)
                total_loss  = loss_cls + loss_dom
                loss_supcon = torch.tensor(0.0)

            else:  # full
                # Stop-gradient on h: SupCon only trains the projection head
                with torch.no_grad():
                    h2_det = model.encoder(v2)
                z1_sg = model.projection_head(h1.detach())
                z2_sg = model.projection_head(h2_det)

                loss_supcon = LAMBDA_SUPCON * supcon_loss(z1_sg, z2_sg, labels) \
                              if font_mask.sum() >= 2 else torch.tensor(0.0, device=device)
                loss_cls    = criterion_class(cls_out[font_mask], labels[font_mask]) \
                              if font_mask.any() else torch.tensor(0.0, device=device)
                # Stage 1: skip domain loss during warmup
                loss_dom    = torch.tensor(0.0, device=device) if in_warmup                               else criterion_domain(dom_out, domains)
                total_loss  = loss_supcon + loss_cls + loss_dom

            total_loss.backward()
            optimizer.step()

            epoch_supcon += loss_supcon.item()
            epoch_cls    += loss_cls.item()
            epoch_dom    += loss_dom.item()
            loop.set_postfix(
                total  = total_loss.item(),
                supcon = loss_supcon.item(),
                cls    = loss_cls.item(),
            )

        scheduler.step()

        # ── Per-epoch averages ────────────────────────────────────────
        n        = len(dataloader)
        avg_cls  = epoch_cls    / n
        avg_dom  = epoch_dom    / n
        avg_sup  = epoch_supcon / n

        current_score = _compute_score(mode, avg_cls, avg_dom)

        if mode in ('full', 'dann_only'):
            print_msg(
                f"Epoch {epoch+1}/{epochs} | Score: {current_score:.4f} "
                f"| Cls: {avg_cls:.4f} | Dom: {avg_dom:.4f} | SupCon: {avg_sup:.4f}",
                disable_tqdm,
            )
        elif mode == 'simclr_only':
            print_msg(
                f"Epoch {epoch+1}/{epochs} | Score: {current_score:.4f} "
                f"| Cls: {avg_cls:.4f} | SupCon: {avg_sup:.4f}",
                disable_tqdm,
            )
        else:
            print_msg(
                f"Epoch {epoch+1}/{epochs} | Score (cls): {current_score:.4f}",
                disable_tqdm,
            )

        # ── Checkpoint ───────────────────────────────────────────────
        if current_score < best_score:
            best_score       = current_score
            patience_counter = 0
            model_name ="best_model.pth"
            if epoch < 150:
                model_name = f"best_model_150.pth"
            elif epoch < 200:
                model_name = f"best_model_200.pth"   
            elif epoch < 250:
                model_name = f"best_model_250.pth"      
            elif epoch < 300:
                model_name = f"best_model_300.pth"
            elif epoch < 350:
                model_name = f"best_model_350.pth"
            elif epoch < 450:
                model_name = f"best_model_450.pth"
            else:
                model_name = f"best_model_final.pth"
            torch.save(model.state_dict(), os.path.join(checkpoints, model_name))
            print_msg(f"  → New best saved! Score: {best_score:.4f}", disable_tqdm)
        else:
            patience_counter += 1

        torch.save(model.state_dict(), os.path.join(checkpoints, 'last_model.pth'))

        # ── CSV log ──────────────────────────────────────────────────
        with open(csv_file, mode='a', newline='') as f:
            writer = csv.writer(f)
            if mode in ('full', 'dann_only'):
                writer.writerow([epoch, current_score, avg_sup, avg_cls, avg_dom])
            elif mode == 'simclr_only':
                writer.writerow([epoch, current_score, avg_sup, avg_cls])
            else:
                writer.writerow([epoch, current_score, avg_cls])

        # ── Early stopping ───────────────────────────────────────────
        if patience_counter >= patience:
            print(f"Early stopping after {epoch+1} epochs.")
            break


# ==========================================
# Entry point — run all four modes
# ==========================================
if __name__ == "__main__":

    FONT_DIR       = 'data/symbols/from_font/generated_symbols'
    MANUSCRIPT_DIR = 'data/symbols/from_docs/extracted_symbols'
    COMMON = dict(
        epochs       = 250,
        batch_size   = 192,
        img_size     = 64,
        lr           = 1e-3,
        disable_tqdm = False,
        patience     = 25,
    )

    # ── Baseline 1: supervised font features only ──────────────────────
    train_encoder(
        font_dir       = FONT_DIR,
        manuscript_dir = MANUSCRIPT_DIR,
        mode           = 'font_supervised',
        checkpoints    = '~checkpoints/sym_encoder_FontSupervised',
        **COMMON,
    )

    # ── Baseline 2: SupCon + classification, no DANN ───────────────────
    train_encoder(
        font_dir       = FONT_DIR,
        manuscript_dir = MANUSCRIPT_DIR,
        mode           = 'simclr_only',
        checkpoints    = '~checkpoints/sym_encoder_SupCon',
        **COMMON,
    )

    # ── Baseline 3: classification + DANN, no SupCon ───────────────────
    train_encoder(
        font_dir       = FONT_DIR,
        manuscript_dir = MANUSCRIPT_DIR,
        mode           = 'dann_only',
        checkpoints    = '~checkpoints/sym_encoder_DANN',
        **COMMON,
    )

    # ── Main method: SupCon + DANN (single-stage) ─────────────────────
    train_encoder(
        font_dir       = FONT_DIR,
        manuscript_dir = MANUSCRIPT_DIR,
        mode           = 'full',
        checkpoints    = '~checkpoints/sym_encoder_SupCon+DANN',
        **COMMON,
    )

    # ── Main method: SupCon + DANN (two-stage) ─────────────────────────
    # Stage 1: first 50 epochs — cls + SupCon only, no DANN
    # Stage 2: remaining epochs — DANN enabled with fresh alpha ramp
    train_encoder(
        font_dir       = FONT_DIR,
        manuscript_dir = MANUSCRIPT_DIR,
        mode           = 'full',
        checkpoints    = '~checkpoints/sym_encoder_SupCon+DANN_2stage',
        warmup_epochs  = 50,
        **COMMON,
    )