import torch
from torchvision.ops import nms
from PIL import Image
import torch.nn.functional as F
import os

try:
    from transformers import AutoImageProcessor, AutoModel, CLIPProcessor, CLIPModel
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False



# ==========================================
# DINOv2 Spotter (zero-shot baseline)
# ==========================================

# HuggingFace model IDs for each DINOv2 variant
DINOV2_MODELS = {
    'dinov2-small':  'facebook/dinov2-small',   # 384-D
    'dinov2-base':   'facebook/dinov2-base',    # 768-D
    'dinov2-large':  'facebook/dinov2-large',   # 1024-D
}

class DINOv2Spotter:
    """
    Zero-shot baseline using DINOv2 (Oquab et al. 2023).

    Exposes the same interface as SymbolSpotter so it can be dropped
    into the existing retrieval script without any changes:
        - get_embedding(image)
        - get_gallery_embs(directory)
        - retrieve_similar_symbols(query_emb, gallery_embs, k)
        - dapt_query_embedding(query_emb, neighbor_embs, alpha)

    No training required — DINOv2 is used purely as a feature extractor.

    Args:
        variant : one of 'dinov2-small', 'dinov2-base', 'dinov2-large'
        device  : 'cuda' or 'cpu'

    Install dependency:
        pip install transformers
    """

    def __init__(
        self,
        variant = 'dinov2-base',
        device  = 'cuda' if torch.cuda.is_available() else 'cpu',
    ):
        if not TRANSFORMERS_AVAILABLE:
            raise ImportError(
                "DINOv2Spotter requires the 'transformers' library. "
                "Install it with:  pip install transformers"
            )

        if variant not in DINOV2_MODELS:
            raise ValueError(f"Unknown variant '{variant}'. "
                             f"Choose from: {list(DINOV2_MODELS.keys())}")

        self.device  = device
        self.variant = variant
        model_id     = DINOV2_MODELS[variant]

        print(f"Loading DINOv2 [{variant}] from HuggingFace ...")
        self.processor = AutoImageProcessor.from_pretrained(model_id)
        self.model     = AutoModel.from_pretrained(model_id).to(device)
        self.model.eval()
        print(f"DINOv2 [{variant}] ready  —  "
              f"embedding dim: {self.model.config.hidden_size}")

    # ------------------------------------------------------------------
    # Core embedding
    # ------------------------------------------------------------------
    def get_embedding(self, image):
        """Returns the L2-normalized CLS-token embedding for a single image."""
        if image.mode != 'RGB':
            image = image.convert('RGB')

        inputs = self.processor(images=image, return_tensors='pt')
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.model(**inputs)

        # CLS token (index 0) as the global image descriptor
        cls_emb = outputs.last_hidden_state[:, 0, :]   # (1, hidden_size)
        return F.normalize(cls_emb, p=2, dim=1)

    # ------------------------------------------------------------------
    # Gallery
    # ------------------------------------------------------------------
    def get_gallery_embs(self, gallery_images_dir):
        """Compute and return embeddings for all images in a directory."""
        gallery_embs  = []
        gallery_paths = []

        for f in sorted(os.listdir(gallery_images_dir)):
            img_path = os.path.join(gallery_images_dir, f)
            if not f.lower().endswith(('.png', '.jpg', '.jpeg')):
                continue
            img = Image.open(img_path)
            gallery_embs.append(self.get_embedding(img))
            gallery_paths.append(img_path)

        return torch.cat(gallery_embs, dim=0), gallery_paths

    # ------------------------------------------------------------------
    # Retrieval  (identical logic to SymbolSpotter)
    # ------------------------------------------------------------------
    def retrieve_similar_symbols(self, query_emb, gallery_embs, k=5):
        """Find the k most similar gallery embeddings to query_emb."""
        similarities = F.cosine_similarity(query_emb, gallery_embs)
        k = min(k, gallery_embs.shape[0])
        top_k_values, top_k_indices = torch.topk(similarities, k)

        results       = []
        neighbor_embs = []
        for score, idx in zip(top_k_values, top_k_indices):
            results.append((idx.item(), score.item()))
            neighbor_embs.append(gallery_embs[idx].cpu())

        return results, torch.stack(neighbor_embs)

    # ------------------------------------------------------------------
    # Style adaptation  (identical to SymbolSpotter)
    # ------------------------------------------------------------------
    def dapt_query_embedding(self, query_emb, neighbor_embs, alpha=0.7):
        """
        Embedding-space style adaptation.
        Q = alpha * E(F) + (1 - alpha) * mu_style
        """
        mu_style      = torch.mean(neighbor_embs, dim=0, keepdim=True)
        adapted_query = alpha * query_emb + (1 - alpha) * mu_style
        return F.normalize(adapted_query, p=2, dim=1)


# ==========================================
# CLIP Spotter (zero-shot baseline)
# ==========================================

# HuggingFace model IDs for each CLIP variant
CLIP_MODELS = {
    'clip-vit-base-32':  'openai/clip-vit-base-patch32',    # 512-D
    'clip-vit-base-16':  'openai/clip-vit-base-patch16',    # 512-D
    'clip-vit-large-14': 'openai/clip-vit-large-patch14',   # 768-D
}
 
class CLIPSpotter:
    """
    Zero-shot baseline using the CLIP image encoder (Radford et al. 2021).
 
    Only the vision encoder is used — the text branch is ignored entirely.
    This is a purely visual retrieval baseline: image embeddings are compared
    via cosine similarity, exactly as in SymbolSpotter and DINOv2Spotter.
 
    Exposes the same interface as SymbolSpotter:
        - get_embedding(image)
        - get_gallery_embs(directory)
        - retrieve_similar_symbols(query_emb, gallery_embs, k)
        - dapt_query_embedding(query_emb, neighbor_embs, alpha)
 
    Args:
        variant : one of 'clip-vit-base-32', 'clip-vit-base-16',
                  'clip-vit-large-14'
        device  : 'cuda' or 'cpu'
 
    Install dependency:
        pip install transformers
    """
 
    def __init__(
        self,
        variant = 'clip-vit-base-32',
        device  = 'cuda' if torch.cuda.is_available() else 'cpu',
    ):
        if not TRANSFORMERS_AVAILABLE:
            raise ImportError(
                "CLIPSpotter requires the 'transformers' library. "
                "Install it with:  pip install transformers"
            )
 
        if variant not in CLIP_MODELS:
            raise ValueError(f"Unknown variant '{variant}'. "
                             f"Choose from: {list(CLIP_MODELS.keys())}")
 
        self.device  = device
        self.variant = variant
        model_id     = CLIP_MODELS[variant]
 
        print(f"Loading CLIP [{variant}] from HuggingFace ...")
        self.processor = CLIPProcessor.from_pretrained(model_id)
        self.model     = CLIPModel.from_pretrained(model_id).to(device)
        self.model.eval()
        print(f"CLIP [{variant}] ready  —  "
              f"embedding dim: {self.model.config.projection_dim}")
 
    # ------------------------------------------------------------------
    # Core embedding
    # ------------------------------------------------------------------
    def get_embedding(self, image):
        """
        Returns the L2-normalized CLIP visual embedding for a single image.
        Uses get_image_features() which applies the visual projection head,
        producing the same space used for image-text matching.
        """
        if image.mode != 'RGB':
            image = image.convert('RGB')
 
        inputs = self.processor(images=image, return_tensors='pt')
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
 
        with torch.no_grad():
            emb = self.model.get_image_features(**inputs)
 
        # Depending on the transformers version, get_image_features may return
        # either a plain tensor or a BaseModelOutputWithPooling object.
        # We extract the tensor explicitly to be safe.
        if not isinstance(emb, torch.Tensor):
            emb = emb.pooler_output if hasattr(emb, 'pooler_output') else emb.last_hidden_state[:, 0]
 
        return F.normalize(emb, p=2, dim=1)
 
    # ------------------------------------------------------------------
    # Gallery
    # ------------------------------------------------------------------
    def get_gallery_embs(self, gallery_images_dir):
        """Compute and return embeddings for all images in a directory."""
        gallery_embs  = []
        gallery_paths = []
 
        for f in sorted(os.listdir(gallery_images_dir)):
            if not f.lower().endswith(('.png', '.jpg', '.jpeg')):
                continue
            img_path = os.path.join(gallery_images_dir, f)
            img = Image.open(img_path)
            gallery_embs.append(self.get_embedding(img))
            gallery_paths.append(img_path)
 
        return torch.cat(gallery_embs, dim=0), gallery_paths
 
    # ------------------------------------------------------------------
    # Retrieval  (identical logic to SymbolSpotter)
    # ------------------------------------------------------------------
    def retrieve_similar_symbols(self, query_emb, gallery_embs, k=5):
        """Find the k most similar gallery embeddings to query_emb."""
        similarities = F.cosine_similarity(query_emb, gallery_embs)
        k = min(k, gallery_embs.shape[0])
        top_k_values, top_k_indices = torch.topk(similarities, k)
 
        results       = []
        neighbor_embs = []
        for score, idx in zip(top_k_values, top_k_indices):
            results.append((idx.item(), score.item()))
            neighbor_embs.append(gallery_embs[idx].cpu())
 
        return results, torch.stack(neighbor_embs)
 
    # ------------------------------------------------------------------
    # Style adaptation  (identical to SymbolSpotter)
    # ------------------------------------------------------------------
    def dapt_query_embedding(self, query_emb, neighbor_embs, alpha=0.7):
        """
        Embedding-space style adaptation.
        Q = alpha * E(F) + (1 - alpha) * mu_style
        """
        mu_style      = torch.mean(neighbor_embs, dim=0, keepdim=True)
        adapted_query = alpha * query_emb + (1 - alpha) * mu_style
        return F.normalize(adapted_query, p=2, dim=1)