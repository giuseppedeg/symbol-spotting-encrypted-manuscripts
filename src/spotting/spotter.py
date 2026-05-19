import torch
import torch.nn as nn
import torchvision.transforms as T
from torchvision.models import (
    resnet18, ResNet18_Weights,
    resnet50, ResNet50_Weights,
)
from torchvision.ops import nms
from PIL import Image
import torch.nn.functional as F
import os
import shutil
import numpy as np

# Embedding dimensionality for each supported backbone
BACKBONE_EMB_DIM = {
    'resnet18': 512,
    'resnet50': 2048,
}

def _build_backbone(name, weights=None):
    if name == 'resnet18':
        model = resnet18(weights=weights)
    elif name == 'resnet50':
        model = resnet50(weights=weights)
    else:
        raise ValueError(f"Unsupported backbone '{name}'. Choose 'resnet18' or 'resnet50'.")
    model.fc = nn.Identity()
    return model, BACKBONE_EMB_DIM[name]


class SymbolSpotter:
    def __init__(
        self,
        model_path = 'checkpoints/best_encoder.pth',
        backbone   = 'resnet18',
        device     = 'cuda' if torch.cuda.is_available() else 'cpu',
    ):
        """
        Args:
            model_path : path to a trained checkpoint (.pth).
                         If the file does not exist, falls back to ImageNet weights.
            backbone   : 'resnet18' (512-D) or 'resnet50' (2048-D).
                         Must match the backbone used during training.
            device     : 'cuda' or 'cpu'.
        """
        self.device        = device
        self.backbone_name = backbone

        if os.path.exists(model_path):
            print(f"Loading trained encoder from {model_path}  [{backbone}]")
            self.encoder, self.emb_dim = _build_backbone(backbone, weights=None)
            state = torch.load(model_path, map_location=self.device)
            # Support both full-model checkpoints and encoder-only checkpoints
            if any(k.startswith('encoder.') for k in state):
                state = {k.replace('encoder.', '', 1): v
                         for k, v in state.items() if k.startswith('encoder.')}
            self.encoder.load_state_dict(state)
        else:
            print(f"Warning: {model_path} not found. Using ImageNet weights for {backbone}.")
            imagenet_weights = (ResNet18_Weights.DEFAULT if backbone == 'resnet18'
                                else ResNet50_Weights.DEFAULT)
            self.encoder, self.emb_dim = _build_backbone(backbone, weights=imagenet_weights)

        self.encoder.to(self.device)
        self.encoder.eval()

        self.transform = T.Compose([
            T.Resize((64, 64)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])


    def get_embedding(self, image):
        """Returns the feature vector for a single image."""
        if image.mode != 'RGB':
            image = image.convert('RGB')
        tensor = self.transform(image).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            embedding = self.encoder(tensor)
            # If using the fallback Sequential model, output is (N, 512, 1, 1), need flatten
            if len(embedding.shape) > 2:
                embedding = torch.flatten(embedding, 1)
                
        return F.normalize(embedding, p=2, dim=1)


    def get_gallery_embs(self, gallery_images_dir):
        gallery_embs = []
        gallery_paths = []
        for f in os.listdir(gallery_images_dir):
            img_path = os.path.join(gallery_images_dir, f)
            img = Image.open(img_path)
            gallery_embs.append(self.get_embedding(img))
            gallery_paths.append(img_path)
        
        return torch.cat(gallery_embs, dim=0), gallery_paths
        

    def retrieve_similar_symbols(self, query_emb, gallery_embs, k=5):
        """
        Retrieval Mode: Find k most similar handwritten symbols for a given font character.
        
        Args:
            query_emb: Embedding of the font character.
            gallery_embs: List embedding of handwritten symbols.
            k: Number of results to return.
        Returns:
            List of tuples (index_in_gallery, similarity_score)
        """

        # Compute embeddings for all gallery images
        # Note: For large galleries, you should batch this.
        # gallery_embs = []
        # for img in gallery_images:
        #     gallery_embs.append(self.get_embedding(img))
        # if not gallery_embs:
        #     return []
        # gallery_embs = torch.cat(gallery_embs, dim=0)
        
        # Cosine Similarity
        similarities = F.cosine_similarity(query_emb, gallery_embs)
        
        # Get top k
        k = min(k, gallery_embs.shape[0])
        top_k_values, top_k_indices = torch.topk(similarities, k)
        
        results = []
        neighbor_embs = []
        for score, idx in zip(top_k_values, top_k_indices):
            results.append((idx.item(), score.item()))
            neighbor_embs.append(gallery_embs[idx].cpu())
        neighbor_embs = torch.stack(neighbor_embs) 
            
        return results, neighbor_embs
    

    def dapt_query_embedding(self, query_emb, neighbor_embs, alpha=0.7):
        """
        Transfer style in the embedding space.
        
        Args:
        - query_font_emb: np.array, l'embedding E(F) del carattere renderizzato.
        - neighbor_embs: np.array o lista, i k embedding s_i più simili trovati nel doc.
        - alpha: float, peso dell'identità del font vs stile locale.
        """
        # 1. Centroid of style (mu_style) 
        mu_style = torch.mean(neighbor_embs, dim=0, keepdim=True)
        
        # 2. Adapting: Q = alpha * E(F) + (1 - alpha) * mu_style 
        adapted_query = alpha * query_emb + (1 - alpha) * mu_style

        adapted_query = F.normalize(adapted_query, p=2, dim=1)
        
        return adapted_query


    def spot_symbol_multiscale(self, document_img, query_img, scales=[0.5, 0.75, 1.0, 1.25, 1.5], window_size=64, stride=16, threshold=0.8):
        """
        Spotting Mode: Search for the query symbol in the document across multiple scales.
        This handles documents of varying sizes/resolutions.
        """
        query_vec = self.get_embedding(query_img)
        all_detections = [] # List of [x1, y1, x2, y2, score]
        
        w_orig, h_orig = document_img.size

        out_dir = "output/detections"
        if os.path.exists(out_dir):
            shutil.rmtree(out_dir)
        os.makedirs(out_dir, exist_ok=True)

        for scale in scales:
            # Resize document for this scale level
            new_w = int(w_orig * scale)
            new_h = int(h_orig * scale)
            resized_doc = document_img.resize((new_w, new_h), Image.BILINEAR)
            
            # Sliding window on resized document
            for y in range(0, new_h - window_size, stride):
                for x in range(0, new_w - window_size, stride):
                    box = (x, y, x + window_size, y + window_size)
                    patch = resized_doc.crop(box)

                    patch_vec = self.get_embedding(patch)
                    similarity = F.cosine_similarity(query_vec, patch_vec).item()
                    
                    if similarity > threshold:
                        # Map coordinates back to original image space
                        x1 = x / scale
                        y1 = y / scale
                        x2 = (x + window_size) / scale
                        y2 = (y + window_size) / scale
                        
                        all_detections.append([x1, y1, x2, y2, similarity])
                        
                        # Optional: Save debug patch
                        patch.save(os.path.join(out_dir, f"scale_{scale:.2f}_score_{similarity:.2f}.png"))

        if not all_detections:
            return []

        # Apply Non-Maximum Suppression (NMS)
        detections_tensor = torch.tensor(all_detections, dtype=torch.float32)
        boxes = detections_tensor[:, :4]
        scores = detections_tensor[:, 4]
        
        # NMS threshold (IoU). 0.3 means if boxes overlap by >30%, keep only the highest score.
        keep_indices = nms(boxes, scores, iou_threshold=0.3)
        
        final_detections = []
        for idx in keep_indices:
            d = all_detections[idx]
            final_detections.append({
                'box': (int(d[0]), int(d[1]), int(d[2]), int(d[3])),
                'score': float(d[4])
            })
            
        return sorted(final_detections, key=lambda k: k['score'], reverse=True)


if __name__ == "__main__":
    spotter = SymbolSpotter(
        model_path='checkpoints/sym_encoder/best_encoder.pth'
    )
    
    query = Image.open("output/synthetic_clean/E.png")
    
    # --- MODE 1: RETRIEVAL (Symbol-to-Symbol) ---
    # Assuming you have a folder of extracted symbols
    gallery_dir = "output/synthetic_clean2"
    if os.path.exists(gallery_dir):
        print("--- Running Retrieval ---")
        gallery_paths = [os.path.join(gallery_dir, f) for f in os.listdir(gallery_dir) if f.endswith('.png')]
        gallery_images = [Image.open(p) for p in gallery_paths]
        
        # Find top 3 matches
        matches = spotter.retrieve_similar_symbols(query, gallery_images, k=3)
        for idx, score in matches:
            print(f"Match: {gallery_paths[idx]} (Score: {score:.4f})")

    # --- MODE 2: SPOTTING (Symbol-to-Document) ---
    doc_path = "data/test/arab_bn.png"
    if os.path.exists(doc_path):
        print("\n--- Running Multi-Scale Spotting ---")
        doc = Image.open(doc_path)
        
        # Scales: Try 0.5x, 1.0x, 1.5x original size
        results = spotter.spot_symbol_multiscale(doc, query, scales=[0.5, 1.0, 1.5], threshold=0.8)
        
        print(f"Found {len(results)} occurrences of 'E' after NMS.")
        for res in results[:5]:
            print(res)