"""
Spotting Symbol-to-Symbol (Retrieval) — Zero-shot Baselines
============================================================
Companion script to 05_A_SymbolRetrieval.py.
Runs the same retrieval pipeline using DINOv2 and CLIP as feature extractors
(no training required — pure zero-shot).

Supported spotter backends:
    DINOv2  → DINOv2Spotter(variant=...)
        'dinov2-small'   384-D
        'dinov2-base'    768-D   ← recommended
        'dinov2-large'  1024-D

    CLIP    → CLIPSpotter(variant=...)
        'clip-vit-base-32'    512-D   ← lighter
        'clip-vit-base-16'    512-D
        'clip-vit-large-14'   768-D   ← stronger

Requirements:
    pip install transformers
"""

from src.spotting.spotter_baseline import DINOv2Spotter, CLIPSpotter
from PIL import Image
import os
import matplotlib.pyplot as plt
from tqdm import tqdm
import json
import pickle


# ── Spotter backend ───────────────────────────────────────────────────
# Uncomment ONE of the following blocks.

# DINOv2-base
SPOTTER_TYPE    = 'dinov2'
SPOTTER_VARIANT = 'dinov2-base'
output_folder_report = "output/results/from_document_alphabet_font/report_retrieval_DINOv2-base"

# DINOv2-large
SPOTTER_TYPE    = 'dinov2'
SPOTTER_VARIANT = 'dinov2-large'
output_folder_report = "output/results/from_document_alphabet_font/report_retrieval_DINOv2-large"

# CLIP ViT-B/32
SPOTTER_TYPE    = 'clip'
SPOTTER_VARIANT = 'clip-vit-base-32'
output_folder_report = "output/results/from_document_alphabet_font/report_retrieval_CLIP-ViT-B32"

# CLIP ViT-L/14
SPOTTER_TYPE    = 'clip'
SPOTTER_VARIANT = 'clip-vit-large-14'
output_folder_report = "output/results/from_document_alphabet_font/report_retrieval_CLIP-ViT-L14"


# ── Documents ─────────────────────────────────────────────────────────
document_symbols_list = [
    "data/symbols/from_docs/symbol_annotations/ASV/112/symbol_crops",
    "data/symbols/from_docs/symbol_annotations/ASV/114/symbol_crops",
    "data/symbols/from_docs/symbol_annotations/Borg/IMG_R210_I1662_P369/symbol_crops",
    "data/symbols/from_docs/symbol_annotations/Borg/IMG_R210_I1663_P370/symbol_crops",
    "data/symbols/from_docs/symbol_annotations/Copiale/IMG_R2_I55_copiale150-053_L/symbol_crops",
    "data/symbols/from_docs/symbol_annotations/Copiale/IMG_R2_I55_copiale150-053_R/symbol_crops",
    "data/symbols/from_docs/symbol_annotations/Maximilian/IMG_R1471_I6694_P1/symbol_crops",
    "data/symbols/from_docs/symbol_annotations/Maximilian/IMG_R1471_I6698_P5/symbol_crops",
    "data/symbols/from_docs/symbol_annotations/Ramanacoil/IMG_R1564_I6996_P41/symbol_crops",
    "data/symbols/from_docs/symbol_annotations/Ramanacoil/IMG_R1564_I6998_P43/symbol_crops",
    "data/symbols/from_docs/symbol_annotations/Runicus/page30/symbol_crops",
    "data/symbols/from_docs/symbol_annotations/Runicus/page97/symbol_crops",
    "data/symbols/from_docs/symbol_annotations/Vaticans/IMG_R47_I249_P1/symbol_crops",
    "data/symbols/from_docs/symbol_annotations/Vaticans/IMG_R47_I250_P2/symbol_crops",
]

# ── Alphabets ─────────────────────────────────────────────────────────
alphabets = [
    "data/symbols/from_font/manuscripts_alphabets/ASV",
    "data/symbols/from_font/manuscripts_alphabets/Borg",
    "data/symbols/from_font/manuscripts_alphabets/Copiale",
    "data/symbols/from_font/manuscripts_alphabets/Maximilian",
    "data/symbols/from_font/manuscripts_alphabets/Ramanacoil",
    "data/symbols/from_font/manuscripts_alphabets/Runicus",
    "data/symbols/from_font/manuscripts_alphabets/Vaticans",
]

# ── Retrieval parameters ──────────────────────────────────────────────
TH_RECOVERY = 0.01   # minimum cosine score to record a match
k           = 50     # neighbours for style adaptation
k_ret       = 25     # top-k results to keep per query
ALPHA       = 0.7    # adaptation weight (1 = no adapt, 0 = full style)

# If not None, also save raw results as a .pkl file
pickle_fname = None

PLOT = False


# ══════════════════════════════════════════════════════════════════════
# Helpers  (identical to 05_A for consistency)
# ══════════════════════════════════════════════════════════════════════

def filtered_results(docs_dict, k=10):
    filtered_docs = {}
    for doc_name, queries in docs_dict.items():
        filtered_docs[doc_name] = {}
        for query_path, methods in queries.items():
            filtered_docs[doc_name][query_path] = {}
            for method_name, matches in methods.items():
                sorted_matches = sorted(matches, key=lambda x: x[1], reverse=True)
                filtered_docs[doc_name][query_path][method_name] = sorted_matches[:k]
    return filtered_docs


def plot_retrieval_results(query_img, retrieval_list, scores, title="Retrieval Results"):
    n = len(retrieval_list)
    fig, axes = plt.subplots(1, n + 1, figsize=(15, 5))
    fig.suptitle(title, fontsize=16, fontweight='bold', y=0.95)
    axes[0].imshow(query_img, cmap='gray')
    axes[0].set_title("Query (x)")
    axes[0].axis('off')
    for i in range(n):
        axes[i + 1].imshow(retrieval_list[i], cmap='gray')
        axes[i + 1].set_title(f"Score: {scores[i]:.2f}")
        axes[i + 1].axis('off')
    plt.tight_layout()
    plt.show()


def save_results_json(docs_dict, output_folder="output/report_HTML", single_doc=False):
    os.makedirs(output_folder, exist_ok=True)

    structured_data = {"documents": {}, "last_threshold": 0.0}
    for doc_name, queries in docs_dict.items():
        structured_data["documents"][doc_name] = {"alphabets": {}}
        for query_path, methods in queries.items():
            alphabet = query_path.split(os.sep)[-2] if os.sep in query_path else "Generic"
            if alphabet not in structured_data["documents"][doc_name]["alphabets"]:
                structured_data["documents"][doc_name]["alphabets"][alphabet] = {"queries": {}}
            query_data = {"methods": {}}
            for m_name, matches in methods.items():
                query_data["methods"][m_name] = [
                    {"path": p, "score": s, "false": False} for p, s in matches
                ]
            structured_data["documents"][doc_name]["alphabets"][alphabet]["queries"][query_path] = query_data

    if single_doc:
        with open(os.path.join(output_folder, "results.json"), "w", encoding="utf-8") as f:
            json.dump(structured_data, f, indent=2)
    else:
        for doc_name in structured_data["documents"]:
            save_data = {
                "documents": {doc_name: structured_data["documents"][doc_name]},
                "last_threshold": structured_data["last_threshold"],
            }
            with open(os.path.join(output_folder, f"results_{doc_name}.json"), "w", encoding="utf-8") as f:
                json.dump(save_data, f, indent=2)

    print(f"Results saved to {output_folder}")


# ══════════════════════════════════════════════════════════════════════
# Initialise spotter
# ══════════════════════════════════════════════════════════════════════

if SPOTTER_TYPE == 'dinov2':
    spotter = DINOv2Spotter(variant=SPOTTER_VARIANT)
elif SPOTTER_TYPE == 'clip':
    spotter = CLIPSpotter(variant=SPOTTER_VARIANT)
else:
    raise ValueError(f"Unknown SPOTTER_TYPE '{SPOTTER_TYPE}'. Choose 'dinov2' or 'clip'.")

print(f"\nBackend  : {SPOTTER_TYPE} / {SPOTTER_VARIANT}")
print(f"Output   : {output_folder_report}\n")


# ══════════════════════════════════════════════════════════════════════
# Retrieval loop  (identical structure to 05_A)
# ══════════════════════════════════════════════════════════════════════

result = {}

for document_symbols in tqdm(document_symbols_list, desc="Documents"):

    info_path = document_symbols
    if document_symbols.endswith("symbol_crops"):
        info_path = os.path.dirname(info_path)

    document_name   = os.path.basename(info_path)
    collection_name = os.path.basename(os.path.dirname(info_path))
    doc_key         = f"{collection_name}_{document_name}"
    result[doc_key] = {}

    # Gallery embeddings for this document
    symbols_embeddings, symbols_paths = spotter.get_gallery_embs(document_symbols)

    for alphabet_symbols in tqdm(alphabets, desc=f"Document: {doc_key}", leave=False, colour='blue'):
        for query in tqdm(
            os.listdir(alphabet_symbols),
            desc=f"Alphabet: {os.path.basename(alphabet_symbols)}",
            leave=False,
            colour='green',
        ):
            query_path = os.path.join(alphabet_symbols, query)
            if not query.lower().endswith(('.png', '.jpg', '.jpeg')):
                continue

            query_img       = Image.open(query_path)
            query_embedding = spotter.get_embedding(query_img)

            # ── Retrieval WITHOUT style adaptation ────────────────────
            matches, neighbor_embs = spotter.retrieve_similar_symbols(
                query_embedding, symbols_embeddings, k=k
            )
            matches_imgs, scores = [], []
            for idx, score in matches:
                if score > TH_RECOVERY:
                    result[doc_key].setdefault(query_path, {}) \
                                   .setdefault("no_adaptation", []) \
                                   .append((symbols_paths[idx], score))
                matches_imgs.append(Image.open(symbols_paths[idx]))
                scores.append(score)
            if PLOT:
                plot_retrieval_results(query_img, matches_imgs, scores,
                                       title="Retrieval — NO ADAPTATION")

            # ── Style adaptation ──────────────────────────────────────
            adapted_query = spotter.dapt_query_embedding(
                query_embedding, symbols_embeddings, alpha=ALPHA
            )

            # ── Retrieval WITH style adaptation ───────────────────────
            matches, neighbor_embs = spotter.retrieve_similar_symbols(
                adapted_query, symbols_embeddings, k=k
            )
            matches_imgs, scores = [], []
            for idx, score in matches:
                if score > TH_RECOVERY:
                    result[doc_key].setdefault(query_path, {}) \
                                   .setdefault("adaptation", []) \
                                   .append((symbols_paths[idx], score))
                matches_imgs.append(Image.open(symbols_paths[idx]))
                scores.append(score)
            if PLOT:
                plot_retrieval_results(query_img, matches_imgs, scores,
                                       title="Retrieval — WITH ADAPTATION")


# ══════════════════════════════════════════════════════════════════════
# Save results
# ══════════════════════════════════════════════════════════════════════

print("Saving results...")
filtered = filtered_results(result, k=k_ret)

if pickle_fname:
    with open(pickle_fname, 'wb') as f:
        pickle.dump(filtered, f)

save_results_json(docs_dict=filtered, output_folder=output_folder_report, single_doc=False)