"""
Spotting Symbol-to-Symbol (Retrieval)
"""
from src.spotting.spotter import SymbolSpotter
from PIL import Image
import os
import matplotlib.pyplot as plt
from tqdm import tqdm
import json
import pickle


model_path = "~checkpoints/weights/SimCLR+DANN.pth"
model_path = "~checkpoints/sym_encoder_SimCLR+DANN_09/best_model_150.pth"

output_folder_report = "output/results/from_document_alphabet_font/report_retrieval/SimCLR+DANN_09_150"
# output_folder_report = "output/results/from_frequent_syms/report_retrieval"


# If != None, save the result as pkl file
pickle_fname = None

# Add all folder containing the symbols extracted from documents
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

# Add all folder containing the symbols of the alphabets

## Alphabet from manuscript Symbols ############
alphabets = [
    "data/symbols/from_font/manuscripts_alphabets/ASV",
    "data/symbols/from_font/manuscripts_alphabets/Borg",
    "data/symbols/from_font/manuscripts_alphabets/Copiale",
    "data/symbols/from_font/manuscripts_alphabets/Maximilian",
    "data/symbols/from_font/manuscripts_alphabets/Ramanacoil",
    "data/symbols/from_font/manuscripts_alphabets/Runicus",
    "data/symbols/from_font/manuscripts_alphabets/Vaticans",
]

## Frequent Symbols Alphabet ############
# alphabets = [
#     "data/symbols/from_font/frequent_syms_alphabets/arabic",
#     "data/symbols/from_font/frequent_syms_alphabets/copiale",
#     "data/symbols/from_font/frequent_syms_alphabets/cuneiform",
#     "data/symbols/from_font/frequent_syms_alphabets/digits",
#     "data/symbols/from_font/frequent_syms_alphabets/esoteric",
#     "data/symbols/from_font/frequent_syms_alphabets/greek",
#     "data/symbols/from_font/frequent_syms_alphabets/latin",
#     "data/symbols/from_font/frequent_syms_alphabets/runic",
#     "data/symbols/from_font/frequent_syms_alphabets/zodiac",
# ]

# ## Alphabet from Fonts  ######################
# alphabets = [
#     "data/symbols/from_font/Symbols_images/arabic01",
#     "data/symbols/from_font/Symbols_images/arabic02",
#     "data/symbols/from_font/Symbols_images/arabic03",
#     "data/symbols/from_font/Symbols_images/arabic04",
#     "data/symbols/from_font/Symbols_images/cuneiform",
#     "data/symbols/from_font/Symbols_images/digits01",
#     "data/symbols/from_font/Symbols_images/digits02",
#     "data/symbols/from_font/Symbols_images/digits03",
#     "data/symbols/from_font/Symbols_images/esoteric1",
#     "data/symbols/from_font/Symbols_images/esoteric2",
#     "data/symbols/from_font/Symbols_images/greek01",
#     "data/symbols/from_font/Symbols_images/greek02",
#     "data/symbols/from_font/Symbols_images/greek03",
#     "data/symbols/from_font/Symbols_images/greek04",
#     "data/symbols/from_font/Symbols_images/greek05",
#     "data/symbols/from_font/Symbols_images/latin01",
#     "data/symbols/from_font/Symbols_images/latin02",
#     "data/symbols/from_font/Symbols_images/latin03",
#     "data/symbols/from_font/Symbols_images/runic01",
#     "data/symbols/from_font/Symbols_images/runic02",
#     "data/symbols/from_font/Symbols_images/zodiac1",
#     "data/symbols/from_font/Symbols_images/zodiac2",
#     "data/symbols/from_font/Symbols_images/zodiac3",
#     "data/symbols/from_font/Symbols_images/zodiac4",
#     "data/symbols/copiale" # NO FONT!!
# ]

BACKBONE = 'resnet50' # resnet18 | resnet50
TH_RECOVERY = 0.01  # Score to consider match
k = 50  # K to define the neighbor for domain adaptation
k_ret = 25 # num of element to retrieve
ALPHA = 0.7  # 1 no adaptation, 0 only style

PLOT = False

def filtered_results(docs_dict, k=10):
    """
    Sorts the results by score (descending) and keeps only the top k.

    Arguments:
        docs_dict (dict): The original multi-document dictionary.
        k (int): The maximum number of matches to keep for each method.

    Returns:
        dict: A new, sorted, filtered dictionary.
    """
    filtered_docs = {}

    for doc_name, queries in docs_dict.items():
        filtered_docs[doc_name] = {}
        
        for query_path, methods in queries.items():
            filtered_docs[doc_name][query_path] = {}
            
            for method_name, matches in methods.items():
                # 1. Ordiniamo la lista di tuple (path, score) in base allo score (indice 1)
                # reverse=True mette i valori più alti (più simili) all'inizio
                sorted_matches = sorted(matches, key=lambda x: x[1], reverse=True)
                
                # 2. Teniamo solo i primi k elementi
                filtered_docs[doc_name][query_path][method_name] = sorted_matches[:k]
                
    return filtered_docs


def plot_retrieval_results(query_img, retrieval_list, scores, title="Retrieval Results"):
    k = len(retrieval_list)
    fig, axes = plt.subplots(1, k + 1, figsize=(15, 5))

    fig.suptitle(title, fontsize=16, fontweight='bold', y=0.95)
    
    # 1. Query
    axes[0].imshow(query_img, cmap='gray')
    axes[0].set_title("Query (x)")
    axes[0].axis('off')
    
    # 2. Matchs
    for i in range(k):
        axes[i+1].imshow(retrieval_list[i], cmap='gray')
        axes[i+1].set_title(f"Score: {scores[i]:.2f}")
        axes[i+1].axis('off')
    
    plt.tight_layout()
    plt.show()


def save_results_json(docs_dict, output_folder="output/report_HTML", single_doc=True):
    """
    Generates the results.json file required by the static HTML report.
    Also creates the 'data' symlink so images are accessible.

    Params
      - single:doc (bool): if True, the method generates only one csv report file. 
                           if False, the method generates a csv report file for each handwritten document
    """
    if not os.path.exists(output_folder):
        os.makedirs(output_folder, exist_ok=True)

    # Build structured data for JSON
    structured_data = {"documents": {}}
    structured_data["last_threshold"] = 0.0
    for doc_name, queries in docs_dict.items():
        structured_data["documents"][doc_name] = {"alphabets": {}}
        for query_path, methods in queries.items():
            alphabet = query_path.split(os.sep)[-2] if os.sep in query_path else "Generic"
            if alphabet not in structured_data["documents"][doc_name]["alphabets"]:
                structured_data["documents"][doc_name]["alphabets"][alphabet] = {"queries": {}}
            query_data = {"methods": {}}
            for m_name, matches in methods.items():
                query_data["methods"][m_name] = [{"path": p, "score": s, "false": False} for p, s in matches]
            structured_data["documents"][doc_name]["alphabets"][alphabet]["queries"][query_path] = query_data

    # Write JSON file
    if single_doc:
        json_path = os.path.join(output_folder, "results.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(structured_data, f, indent=2)
    else:
        for doc_data in structured_data['documents']:
            json_path = os.path.join(output_folder, f"results_{doc_data}.json")

            save_data = {
                "documents": {
                    doc_data: structured_data['documents'][doc_data]
                },
                "last_threshold": structured_data['last_threshold']
            }
            
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(save_data, f, indent=2)

    print(f"Results saved to {output_folder}")






######## MAIN ########

# We have a folder of symbols extracted from a document
# and some folders with symbols from alphabets
# 
# Symbols extracted from the document define the Style
# we want to see if we can spot some alphabet symbols into the document symbols
#
# The alphabet Symbols are images of handwritten characters
# While the Alphabet Symbols are images of printed characters
# We want to perform an Embedding adaptation totransfer the style of the handwritten
# symbols to the printed one in the embedding space


spotter = SymbolSpotter(model_path=model_path, backbone=BACKBONE)


# RETRIEVAL (Symbol-to-Symbol) ---

result = {}
for document_symbols in tqdm(document_symbols_list, desc="Symbols Retrieval"):
    
    info_path = document_symbols
    if document_symbols.endswith("symbol_crops"):
        info_path = os.path.dirname(info_path)  # Remove "symbol_crops" to get the document folder

    document_name = os.path.basename(info_path)
    collection_name = os.path.basename(os.path.dirname(info_path))
    
    doc_key = f"{collection_name}_{document_name}"
    result[doc_key] = {}

    # embeddings document symbols
    symbols_embeddings, symbols_paths = spotter.get_gallery_embs(document_symbols)

    for alphabet_symbols in tqdm(alphabets, desc=f"Document: {doc_key}", leave=False, colour='blue'):
        for query in tqdm(os.listdir(alphabet_symbols), desc=f"Alphabet: {os.path.basename(alphabet_symbols)}", leave=False, colour='green'):
        # for query in tqdm(elems):
            query_path = os.path.join(alphabet_symbols, query)

            query_img = Image.open(query_path)
            query_embedding = spotter.get_embedding(query_img)

            # Retrieval BEFORE style adaptation
            matches, neighbor_embs = spotter.retrieve_similar_symbols(query_embedding, symbols_embeddings, k=k)
            matches_imgs, scores = [], []
            for idx, score in matches:
                if score > TH_RECOVERY:
                    result[doc_key].setdefault(query_path, {}).setdefault("no_adaptation", []).append((symbols_paths[idx], score))
                matches_imgs.append(Image.open(symbols_paths[idx]))
                scores.append(score)
                # print(f"Match: {symbols_paths[idx]} (Score: {score:.4f})")
            if PLOT:
                plot_retrieval_results(query_img, matches_imgs, scores, title="Retrieval NO ADAPTATION")

            # Style adaptation
            adapted_query = spotter.dapt_query_embedding(query_embedding, symbols_embeddings, alpha=ALPHA)

            # Retrieval AFTER style adaptation
            matches, neighbor_embs = spotter.retrieve_similar_symbols(adapted_query, symbols_embeddings, k=k)
            matches_imgs, scores = [], []
            for idx, score in matches:
                if score > TH_RECOVERY:
                    result[doc_key].setdefault(query_path, {}).setdefault("adaptation", []).append((symbols_paths[idx], score))
                matches_imgs.append(Image.open(symbols_paths[idx]))
                scores.append(score)
                # print(f"Match: {symbols_paths[idx]} (Score: {score:.4f})")
            if PLOT:
                plot_retrieval_results(query_img, matches_imgs, scores, title="Retrieval WITH ADAPTATION")

print("Saving results...")
filtered_results = filtered_results(result, k=k_ret)

if pickle_fname:
    with open(pickle_fname, 'wb') as file:
        pickle.dump(filtered_results, file)

save_results_json(docs_dict=filtered_results, output_folder=output_folder_report, single_doc=False)






# --- MODE 2: SPOTTING (Symbol-to-Document) ---
# doc_path = "data/test/arab_bn.png"
# if os.path.exists(doc_path):
#     print("\n--- Running Multi-Scale Spotting ---")
#     doc = Image.open(doc_path)
    
#     # Scales: Try 0.5x, 1.0x, 1.5x original size
#     results = spotter.spot_symbol_multiscale(doc, query, scales=[0.5, 1.0, 1.5], threshold=0.8)
    
#     print(f"Found {len(results)} occurrences of 'E' after NMS.")
#     for res in results[:5]:
#         print(res)
