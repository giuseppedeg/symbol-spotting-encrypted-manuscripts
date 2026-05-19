import os
import shutil
from tqdm import tqdm

EXTRACTED_SYMBOLS_DIR = "data/symbols/from_docs/symbol_annotations"
EXTRACTED_SYMBOL_DANNdata_DIR = "data/symbols/from_docs/extracted_symbols"

N_ZFILL = 5

print("Copying extracted symbols for DANN training...")

if os.path.exists(EXTRACTED_SYMBOL_DANNdata_DIR):
    shutil.rmtree(EXTRACTED_SYMBOL_DANNdata_DIR)
os.makedirs(EXTRACTED_SYMBOL_DANNdata_DIR, exist_ok=True)

for collection_dir in tqdm(os.listdir(EXTRACTED_SYMBOLS_DIR)):
    collection_path = os.path.join(EXTRACTED_SYMBOLS_DIR, collection_dir)
    if os.path.isdir(collection_path):
        for document_dir in tqdm(os.listdir(collection_path), desc=f"Collection {collection_dir}", leave=False, colour="blue"):
            document_path = os.path.join(collection_path, document_dir)
            if os.path.isdir(document_path):
                symbols_path = os.path.join(document_path, "symbol_crops")
                for symbol_img in tqdm(os.listdir(symbols_path), desc=f"Document {document_dir}", leave=False, colour="green"):
                    img_path = os.path.join(symbols_path, symbol_img)
                    out_img_name = f"symbol_{len(os.listdir(EXTRACTED_SYMBOL_DANNdata_DIR)):0{N_ZFILL}d}.png"
                    shutil.copyfile(src = img_path, 
                                    dst = os.path.join(EXTRACTED_SYMBOL_DANNdata_DIR, out_img_name))