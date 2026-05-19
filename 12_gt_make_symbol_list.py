import os
import shutil
from tqdm import tqdm
import json

"""
This script create a JSON file with the list of all the cropped character images
extracted from historical documents.

The file is structured as follow:
{
    "images": [
        {
            "file_name": "symbol_00762.png",
            "file_path": "data/symbols/from_docs/symbol_annotations/collection_001/doc_001/symbol_crops/symbol_00762.png",
            "labels": ["arabic/ن", "latin/u", "greek/ο"]
            "document": "doc_001"
            "collection": "collection_001"
        },
        ...
    ]
}

Generally, the labels are not available!
Use the tool "output/report_HTML/gt_builder.html" to label the images.

"""

CROP_IMAGES_DIR = "data/symbols/from_docs/symbol_annotations"
OUTPUT_JSON_PATH = "data/symbols/from_docs/symbols_extracted.json"


symbols = []

for collection in tqdm(os.listdir(CROP_IMAGES_DIR), desc="Create GT JSON"):
    collection_path = os.path.join(CROP_IMAGES_DIR, collection)
    if not os.path.isdir(collection_path):
        continue
    
    for document in tqdm(os.listdir(collection_path), desc=f"Collection {collection}", leave=False, colour="blue"):
        document_path = os.path.join(collection_path, document)
        crops_path = os.path.join(document_path, "symbol_crops")
        if not os.path.isdir(crops_path):
            continue
        
        for image in tqdm(os.listdir(crops_path), desc=f"Document {document}", leave=False, colour="green"):
            image_path = os.path.join(crops_path, image)
            if not os.path.isfile(image_path):
                continue

            symbols.append({
                "file_name": image,
                "file_path": image_path,
                "labels": [],  # No labels available
                "document": document,
                "collection": collection
            })


# Save the JSON file
with open(OUTPUT_JSON_PATH, "w", encoding="utf-8") as f:
    json.dump({
        "images": symbols
        }, f, indent=4)