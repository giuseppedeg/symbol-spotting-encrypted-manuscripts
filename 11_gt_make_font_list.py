import os
import shutil
from tqdm import tqdm
import json

"""
This script create a JSON file with the list of all images generated from Font.

The file is structured as follow:
{
    "font_alphabets": [
        {
            "id": 0
            "name": "arabic01",
        },
        ...
    ],

    "font_images": [
        {
            "file_name": "ث.png",
            "file_path": "darabic01/ث.png",
            "label": "ث",
            "alphabet_id": 0
        },
        ...
     ]
}


"""

ALPHABET_IMAGES_DIR = "data/symbols/from_font/Symbols_images"
OUTPUT_JSON_PATH = "data/symbols/from_font/alphabet_images.json"

alphabets = []
symbols = []

for alphabet in tqdm(os.listdir(ALPHABET_IMAGES_DIR), desc="Create alphabet JSON"):
    alphabet_path = os.path.join(ALPHABET_IMAGES_DIR, alphabet)
    if not os.path.isdir(alphabet_path):
        continue

    alphabet_id = len(alphabets)
    
    alphabets.append({
        "id": alphabet_id,
        "name": alphabet
    })

    for image in tqdm(os.listdir(alphabet_path), desc=f"Alphabet {alphabet}", leave=False, colour="blue"):
        image_path = os.path.join(alphabet_path, image)
        if not os.path.isfile(image_path):
            continue

        symbols.append({
            "file_name": image,
            "file_path": image_path,
            "label": os.path.splitext(image)[0],  # Assuming the label is the filename without extension
            "alphabet_id": alphabet_id
        })



# Save the JSON file
with open(OUTPUT_JSON_PATH, "w", encoding="utf-8") as f:
    json.dump({
        "font_alphabets": alphabets,
        "font_images": symbols
    }, f, indent=4, ensure_ascii=True)