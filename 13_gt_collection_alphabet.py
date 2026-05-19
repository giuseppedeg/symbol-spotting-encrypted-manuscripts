import json
import shutil
import os
from pathlib import Path
from tqdm import tqdm

# Configuration
JSON_FILE = "data/symbols/from_docs/symbols_clustered_labelled.json"  # GT JSON file path
FONTIMAGES_PATH = Path("data/symbols/from_font/Symbols_images")
OUTPUT_DIR = "data/symbols/from_font"        
NEW_JSON_NAME = "symbols_clustered_labelled_manuscriptAlphabet.json"


def create_collection_alphabet(json_path, base_output_dir, outjson_name):
    # load JSON data
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # output base path (data/manuscripts_alphabets/)
    base_path = Path(base_output_dir) / "manuscripts_alphabets"

    # if base_path.exists():
        # shutil.rmtree(base_path)  # Remove existing directory
    
    new_images_list = []
    
    count = 0

    for item in tqdm(data.get("images", []), desc="Creating Collection-Alphabet Structure"):
        collection = item.get("collection", "Unknown_Collection")
        old_path_str = item.get("file_path")

        labels = item.get("labels", [])

        # new item for JSON
        new_item = item.copy()
        new_labels = []
        
        # if lables exist
        if labels:
            for l in labels:
                original_file = FONTIMAGES_PATH / f"{l}.png"
                if original_file.exists():
                    # Create Collection Directory
                    collection_dir = base_path / collection
                    collection_dir.mkdir(parents=True, exist_ok=True)

                    new_filename = l.replace("/", "_")  # Replace '/' with '_' in the filename
                    new_file_path = collection_dir / f"{new_filename}.png"  
                    
                    if not new_file_path.exists():  # Avoid overwriting existing files
                        # shutil.copy2(original_file, new_file_path)
                        count += 1

                    #update new item
                    new_label = f"{collection}/{new_filename}"
                    new_labels.append(new_label)
                else:
                    tqdm.write(f"!!! File not found: {old_path_str}")

        new_item["labels"] = list(set(new_labels))
        new_images_list.append(new_item)

    # Save JSON GT file
    output_json_path = Path(base_output_dir) / outjson_name
    with open(output_json_path, 'w', encoding='utf-8') as out_f:
        json.dump({"images": new_images_list}, out_f, indent=2, ensure_ascii=False)

    print(f"\nCompletato!")
    print(f"- {count} immagini copiate.")
    print(f"- Nuovo JSON creato in: {output_json_path}")

    print(f"\nComplete!")
    print(f" - {count} images copyed in {base_path}")
    print(f" - New GT JSON: {output_json_path}")



if __name__ == "__main__":    
    create_collection_alphabet(JSON_FILE, OUTPUT_DIR, NEW_JSON_NAME)