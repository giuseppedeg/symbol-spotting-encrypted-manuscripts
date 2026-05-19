"""
The script creates the dataset for only SimCLR training.

The scripts creates a folder:
  data/
    ├── symbols_all/
    |   ├── symbol_00000.png
    |   ├── symbol_00001.png
    |   ├── symbol_00002.png

To create the folder it takes all the images from the images of the font symbols
(created by 03_B...py) and all the character crops extracted from historical documents 
(created by 03_A...py).
            <-- all handwritten symbols

"""

import os
import shutil
from tqdm import tqdm

"""
name file:   
   N(class):
       alphabet_n.png

"""

font_symbols = "data/symbols/from_font/generated_symbols"
document_symbols = "data/symbols/from_docs/extracted_symbols"
out_data_dir = "data/symbols/symbols_all"


N_ZFILL = 4
TO_CLEAN = "^" 

print("Preparing SimCLR dataset with generated + Extracted symbols...")

if os.path.exists(out_data_dir):
    shutil.rmtree(out_data_dir)
os.makedirs(out_data_dir, exist_ok=True)

## Copy document symbols (no class, just put them in the same folder)
shutil.copytree(document_symbols, out_data_dir, dirs_exist_ok=True)

## Add Font symbols without class coding
for root, _, files in os.walk(font_symbols):
    for file in files:
        ext = os.path.splitext(file)[1].lower()
        if ext in ['.png', '.jpg', '.jpeg']:
            source_path = os.path.join(root, file)
            
            # new name
            new_name = f"symbol_{len(os.listdir(out_data_dir)):0{N_ZFILL}d}.png"
            dest_path = os.path.join(out_data_dir, new_name)
            
            # Copy file
            shutil.copy(source_path, dest_path)

print("Done!")