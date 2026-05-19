"""
The script creates the dataset for DANN training, by organizing the font symbols
and manuscript crops in a common folder structure. The expected folder structure 
is as follows:

data/
├── symbols/
│   ├── font/                    <-- Font Domain (source)
│   │   ├── 0/                   <-- Class 0 (eg: letter 'A')
│   │   │   ├── ID_font1_A.png
│   │   │   └── ID_font2_A.png
│   │   ├── 1/                   <-- Class 1 (eg: letter 'B')
│   │   │   ├── ID_font1_B.png
│   │   │   └── ID_font2_B.png
│   │   └── ...                  <-- all classes
│   │
│   └── manuscript/              <-- Domain Target (No label)
│       ├── crop_001.jpg
│       ├── crop_002.jpg
│       ├── crop_003.jpg
│       └── ...                  <-- all handwritten symbols

"""

import os
import shutil
from tqdm import tqdm

"""
name file:   
   N(class):
       alphabet_n.png

"""

font_symbols = "data/symbols/from_font/Symbols_images"
out_data_dir = "data/symbols/from_font/generated_symbols"

N_ZFILL = 4
TO_CLEAN = "^" 

print("Preparing DANN dataset with generated symbols...")

if os.path.exists(out_data_dir):
    shutil.rmtree(out_data_dir)
os.makedirs(out_data_dir, exist_ok=True)

symbol_coding = {}
symbol_decoding = {}

## FONT SYMBOLS
for alphabet in tqdm(os.listdir(font_symbols), desc="Processing font symbols"):
    alphabet_path = os.path.join(font_symbols, alphabet)
    for sym in tqdm(os.listdir(alphabet_path), desc=f"alphabet {alphabet}", leave=False, colour="blue"):
        #ch_class = os.path.splitext(sym)[0].split("_")[-1]
        ch_class = os.path.splitext(sym)[0][-1]
        #ch_class = ch_class.upper()
        for c in TO_CLEAN:
            ch_class = ch_class.replace(c, "")

        if ch_class not in symbol_coding:
            symbol_coding[ch_class] = str(len(symbol_coding))
            symbol_decoding[symbol_coding[ch_class]] = ch_class
        
        int_class = symbol_coding[ch_class]

        curr_out_fold = os.path.join(out_data_dir, int_class)
        os.makedirs(curr_out_fold, exist_ok=True)

        sym_name = f"{len(os.listdir(curr_out_fold)):0{N_ZFILL}d}_{alphabet}_{int_class}.png"
        shutil.copyfile(os.path.join(alphabet_path, sym), 
                        os.path.join(curr_out_fold, sym_name))

# save symbol coding and decoding
with open(os.path.join(os.path.dirname(out_data_dir), "symbol_coding.txt"), "w") as f:
    for sym, code in symbol_coding.items():
        f.write(f"{sym}\t{code}\n")

print("Done!")