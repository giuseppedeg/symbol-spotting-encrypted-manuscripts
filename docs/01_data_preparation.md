# Step 1 — Data Preparation

This guide covers the two data preparation steps needed before training:
extracting symbols from manuscript images and rendering font symbols as images.

## Overview

The pipeline requires two types of symbol images:

| Type | Source | Labels | Used for |
|---|---|---|---|
| Manuscript symbols | Connected-component extraction from document pages | ✗ None | Gallery (retrieval target) + DANN target domain |
| Font symbols | Unicode rendering via historical fonts | ✓ Unicode code point | Query + DANN source domain + SupCon training |

All output images use a **white background with black ink**, normalised to 64×64 pixels.

---

## 1.1 Download the Manuscript Images

The manuscript pages used in our experiments come from the
[DECODE dataset](https://de-crypt.org/decrypt-web/RecordsList).
Download the following pages and place them under `data/documents/`:

| Collection | Record ID | Image IDs | Filename pattern |
|---|---|---|---|
| ASV | 19 | 112, 114 | `IMG_R19_I112_072v.png` |
| Copiale | 2 | 55 | `IMG_R2_I55_copiale150-053.png` (2 pages) |
| Borg | 210 | 1662, 1663 | `IMG_R210_I1662_Borg.lat.898-368.png` |
| Maximilian | 1471 | 6694, 6698 | `IMG_R1471_I6694_6694.png` |
| Ramanacoil | 1564 | 6996, 6998 | `IMG_R1564_I6996_6996.png` |
| Runicus | Codex Runicus | pp. 30, 97 | `page30.png`, `page97.png` |
| Vaticans | 47 | 249, 250 | `IMG_R47_I249_385r.jpg` |

Expected folder structure after download:

```
data/
└── documents/
    ├── ASV/
    │   ├── IMG_R19_I112_072v.png
    │   └── IMG_R19_I114_073v.png
    ├── Copiale/
    │   └── IMG_R2_I55_copiale150-053.png
    ├── Borg/
    ...
```

---

## 1.2 Extract Symbols from Manuscript Pages

Individual glyphs are extracted by:
1. Binarizing the page with **Sauvola local thresholding**
2. Finding **connected components** of the foreground ink pixels
3. Cropping and padding each bounding box to a square white-background image

Run:
```bash
python scripts/01_extract_symbols.py
```

Output is saved to:
```
data/symbols/from_docs/symbol_annotations/
└── <Collection>/
    └── <DocumentID>/
        └── symbol_crops/
            ├── symbol_00000.png
            ├── symbol_00001.png
            ...
```

> **Note:** The extracted symbols have **no labels** — connected-component analysis cannot determine which character a symbol represents.
>Labels are assigned later during GT building (see [05_gt_building.md](05_gt_building.md)).

> **Note on document style:** This extraction method works reliably only for  manuscripts written in a **detached style**, where symbols are well separated with minimal ligatures. For cursive or connected scripts a more sophisticated segmentation method would be needed upstream — the encoder and retrieval components are independent of the segmentation strategy.

---

## 1.3 Render Font Symbols as Images

Candidate alphabet symbols are rendered from Unicode fonts that visually approximate historical handwriting styles.

Save in the folder `data/fonts` the fonts you want to use to render the images. 
Prepare the list of character to render for each font and save them in the folder `data/Symbols_tables`. (In the current Repo you find the tables used in the paper.)

Then run the script:
Run:
```bash
python scripts/02_generate_font_symbols.py
```

Output:
```
data/symbols/from_font/
├── Symbols_images/          ← one folder per alphabet
│   ├── arabic01/
│   │   ├── ث.png
│   │   ├── ج.png
│   │   ...
│   ├── greek01/
│   ├── latin01/
│   ├── digits01/
│   ├── runic01/
│   ├── zodiac1/
│   └── ...
...
```

Each image filename encodes the Unicode character it represents, which serves as its label during training.

---

## 1.4 Prepare Training Data

The training data needs to be organised into two separate folders before calling `train_encoder`.

**Manuscript symbols (flat folder, no labels):**
```bash
python scripts/03a_prepare_dann_data.py
```
Output: `data/symbols/from_docs/extracted_symbols/`
```
extracted_symbols/
├── symbol_00000.png
├── symbol_00001.png
...
```

**Font symbols (organised by class):**
```bash
python scripts/03b_prepare_font_data.py
```
Output: `data/symbols/from_font/generated_symbols/`
```
generated_symbols/
├── 0/           ← class index (maps to a Unicode code point)
│   ├── font1_A.png
│   └── font2_A.png
├── 1/
│   ├── font1_B.png
│   └── font2_B.png
...
```

**For the SimCLR-only baseline** (all images in a single flat folder):
```bash
python scripts/03c_prepare_simclr_data.py
```
Output: `data/symbols/all/`

---

## Data Summary

After all preparation steps, your `data/` folder should look like:

```
data/
├── documents/                          ← raw manuscript pages
├── symbols/
│   ├── from_docs/
│   │   ├── symbol_annotations/         ← extracted symbol crops (with metadata)
│   │   └── extracted_symbols/          ← flat folder for DANN training
│   ├── from_font/
│   │   ├── Symbols_images/             ← rendered font images by alphabet
│   │   └── generated_symbols/          ← class-organised folder for DANN training
│   ├── manuscripts_alphabets/          ← query alphabets for retrieval (see Step 5)
│   └── all/                            ← flat folder for SimCLR-only training
```

---

**Next step →** [02_training.md](02_training.md)