# Step 5 — Ground Truth Building

This guide describes how to build the evaluation ground truth (GT) that associates each manuscript symbol with the font alphabet characters it
visually matches.

Building the GT is a **semi-manual process** assisted by three interactive browser-based tools in the `html_tools/` folder. The process takes advantage of the fact that visually similar symbols can be grouped (clustered) together, so that a label needs to be assigned only once per cluster rather than once per image.

---

## Overview

```
Step 1 → Generate font image list JSON         (script)
Step 2 → Generate manuscript symbol list JSON  (script)
Step 3 → Cluster similar manuscript symbols    (HTML tool: gt_clusterer.html)
Step 4 → Assign labels to clusters             (HTML tool: gt_builder.html)
Step 5 → Build query alphabet folders          (script)
```

---

## 5.1 Generate the Font Image List

Create a JSON listing all font-rendered alphabet images:

```bash
python scripts/11_gt_make_font_list.py
```

Output: `data/symbols/font_images.json`

```json
{
  "font_alphabets": [
    {"id": 0, "name": "arabic01"},
    {"id": 1, "name": "greek01"},
    ...
  ],
  "font_images": [
    {
      "file_name": "ث.png",
      "file_path": "data/symbols/from_font/Symbols_images/arabic01/ث.png",
      "label": "ث",
      "alphabet_id": 0
    },
    ...
  ]
}
```

---

## 5.2 Generate the Manuscript Symbol List

Create a JSON listing all extracted manuscript symbols (without labels):

```bash
python scripts/12_gt_make_symbol_list.py
```

Output: `data/symbols/from_docs/symbols.json`

```json
{
  "images": [
    {
      "file_name": "symbol_00001.png",
      "file_path": "data/symbols/from_docs/.../symbol_00001.png",
      "labels": [],
      "document": "112",
      "collection": "ASV",
      "cluster_id": null
    },
    ...
  ]
}
```

The `labels` field is empty at this stage — it will be populated in Step 5.4.

---

## 5.3 Cluster Similar Manuscript Symbols

Open the clustering tool in your browser:

```
html_tools/gt_clusterer.html
```

**How to use:**
1. Load `data/symbols/from_docs/symbols.json`
2. For each document, the tool displays all extracted symbols as a grid
3. Click to select symbols that represent the same character — they form a cluster
4. Symbols in the same cluster will share the same label in the next step
5. Export the updated JSON when done

The output adds a `cluster_id` field to each symbol:

```json
{
  "file_name": "symbol_00001.png",
  "labels": [],
  "cluster_id": 6,
  ...
}
```

> **Tip:** Start with the most frequent symbols — they appear many times and grouping them first makes a big dent in the total labelling effort.

---

## 5.4 Assign Labels to Clusters

Open the GT builder tool in your browser:

```
html_tools/gt_builder.html
```

**How to use:**
1. Load the clustered JSON from Step 5.3
2. Load the font image list JSON from Step 5.1 (optional but recommended)
3. For each cluster, assign the matching font characters as positive labels
   — e.g. cluster of `O`-shaped symbols → label with `latin/O`, `digits/0`, `greek/Ο`
4. Mark clusters with no matching font character as `negative`
5. Export the completed GT JSON

Output: `data/symbols/from_docs/symbols_clustered_labelled.json`

```json
{
  "created": "2026-04-24T19:59:26.274Z",
  "total_clusters": 403,
  "labeled_clusters": 297,
  "negative_clusters": 14,
  "cluster_summary": {
    "ASV::112::6": {
      "collection": "ASV",
      "document": "112",
      "cluster_id": 6,
      "size": 62,
      "labels": ["digits01/symbol_005_6", "digits02/symbol_005_6"],
      "negative": false
    }
  },
  "images": [
    {
      "file_name": "symbol_00001.png",
      "labels": ["digits01/symbol_005_6", "digits02/symbol_005_6"],
      "cluster_id": 6,
      "negative": false,
      "cluster_labeled": true
    },
    ...
  ]
}
```

This is the **final GT file** used by the evaluation scripts.

---

## 5.5 Build Query Alphabet Folders

From the GT file, extract the per-collection query alphabets used in retrieval:

```bash
python scripts/13_gt_collection_alphabet.py
```

Output: `data/symbols/manuscripts_alphabets/`

```
manuscripts_alphabets/
├── ASV/
│   ├── digits01_symbol_005_6.png
│   ├── digits02_symbol_005_6.png
│   ...
├── Copiale/
├── Borg/
...
```

These per-collection alphabets contain only the font symbols that actually appear in each manuscript — used as queries in the main retrieval experiments.

---

## Notes on the GT Process

**How long does it take?**
With our dataset of ~15,000 extracted symbols across 14 pages, the full GT building took approximately 8–10 hours of manual labelling spread across multiple sessions. The clustering step (5.3) reduces the total effort significantly — ~15,000 images organised into ~400 clusters means you only need to assign labels 400 times instead of 15,000.

**Can I evaluate without a GT?**
Yes — the HTML reporter (`html_tools/reporter.html`) allows manual labelling of retrieval results directly. For each query, retrieved images can be marked as correct/incorrect on the fly. This is useful for quick qualitative  evaluation but does not scale to full quantitative benchmarking.

---

← **Previous step:** [04_evaluation.md](04_evaluation.md)