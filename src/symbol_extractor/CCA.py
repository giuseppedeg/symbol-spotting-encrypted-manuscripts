"""
symbol_extractor/CCA.py
--------------------
Extract handwritten symbols from a binarized image using
Connected Component Analysis and export results as COCO JSON and PAP file.

Usage:
    python symbol_extractor.py --input page.png --output annotations.json [options]

Options:
    --input         Path to input binarized image (PNG/JPG/BMP/TIFF)
    --output_dir    Path to output directory
    --min-area      Minimum component area in pixels (default: 20)
    --max-area      Maximum component area in pixels (default: 50000)
    --min-aspect    Minimum aspect ratio w/h (default: 0.05)
    --max-aspect    Maximum aspect ratio w/h (default: 20.0)
    --merge         Enable nearby-component merging (for i-dots, diacritics, etc.)
    --merge-gap     Max pixel gap to merge components (default: 15)
    --visualize     Save a debug visualization image alongside the JSON
    --invert        Invert image before processing (if symbols are dark on light bg)
    --category      Category name for all symbols (default: "symbol")
    --save_symbols  Whether to extract symbol images into output_dir (as PNGs with padding) (default: False)
    --padding       Padding around each symbol when saving symbol images (in pixels) (default: 5)

"""

import json
import os
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from pap_maker.pap import create_pap
from tqdm import tqdm


# ---------------------------------------------------------------------------
# 1. Loading & preprocessing
# ---------------------------------------------------------------------------

def load_binary_image(path: str, invert: bool = True) -> np.ndarray:
    """
    Load image and ensure it is a strict binary (0/255) numpy array.
    CCA expects foreground=255, background=0.

    Parameters
    ----------
    path   : path to image file
    invert : if True, flip pixel values so dark-on-light becomes light-on-dark.
             Most handwriting scans are black ink on white paper, so invert=True
             is the default — symbols become white (255) on black (0).
    """
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Cannot open image: {path}")

    # Re-binarize robustly even if the file has intermediate gray values
    _, binary = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)

    if invert:
        binary = cv2.bitwise_not(binary)

    return binary


# ---------------------------------------------------------------------------
# 2. Connected Component Analysis
# ---------------------------------------------------------------------------

def run_cca(binary: np.ndarray):
    """
    Run CCA and return per-component stats.

    Returns
    -------
    num_labels : int  (includes background label 0)
    labels     : (H, W) label map
    stats      : (N, 5) array — CC_STAT_LEFT, CC_STAT_TOP, CC_STAT_WIDTH,
                                CC_STAT_HEIGHT, CC_STAT_AREA
    centroids  : (N, 2) array — (cx, cy) per component
    """
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        binary, connectivity=8
    )
    return num_labels, labels, stats, centroids


# ---------------------------------------------------------------------------
# 3. Filtering
# ---------------------------------------------------------------------------

def filter_components(stats, centroids, image_shape,
                      min_area=20, max_area=50000,
                      min_aspect=0.05, max_aspect=20.0):
    """
    Filter out noise, page borders, and degenerate components.

    Returns list of valid component indices (1-based, skipping background=0).
    """
    H, W = image_shape
    valid = []

    for idx in range(1, len(stats)):           # 0 is background
        x, y, w, h, area = stats[idx]

        # --- area gate ---
        if area < min_area or area > max_area:
            continue

        # --- aspect ratio gate ---
        aspect = w / h if h > 0 else 0
        if aspect < min_aspect or aspect > max_aspect:
            continue

        # --- boundary gate: skip components touching image edges ---
        # (usually stray artifacts from scanning margins)
        margin = 3
        if x <= margin or y <= margin or (x + w) >= (W - margin) or (y + h) >= (H - margin):
            continue

        valid.append(idx)

    return valid


# ---------------------------------------------------------------------------
# 4. Optional: merge nearby components
# ---------------------------------------------------------------------------

def merge_nearby_components(valid_indices, stats, gap=15):
    """
    Merge component bounding boxes that are within `gap` pixels of each other.
    Useful for symbols like 'i', '=', ':', or characters with diacritics that
    split into multiple disconnected blobs.

    Uses a simple union-find (disjoint set) approach on bounding-box proximity.

    Returns a list of merged bounding boxes as (x, y, w, h) tuples.
    """
    boxes = []
    for idx in valid_indices:
        x, y, w, h, _ = stats[idx]
        boxes.append([x, y, x + w, y + h])   # store as [x1,y1,x2,y2]

    if not boxes:
        return []

    # Union-Find
    parent = list(range(len(boxes)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i, j):
        parent[find(i)] = find(j)

    # Check all pairs — O(n²) but fine for typical page symbol counts (<5 000)
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            x1a, y1a, x2a, y2a = boxes[i]
            x1b, y1b, x2b, y2b = boxes[j]
            # Expand each box by gap/2 and test for overlap
            g = gap
            if (x1a - g <= x2b and x2a + g >= x1b and
                    y1a - g <= y2b and y2a + g >= y1b):
                union(i, j)

    # Collect groups → merge bounding boxes
    groups: dict[int, list] = {}
    for i, box in enumerate(boxes):
        root = find(i)
        groups.setdefault(root, []).append(box)

    merged = []
    for group_boxes in groups.values():
        x1 = min(b[0] for b in group_boxes)
        y1 = min(b[1] for b in group_boxes)
        x2 = max(b[2] for b in group_boxes)
        y2 = max(b[3] for b in group_boxes)
        merged.append((x1, y1, x2 - x1, y2 - y1))   # back to (x,y,w,h)

    return merged


# ---------------------------------------------------------------------------
# 5. Build COCO JSON
# ---------------------------------------------------------------------------

def build_coco(image_path: str, image_shape, bboxes, category_name="symbol") -> dict:
    """
    Build a minimal COCO-format dict.

    COCO bbox format: [x, y, width, height]  (top-left origin, pixel coords)
    """
    H, W = image_shape[:2]
    filename = Path(image_path).name

    coco = {
        "info": {
            "description": "Symbol bounding boxes extracted via CCA",
            "version": "1.0",
            "date_created": datetime.utcnow().isoformat() + "Z",
            "source_image": filename,
        },
        "licenses": [],
        "images": [
            {
                "id": 1,
                "file_name": filename,
                "width": W,
                "height": H,
            }
        ],
        "categories": [
            {
                "id": 1,
                "name": category_name,
                "supercategory": "symbol",
            }
        ],
        "annotations": [],
    }

    for ann_id, (x, y, w, h) in enumerate(bboxes, start=1):
        coco["annotations"].append({
            "id": ann_id,
            "image_id": 1,
            "category_id": 1,
            "bbox": [int(x), int(y), int(w), int(h)],
            "area": int(w * h),
            "segmentation": [],   # empty — bounding-box only
            "iscrowd": 0,
        })

    return coco


# ---------------------------------------------------------------------------
# 6. Visualization (debug)
# ---------------------------------------------------------------------------

def save_visualization(image_path: str, binary: np.ndarray, bboxes, out_path: str):
    """
    Draw bounding boxes on a grayscale copy and save as PNG.
    """
    # Convert binary back to BGR for colored bounding boxes
    vis = cv2.cvtColor(cv2.bitwise_not(binary), cv2.COLOR_GRAY2BGR)

    for (x, y, w, h) in bboxes:
        cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 120, 255), 1)

    cv2.imwrite(out_path, vis)

# ---------------------------------------------------------------------------
# 7. Save individual symbol crops
# ---------------------------------------------------------------------------
 
def save_symbol_crops(
    binary: np.ndarray,
    labels: np.ndarray,
    valid_indices: list,
    stats: np.ndarray,
    crops_dir: str,
    padding: int = 4,
    merged_bboxes: list | None = None,
) -> list[str]:
    """
    Save each detected symbol as an individual PNG image.
 
    Output images have:
      - White background  (255)
      - Black foreground  (0)   ← only the pixels belonging to this component
      - Optional padding  around the tight bounding box
 
    Two modes depending on whether merging was used:
 
    No-merge mode  (merged_bboxes is None)
    ----------------------------------------
    We have the full CCA label map, so we can isolate *exactly* the pixels
    of component `idx` via a binary mask.  Neighbouring strokes that happen
    to overlap the bounding box are blanked out — the crop contains only
    this component's pixels.
 
    Merge mode  (merged_bboxes is a list of (x,y,w,h))
    ---------------------------------------------------
    The merged box may span several original components.  We build the union
    mask of all original components that fall inside the merged box so that
    multi-part symbols (e.g. 'i', '=') are rendered completely while still
    excluding unrelated blobs outside the box.
 
    Parameters
    ----------
    binary        : foreground=255, background=0  (the processed binary image)
    labels        : CCA label map from cv2.connectedComponentsWithStats
    valid_indices : list of kept component indices (1-based)
    stats         : CCA stats array
    crops_dir     : output folder (created if absent)
    padding       : extra pixels added on every side of the bounding box
    merged_bboxes : if merge was used, list of (x,y,w,h) merged boxes;
                    None means no merging was done
 
    Returns
    -------
    List of saved file paths (one per symbol, same order as bboxes/annotations).
    """
    Path(crops_dir).mkdir(parents=True, exist_ok=True)
    H, W = binary.shape
    saved_paths = []
 
    if merged_bboxes is None:
        # ── No-merge path: one crop per valid CCA component ──────────────────
        for ann_id, idx in enumerate(valid_indices, start=1):
            x, y, w, h, _ = stats[idx]
 
            # Isolate only this component's pixels using the label map
            mask = (labels == idx).astype(np.uint8) * 255   # 255 where this CC
 
            # Clamp padded ROI to image bounds
            x1 = max(x - padding, 0)
            y1 = max(y - padding, 0)
            x2 = min(x + w + padding, W)
            y2 = min(y + h + padding, H)
 
            crop_mask = mask[y1:y2, x1:x2]   # foreground=255 on black bg
 
            # Convert to white-background / black-foreground
            symbol_img = cv2.bitwise_not(crop_mask)   # invert: fg→0, bg→255
 
            fname = f"symbol_{ann_id:05d}.png"
            fpath = str(Path(crops_dir) / fname)
            cv2.imwrite(fpath, symbol_img)
            saved_paths.append(fpath)
 
    else:
        # ── Merge path: one crop per merged bounding box ──────────────────────
        # Build a set of valid label indices for fast membership test
        valid_set = set(valid_indices)
 
        for ann_id, (x, y, w, h) in enumerate(merged_bboxes, start=1):
            # Clamp padded ROI to image bounds
            x1 = max(x - padding, 0)
            y1 = max(y - padding, 0)
            x2 = min(x + w + padding, W)
            y2 = min(y + h + padding, H)
 
            # Crop the label map to this region
            label_crop = labels[y1:y2, x1:x2]
 
            # Union mask: keep only labels that are in our valid set
            # (avoids including noise blobs that happen to be inside the box)
            union_mask = np.zeros_like(label_crop, dtype=np.uint8)
            for lbl in np.unique(label_crop):
                if lbl in valid_set:
                    union_mask[label_crop == lbl] = 255
 
            # Convert to white-background / black-foreground
            symbol_img = cv2.bitwise_not(union_mask)
 
            fname = f"symbol_{ann_id:05d}.png"
            fpath = str(Path(crops_dir) / fname)
            cv2.imwrite(fpath, symbol_img)
            saved_paths.append(fpath)
 
    return saved_paths

# ---------------------------------------------------------------------------
# 8. Main pipeline
# ---------------------------------------------------------------------------

def extract_symbols(
    input_path: str,
    output_dir: str,
    min_area: int = 20,
    max_area: int = 50000,
    min_aspect: float = 0.05,
    max_aspect: float = 20.0,
    merge: bool = False,
    merge_gap: int = 15,
    visualize: bool = False,
    invert: bool = True,
    category: str = "symbol",
    make_pap: bool = False,
    save_symbols: bool = False,
    padding: int = 5,
) -> dict:
    binary = load_binary_image(input_path, invert=invert)

    num_labels, labels, stats, centroids = run_cca(binary)

    valid = filter_components(
        stats, centroids, binary.shape,
        min_area=min_area, max_area=max_area,
        min_aspect=min_aspect, max_aspect=max_aspect,
    )

    merged_bboxes = None
    if merge:
        merged_bboxes = merge_nearby_components(valid, stats, gap=merge_gap)
        bboxes = merged_bboxes
    else:
        bboxes = [(stats[i][0], stats[i][1], stats[i][2], stats[i][3])
                  for i in valid]

    coco = build_coco(input_path, binary.shape, bboxes, category_name=category)

    # Save
    os.makedirs(output_dir, exist_ok=True)

    # Extract symbols images
    if save_symbols:
        crops_dir = Path(output_dir) / "symbol_crops"
        saved = save_symbol_crops(
            binary=binary,
            labels=labels,
            valid_indices=valid,
            stats=stats,
            crops_dir=crops_dir,
            padding=padding,
            merged_bboxes=merged_bboxes,
        )
        
        # add reference to JSON annotations
        for ann, fpath in zip(coco["annotations"], saved):
            ann["file_name"] = Path(fpath).name
    
    # save COCO JSON
    output_path = Path(output_dir) / f"{Path(input_path).stem}.json"
    with open(output_path, "w") as f:
        json.dump(coco, f, indent=2)

    # save PAP file
    if make_pap:
        create_pap(
            image_path=input_path,
            annotation_path=output_path
        )

    # save visualization
    if visualize:
        vis_path = Path(output_dir) / f"{Path(input_path).stem}_viz.png"
        save_visualization(input_path, binary, bboxes, vis_path)
    return coco


