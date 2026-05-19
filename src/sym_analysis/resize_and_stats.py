import os
import sys
import argparse
import csv
import math
from statistics import median

from PIL import Image
import numpy as np


def find_image_files(root):
    exts = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
    for dirpath, _, filenames in os.walk(root):
        for fn in filenames:
            if os.path.splitext(fn.lower())[1] in exts:
                yield os.path.join(dirpath, fn)


def load_image(path):
    try:
        im = Image.open(path).convert("RGB")
        return im
    except Exception:
        return None


def estimate_background_color(im):
    # sample 4 corners and take median
    arr = np.array(im.convert("L"), dtype=np.uint8)
    h, w = arr.shape
    samples = []
    pad = max(1, min(h, w) // 10)
    corners = [arr[0:pad, 0:pad], arr[0:pad, w-pad:w], arr[h-pad:h, 0:pad], arr[h-pad:h, w-pad:w]]
    for c in corners:
        samples.append(np.median(c))
    med = np.median(samples)
    return 255 if med > 127 else 0


def content_bbox(im, bg_thresh=240):
    # Return bbox of content (non-background). If no content found, return full image bbox.
    gray = np.array(im.convert("L"), dtype=np.uint8)
    # initial mask: pixels darker than threshold
    mask = gray < bg_thresh
    if not mask.any():
        # fallback to mean-based threshold
        thr = int(np.clip(gray.mean() - 10, 1, 254))
        mask = gray < thr
    if not mask.any():
        return 0, 0, im.width, im.height
    rows = np.any(mask, axis=1)
    cols = np.any(mask, axis=0)
    y0, y1 = np.where(rows)[0][[0, -1]]
    x0, x1 = np.where(cols)[0][[0, -1]]
    return int(x0), int(y0), int(x1) + 1, int(y1) + 1


def compute_stats(paths, sample_limit=None):
    """Compute stats for a list of image paths. Returns a list of dicts with keys: path, orig_w, orig_h, content_w, content_h, aspect, bg.
    
    If sample_limit is set, only process up to that many images (useful for quick tests).
        
    arguments:
        paths: list of image file paths
        sample_limit: optional int, max number of images to process for stats
    """
    stats = []
    for i, p in enumerate(paths):
        if sample_limit and i >= sample_limit:
            break
        im = load_image(p)
        if im is None:
            continue
        ow, oh = im.width, im.height
        x0, y0, x1, y1 = content_bbox(im)
        cw, ch = x1 - x0, y1 - y0
        ar = cw / ch if ch > 0 else 0
        bg = estimate_background_color(im)
        stats.append({
            "path": p,
            "orig_w": ow,
            "orig_h": oh,
            "content_w": cw,
            "content_h": ch,
            "aspect": ar,
            "bg": int(bg),
        })
    return stats


def choose_target_size(stats, method="median", min_size=32, round_to=8, scale_up_limit=4.0):
    if not stats:
        return (min_size, min_size)
    ws = [s["content_w"] for s in stats if s["content_w"] > 0]
    hs = [s["content_h"] for s in stats if s["content_h"] > 0]
    if not ws or not hs:
        return (min_size, min_size)
    if method == "median":
        tw = int(median(ws))
        th = int(median(hs))
    else:
        tw = int(sum(ws) / len(ws))
        th = int(sum(hs) / len(hs))
    tw = max(min_size, tw)
    th = max(min_size, th)
    # round to nearest multiple
    tw = int(math.ceil(tw / round_to) * round_to)
    th = int(math.ceil(th / round_to) * round_to)
    return (tw, th)


def resize_preserve_aspect_and_pad(im, target_size, bg_color=255, margin=0.05):
    x0, y0, x1, y1 = content_bbox(im)
    content = im.crop((x0, y0, x1, y1)) if (x1 - x0 and y1 - y0) else im
    tw, th = target_size
    cw, ch = content.width, content.height
    if cw == 0 or ch == 0:
        # nothing to do
        out = Image.new("RGB", (tw, th), color=(bg_color, bg_color, bg_color))
        return out
    # apply margin
    m = int(min(tw, th) * margin)
    avail_w = max(1, tw - 2 * m)
    avail_h = max(1, th - 2 * m)
    scale = min(avail_w / cw, avail_h / ch)
    new_w = max(1, int(round(cw * scale)))
    new_h = max(1, int(round(ch * scale)))
    resized = content.resize((new_w, new_h), resample=Image.BICUBIC)
    canvas = Image.new("RGB", (tw, th), color=(bg_color, bg_color, bg_color))
    x = (tw - new_w) // 2
    y = (th - new_h) // 2
    canvas.paste(resized, (x, y))
    return canvas


   

if __name__ == "__main__":

    output_dir = "data/extracted_symbols_all"
    input_dir = "data/extracted_symbols_cca"
    target_size = (64, 64)  # or None -> (48, 48)

    output_dir = "data/extracted_symbols_all2"
    input_dir = "data/extracted_symbols_all"
    target_size = None  # or None -> (48, 48)

    os.makedirs(output_dir, exist_ok=True)
    paths = list(find_image_files(input_dir))
    
    print("computing size statistics...")
    stats = compute_stats(paths)

    if target_size is None:
        target_size = choose_target_size(stats)
    print(f"chosen target size: {target_size[0]}x{target_size[1]}")

    # write stats header
    csv_path = os.path.join(output_dir, "stats.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["path", "orig_w", "orig_h", "content_w", "content_h", "aspect", "bg", "out_path"])
        writer.writeheader()
        for i, s in enumerate(stats):
            src = s["path"]
            out_name = os.path.basename(src)
            out_path = os.path.join(output_dir, out_name)
            if os.path.exists(out_path):
                s_out = s.copy()
                s_out["out_path"] = out_path
                writer.writerow(s_out)
                continue
            im = load_image(src)
            if im is None:
                continue
            bg = s.get("bg", 255)
            out_im = resize_preserve_aspect_and_pad(im, target_size, bg_color=bg)
            try:
                out_im.save(out_path)
            except Exception:
                # fallback to PNG
                out_path = os.path.splitext(out_path)[0] + ".png"
                out_im.save(out_path)
            s_out = s.copy()
            s_out["out_path"] = out_path
            writer.writerow(s_out)
    
    print("done")
