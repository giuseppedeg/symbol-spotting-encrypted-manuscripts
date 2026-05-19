from tqdm import tqdm
from pathlib import Path
from src.symbol_extractor.CCA import extract_symbols


if __name__ == "__main__":
    input_dir = "/home/gdegregorio/Desktop/work_in_progress/symbol_spotting/data/documents_ok/binarized"
    output_dir = "data/symbols/from_docs/symbol_annotations"
    min_area = 50               # min component area (px²)
    max_area = 50000            # max component area (px²)    
    min_aspect = 0.05           # min aspect ratio (w/h)
    max_aspect = 20.0           # max aspect ratio (w/h)
    merge = False               # whether to merge nearby components (e.g. i-dots, diacritics)
    merge_gap = 15              # max pixel gap to merge components (if merge=True)
    visualize = True            # Saving debug visualization image with bounding boxes drawn
    invert = True               # whether to invert image before processing (if symbols are dark on light bg)
    category = "symbol"         # category name for all symbols in COCO JSON (default: "symbol")
    make_pap = True             # whether to create a PAP file alongside the JSON (for use with pap-maker)   
    save_symbols = True         # whether to extract symbol images into output_dir (as PNGs with padding)
    padding = 5                 # padding around each symbol when saving symbol images (in pixels)    

    # image extensions
    extensions = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
    
    files = [f for f in Path(input_dir).rglob("*") if f.suffix.lower() in extensions]

    for input_path in tqdm(files):
            
            relative_path = input_path.relative_to(input_dir)
            
            output_path = Path(output_dir) / relative_path.parent /f"{relative_path.stem}"

            extract_symbols(
                input_path=input_path,
                output_dir=output_path,
                min_area=min_area,
                max_area=max_area,
                min_aspect=min_aspect,
                max_aspect=max_aspect,
                merge=merge,
                merge_gap=merge_gap,
                visualize=visualize,
                invert=invert,
                category=category,
                make_pap=make_pap,
                save_symbols=save_symbols, 
                padding=padding,
            )