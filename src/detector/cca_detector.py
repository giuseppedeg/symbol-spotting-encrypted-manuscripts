import os
import cv2
import numpy as np
import json


def extract_symbols_with_cca(document_path, output_dir, min_area=50, max_area=2500, min_h=10, min_w=10, max_h=1000, max_w=1000,padding=2):
    """
    Extracts symbols from a binarized document image using Connected Component Analysis.
    Assumes black symbols on a white background.

    Args:
        document_path (str): Path to the binarized image file.
        output_dir (str): Directory to save the cropped symbol images.
        min_area (int): Minimum pixel area to be considered a symbol.
        max_area (int): Maximum pixel area to be considered a symbol.
        min_h (int): Minimum height for a component to be considered a symbol.
        min_w (int): Minimum width for a component to be considered a symbol.
        padding (int): Padding to add around the cropped symbol.
    """
    if not os.path.exists(document_path):
        print(f"Error: Document not found at {document_path}")
        return

    os.makedirs(output_dir, exist_ok=True)

    # Load image in grayscale
    img = cv2.imread(document_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        print(f"Error: Could not read image at {document_path}")
        return

    # Invert the image: connectedComponentsWithStats finds white objects on black background
    _, thresh = cv2.threshold(img, 128, 255, cv2.THRESH_BINARY_INV)

    # Perform CCA and get stats
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(thresh, 8, cv2.CV_32S)

    saved_count = 0
    # Start from 1 to skip the background label (0)
    for i in range(1, num_labels):
        x, y, w, h, area = stats[i]
        if area > min_area and area < max_area and min_w < w < max_w and min_h < h < max_h:
            # Create a mask for the current component (white component on black background).
            component_mask = (labels == i).astype(np.uint8) * 255
            
            # Invert it to get a black component on a white background.
            component_img = cv2.bitwise_not(component_mask)

            crop = component_img[max(0, y - padding):min(img.shape[0], y + h + padding), max(0, x - padding):min(img.shape[1], x + w + padding)]
            cv2.imwrite(os.path.join(output_dir, f"symbol_{saved_count:05d}.png"), crop)
            saved_count += 1
            
    print(f"Extracted and saved {saved_count} symbols to {output_dir}")


def predict_document(document_path, output_dir, save_annotated_image=True, min_area=50, max_area=2500, min_h=10, min_w=10, max_h=1000, max_w=1000):
    """
    Runs CCA extraction, generates COCO JSON results with bounding boxes of all extracted symbols,
    and optionally generates an image with the bounding boxes of the predictions.

    Args:
        document_path (str): Path to the binarized image file.
        output_dir (str): Directory to save the JSON and annotated image.
        save_annotated_image (bool): If True, saves an image with bounding boxes.
        min_area (int): Minimum pixel area to be considered a symbol.
        max_area (int): Maximum pixel area to be considered a symbol.
        min_h (int): Minimum height for a component to be considered a symbol.
        min_w (int): Minimum width for a component to be considered a symbol.
    """
    if not os.path.exists(document_path):
        print(f"Error: Document not found at {document_path}")
        return None

    os.makedirs(output_dir, exist_ok=True)

    # Load image in color to draw on, but process in grayscale
    img = cv2.imread(document_path)
    if img is None:
        print(f"Error: Could not read image at {document_path}")
        return None
    gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Invert the image: connectedComponentsWithStats finds white objects on black background
    _, thresh = cv2.threshold(gray_img, 128, 255, cv2.THRESH_BINARY_INV)

    # Perform CCA and get stats
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(thresh, 8, cv2.CV_32S)

    coco_output = {"images": [], "annotations": [], "categories": []}

    h, w, _ = img.shape
    coco_output["images"].append({"id": 1, "width": w, "height": h, "file_name": os.path.basename(document_path)})
    coco_output["categories"].append({"id": 1, "name": "symbol", "supercategory": "symbol"})

    annotation_id = 1
    # Start from 1 to skip the background label (0)
    for i in range(1, num_labels):
        x, y, w_comp, h_comp, area = stats[i]
        if area > min_area and area < max_area and min_w < w_comp < max_w and min_h < h_comp < max_h:
            bbox_coco = [int(x), int(y), int(w_comp), int(h_comp)]
            coco_output["annotations"].append({
                "id": annotation_id,
                "image_id": 1,
                "category_id": 1,
                "bbox": bbox_coco,
                "area": float(area),
                "iscrowd": 0,
                "score": 1.0
            })
            annotation_id += 1

            if save_annotated_image:
                cv2.rectangle(img, (x, y), (x + w_comp, y + h_comp), (0, 255, 0), 2)

    base_name, _ = os.path.splitext(os.path.basename(document_path))

    if save_annotated_image:
        output_image_path = os.path.join(output_dir, f"{base_name}_annotated.png")
        cv2.imwrite(output_image_path, img)
        print(f"Saved annotated image to {output_image_path}")

    json_path = os.path.join(output_dir, f"{base_name}.json")
    with open(json_path, 'w') as f:
        json.dump(coco_output, f, indent=4)
    print(f"Saved COCO JSON to {json_path}")

    return json_path



if __name__ == "__main__":
    ### Example CCA Extraction 
    print("\n--- Running CCA Extraction ---")
    
    ##ASV
    # cca_test_doc = "data/documents/Binarized/ASV/sauvola/ASV_112.png"
    # cca_test_doc = "data/documents/Binarized/ASV/sauvola/ASV_114.png"
    # min_area=200
    # max_area=2500
    # min_h=10
    # min_w=10
    # max_h=1000
    # max_w=1000
    
    ## Copiale
    # cca_test_doc = "data/documents/Binarized/Copiale/sauvola/Copiale_095.png"
    # cca_test_doc = "data/documents/Binarized/Copiale/sauvola/Copiale_076.png"  
    # min_area=200
    # max_area=2500
    # min_h=40
    # min_w=10
    # max_h=1000
    # max_w=1000
    
    ## Ramanacoil
    # cca_test_doc = "data/documents/Binarized/Ramanacoil/sauvola/ramanacoil_6975.png"  
    # cca_test_doc = "data/documents/Binarized/Ramanacoil/sauvola/ramanacoil_6985.png"  
    # min_area=200
    # max_area=2500
    # min_h=10
    # min_w=10
    # max_h=1000
    # max_w=100

    ## Runic
    # cca_test_doc = "data/documents/Binarized/runicus/otsu/runicus_page30.png"  
    # cca_test_doc = "data/documents/Binarized/runicus/otsu/runicus_page97.png"  
    # min_area=200
    # max_area=5000
    # min_h=50
    # min_w=10
    # max_h=1000
    # max_w=500
    
    ## Vatican
    # cca_test_doc = "data/documents/Binarized/vatican1/sauvola/Segr._Stato_Francia_4_1_220r_out.jpg"  
    # #cca_test_doc = "data/documents/Binarized/vatican1/sauvola/Segr._Stato_Francia_4_1_220v_out.jpg"  
    # min_area=100
    # max_area=2500
    # min_h=10
    # min_w=10
    # max_h=1000
    # max_w=500
    
    ## Zodiac
    cca_test_doc = "data/documents/Binarized/Zodiac/sauvola/zodaic_z340.png"  
    # cca_test_doc = "data/documents/Binarized/Zodiac/sauvola/zodaic_z408-1.png"  
    # cca_test_doc = "data/documents/Binarized/Zodiac/sauvola/zodaic_z408-2.png"  
    min_area=5
    max_area=5000
    min_h=5
    min_w=5
    max_h=1000
    max_w=500




    print("\n--- Running CCA Prediction ---")
    if os.path.exists(cca_test_doc):
        ## TEST PARAMS
        predict_document(
            cca_test_doc,
            "output/predictions_cca",
            save_annotated_image=True,
            min_area=min_area,
            max_area=max_area,
            min_h=min_h,
            min_w=min_w,
            max_h=max_h,
            max_w=max_w
        )

        # EXTRACT
        extract_symbols_with_cca(
            cca_test_doc,
            f"data/extracted_symbols_cca/{os.path.basename(cca_test_doc).split('.')[0]}",
            min_area=min_area,
            max_area=max_area,
            min_h=min_h,
            min_w=min_w,
            max_h=max_h,
            max_w=max_w,
        )
