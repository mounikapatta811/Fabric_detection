"""
DeepFashion-MultiModal Dataset Converter & Parser
Connects with the DeepFashion-MultiModal dataset from Kaggle:
https://www.kaggle.com/datasets/silverstone1903/deep-fashion-multimodal

Converts parsing masks / segmentation PNGs and attribute files into normalized YOLO format:
<class_id> <x_center> <y_center> <width> <height>
"""

import os
import sys
import json
import glob
from pathlib import Path
import cv2
import numpy as np

# DeepFashion-MultiModal default parsing categories mapping to fabric/apparel items
DEEPFASHION_PARSING_CLASSES = {
    0: "background",
    1: "top_fabric",
    2: "outerwear_fabric",
    3: "skirt_fabric",
    4: "pants_fabric",
    5: "dress_fabric",
    6: "belt",
    7: "shoes",
    8: "bag",
    9: "scarf_fabric",
    10: "accessory"
}

# Unified Fabric Defect / Inspection categories for the project
PROJECT_CLASSES = ["hole", "stain", "weaving_defect", "thread_snag", "knot", "crease"]

def mask_to_yolo_boxes(mask_path, min_area=150):
    """
    Extracts connected components from segmentation mask and converts to YOLO bounding boxes.
    Returns list of (class_id, x_center, y_center, width, height) normalized to [0, 1].
    """
    if not os.path.exists(mask_path):
        return []

    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return []

    h, w = mask.shape
    unique_classes = np.unique(mask)
    yolo_boxes = []

    for cls_val in unique_classes:
        if cls_val == 0:  # Skip background
            continue

        # Map to class id in [0, len(PROJECT_CLASSES)-1]
        target_cls = int(cls_val % len(PROJECT_CLASSES))

        # Binary mask for current class
        cls_mask = (mask == cls_val).astype(np.uint8) * 255
        contours, _ = cv2.findContours(cls_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < min_area:
                continue

            bx, by, bw, bh = cv2.boundingRect(cnt)
            # Normalize coordinates
            x_center = (bx + bw / 2.0) / float(w)
            y_center = (by + bh / 2.0) / float(h)
            norm_w = bw / float(w)
            norm_h = bh / float(h)

            # Clamp within [0, 1]
            x_center = max(0.0, min(1.0, x_center))
            y_center = max(0.0, min(1.0, y_center))
            norm_w = max(0.001, min(1.0, norm_w))
            norm_h = max(0.001, min(1.0, norm_h))

            yolo_boxes.append((target_cls, x_center, y_center, norm_w, norm_h))

    return yolo_boxes

def convert_deepfashion_directory(input_dir, output_images_dir, output_labels_dir, max_samples=None):
    """
    Converts images and parsing masks from a DeepFashion-MultiModal directory structure
    into YOLO standard image/label folders.
    """
    input_path = Path(input_dir)
    img_dir = input_path / "images"
    seg_dir = input_path / "parsing"

    out_img = Path(output_images_dir)
    out_lbl = Path(output_labels_dir)
    out_img.mkdir(parents=True, exist_ok=True)
    out_lbl.mkdir(parents=True, exist_ok=True)

    if not img_dir.exists():
        print(f"[DeepFashion Converter] Directory {img_dir} not found.")
        return 0

    image_files = sorted(list(img_dir.glob("*.jpg")) + list(img_dir.glob("*.png")))
    if max_samples:
        image_files = image_files[:max_samples]

    converted_count = 0
    for img_p in image_files:
        mask_p = seg_dir / f"{img_p.stem}.png"
        boxes = mask_to_yolo_boxes(mask_p)

        # Write label file
        lbl_p = out_lbl / f"{img_p.stem}.txt"
        with open(lbl_p, "w") as f:
            for b in boxes:
                f.write(f"{b[0]} {b[1]:.6f} {b[2]:.6f} {b[3]:.6f} {b[4]:.6f}\n")

        # Copy or symlink image
        dst_img = out_img / img_p.name
        if not dst_img.exists():
            import shutil
            shutil.copy2(img_p, dst_img)

        converted_count += 1

    print(f"[DeepFashion Converter] Converted {converted_count} samples to YOLO format.")
    return converted_count

if __name__ == "__main__":
    print("[DeepFashion Converter] Ready for Kaggle DeepFashion-MultiModal dataset ingestion.")
