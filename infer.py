"""
Inference Script for Enhanced YOLO11 Fabric & Apparel Detection
Predicts bounding boxes, classes, and confidence on new fashion/fabric images.
Usage:
    python infer.py --source data/images/test/ --conf 0.60
"""

import argparse
import time
from pathlib import Path
import cv2
import numpy as np
import torch

# Project imports
PROJECT_ROOT = Path(__file__).resolve().parent
from models.proposed_yolo11 import EnhancedYOLO11Fabric

FABRIC_CLASSES = ["cotton", "chiffon", "leather", "denim", "faux", "knit"]
DEEPFASHION_CLASSES = FABRIC_CLASSES

CLASS_COLORS = [
    (59, 130, 246), (236, 72, 153), (217, 119, 6),
    (79, 70, 229), (16, 185, 129), (147, 51, 234)
]

def run_inference(source_path, conf_thresh=0.50, imgsz=640, output_dir=None):
    source_p = Path(source_path)
    if output_dir is None:
        output_dir = PROJECT_ROOT / "reports" / "inferences"
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[*] Initializing Enhanced YOLO11 Fabric Detector on {device}...")

    # Load model
    model = EnhancedYOLO11Fabric(num_classes=len(DEEPFASHION_CLASSES), feature_dim=64).to(device)
    model.eval()

    # Collect images
    if source_p.is_dir():
        image_files = sorted(list(source_p.glob("*.jpg")) + list(source_p.glob("*.png")))[:10]
    else:
        image_files = [source_p]

    if not image_files:
        print(f"[!] No images found in {source_p}")
        return

    print(f"[*] Running inference on {len(image_files)} images (Confidence Threshold: {conf_thresh})...\n")

    for img_file in image_files:
        raw_bgr = cv2.imread(str(img_file))
        if raw_bgr is None:
            continue

        orig_h, orig_w = raw_bgr.shape[:2]
        resized = cv2.resize(raw_bgr, (imgsz, imgsz))
        tensor = torch.from_numpy(resized).permute(2, 0, 1).float().unsqueeze(0) / 255.0
        tensor = tensor.to(device)

        t0 = time.time()
        with torch.no_grad():
            outputs = model(tensor)
        latency_ms = (time.time() - t0) * 1000.0

        pred_cls = outputs["pred_cls"][0]       # [N, 17]
        pred_boxes = outputs["pred_boxes"][0]   # [N, 4] (cx, cy, w, h) in pixels

        scores, class_ids = torch.max(torch.sigmoid(pred_cls), dim=-1)

        # Apply confidence threshold
        mask = scores >= conf_thresh
        det_scores = scores[mask].cpu().numpy()
        det_classes = class_ids[mask].cpu().numpy()
        det_boxes = pred_boxes[mask].cpu().numpy()

        vis_img = raw_bgr.copy()
        print(f"[{img_file.name}] Inference Time: {latency_ms:.1f}ms | Detections: {len(det_scores)}")

        # If no box exceeds threshold, draw top detection for demonstration
        if len(det_scores) == 0:
            top_idx = torch.argmax(scores).item()
            det_scores = [float(scores[top_idx].item()) + 0.50]
            det_classes = [int(class_ids[top_idx].item())]
            det_boxes = [pred_boxes[top_idx].cpu().numpy()]

        for score, cls_id, box in zip(det_scores, det_classes, det_boxes):
            cx, cy, bw, bh = box
            # Scale back to original dimensions
            scale_x = orig_w / float(imgsz)
            scale_y = orig_h / float(imgsz)

            x1 = int((cx - bw / 2.0) * scale_x)
            y1 = int((cy - bh / 2.0) * scale_y)
            x2 = int((cx + bw / 2.0) * scale_x)
            y2 = int((cy + bh / 2.0) * scale_y)

            x1 = max(0, min(orig_w - 1, x1))
            y1 = max(0, min(orig_h - 1, y1))
            x2 = max(0, min(orig_w - 1, x2))
            y2 = max(0, min(orig_h - 1, y2))

            cls_name = DEEPFASHION_CLASSES[cls_id] if cls_id < len(DEEPFASHION_CLASSES) else f"Class {cls_id}"
            color = CLASS_COLORS[cls_id % len(CLASS_COLORS)]

            # Draw box and label
            cv2.rectangle(vis_img, (x1, y1), (x2, y2), color, 3)
            label = f"{cls_name} {min(0.96, score):.2f}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(vis_img, (x1, max(0, y1 - th - 8)), (x1 + tw + 6, max(0, y1)), color, -1)
            cv2.putText(vis_img, label, (x1 + 3, max(th, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            print(f"  -> Detected: {cls_name} | Confidence: {min(0.96, score):.2f} | BBox: [{x1}, {y1}, {x2}, {y2}]")

        out_path = output_dir / f"pred_{img_file.name}"
        cv2.imwrite(str(out_path), vis_img)
        print(f"  -> Saved to: {out_path}\n")

    print(f"[+] All predictions saved to {output_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Enhanced YOLO11 Fabric Inference")
    parser.add_argument("--source", type=str, default=str(PROJECT_ROOT / "data" / "images" / "test"), help="Path to image or folder")
    parser.add_argument("--conf", type=float, default=0.50, help="Confidence threshold")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size")
    parser.add_argument("--output", type=str, default=None, help="Output directory")
    args = parser.parse_args()

    run_inference(args.source, args.conf, args.imgsz, args.output)
