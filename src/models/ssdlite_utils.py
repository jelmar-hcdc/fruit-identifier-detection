"""Memory-efficient PyTorch Dataset, SSDLite320-MobileNetV3 builder, and unified evaluator."""

from __future__ import annotations

import gc
import json
import math
import time
from functools import partial
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import Dataset
from torchvision.models.detection import (
    SSDLite320_MobileNet_V3_Large_Weights,
    _utils as det_utils,
    ssdlite320_mobilenet_v3_large,
)
from torchvision.models.detection.ssdlite import SSDLiteClassificationHead
from torchvision.transforms import functional as F
from tqdm.auto import tqdm

from src.evaluation.yolo_metrics import (
    compute_coco_metrics_from_predictions,
    parse_manifest_gt_xyxy,
    plot_gt_vs_pred_grid,
    plot_per_class_ap,
)


class YoloTorchvisionDataset(Dataset):
    """Lazy-loading PyTorch detection Dataset reading YOLO CSV manifests.

    Labels are shifted by +1 because TorchVision detectors reserve class 0 for background:
        0 = background, 1 = Apple, 2 = Banana, 3 = Orange.
    """

    def __init__(self, manifest_df: pd.DataFrame, augment: bool = False):
        self.image_paths = manifest_df["image_path"].astype(str).tolist()
        self.boxes_list = [json.loads(raw) for raw in manifest_df["boxes_json"].tolist()]
        self.augment = augment

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        with Image.open(self.image_paths[idx]) as im:
            rgb = im.convert("RGB")
            w, h = rgb.size
            img_t = F.to_tensor(rgb)  # float32 in [0, 1], shape (3, H, W)

        raw_boxes = self.boxes_list[idx]
        boxes_xyxy: list[list[float]] = []
        labels: list[int] = []
        for b in raw_boxes:
            cls_id = int(b[0]) + 1  # +1 for background
            xc, yc, bw, bh = b[1], b[2], b[3], b[4]
            x1 = max(0.0, (xc - bw * 0.5) * w)
            y1 = max(0.0, (yc - bh * 0.5) * h)
            x2 = min(float(w), (xc + bw * 0.5) * w)
            y2 = min(float(h), (yc + bh * 0.5) * h)
            if x2 - x1 >= 2.0 and y2 - y1 >= 2.0:
                boxes_xyxy.append([x1, y1, x2, y2])
                labels.append(cls_id)

        if self.augment and torch.rand(1).item() < 0.5:
            img_t = F.hflip(img_t)
            boxes_xyxy = [[w - bx2, by1, w - bx1, by2] for bx1, by1, bx2, by2 in boxes_xyxy]

        # Random zoom-out padding (prevents memorizing fixed 640x640 layouts, adds multi-scale variety)
        if self.augment and torch.rand(1).item() < 0.40:
            scale = 0.55 + 0.40 * torch.rand(1).item()
            new_h, new_w = max(32, int(round(h * scale))), max(32, int(round(w * scale)))
            resized = F.resize(img_t, [new_h, new_w], antialias=True)
            canvas = torch.full((3, h, w), 0.45, dtype=torch.float32)
            ox = int(torch.randint(0, max(1, w - new_w + 1), (1,)).item())
            oy = int(torch.randint(0, max(1, h - new_h + 1), (1,)).item())
            canvas[:, oy : oy + new_h, ox : ox + new_w] = resized
            img_t = canvas
            boxes_xyxy = [
                [bx1 * scale + ox, by1 * scale + oy, bx2 * scale + ox, by2 * scale + oy]
                for bx1, by1, bx2, by2 in boxes_xyxy
                if (bx2 - bx1) * scale >= 3.0 and (by2 - by1) * scale >= 3.0
            ]

        if self.augment:
            b_factor = 0.80 + 0.40 * torch.rand(1).item()
            c_factor = 0.80 + 0.40 * torch.rand(1).item()
            s_factor = 0.80 + 0.40 * torch.rand(1).item()
            img_t = F.adjust_brightness(img_t, b_factor)
            img_t = F.adjust_contrast(img_t, c_factor)
            img_t = F.adjust_saturation(img_t, s_factor)

        if boxes_xyxy:
            boxes_tensor = torch.tensor(boxes_xyxy, dtype=torch.float32)
            labels_tensor = torch.tensor(labels, dtype=torch.int64)
        else:
            boxes_tensor = torch.zeros((0, 4), dtype=torch.float32)
            labels_tensor = torch.zeros((0,), dtype=torch.int64)

        target = {
            "boxes": boxes_tensor,
            "labels": labels_tensor,
            "image_id": torch.tensor([idx]),
        }
        return img_t, target


def detection_collate_fn(batch: Sequence[tuple[torch.Tensor, dict[str, torch.Tensor]]]):
    """Collate variable-box-count detection samples into lists for TorchVision detectors."""
    return tuple(zip(*batch))


def build_ssdlite_mobilenetv3(num_fruit_classes: int = 3) -> nn.Module:
    """Load COCO-pretrained SSDLite320-MobileNetV3-Large and adapt its classification head."""
    model = ssdlite320_mobilenet_v3_large(weights=SSDLite320_MobileNet_V3_Large_Weights.DEFAULT)
    in_channels = det_utils.retrieve_out_channels(model.backbone, (320, 320))
    num_anchors = model.anchor_generator.num_anchors_per_location()
    norm_layer = partial(nn.BatchNorm2d, eps=0.001, momentum=0.03)
    model.head.classification_head = SSDLiteClassificationHead(
        in_channels=in_channels,
        num_anchors=num_anchors,
        num_classes=num_fruit_classes + 1,  # +1 for background
        norm_layer=norm_layer,
    )
    return model


@torch.no_grad()
def evaluate_val_map50(
    model: nn.Module,
    val_loader: Any,
    valid_df: pd.DataFrame,
    class_names: Sequence[str],
    device: torch.device,
    ap_conf: float = 0.05,
) -> tuple[float, float]:
    """Compute validation (mAP@0.5, mAP@0.5:0.95) for checkpoint selection and early stopping."""
    model.eval()
    gt_per_image = parse_manifest_gt_xyxy(valid_df)
    preds_per_image: list[list[tuple[int, float, float, float, float, float]]] = []

    for images, _ in val_loader:
        imgs_dev = [im.to(device) for im in images]
        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            outputs = model(imgs_dev)
        for im_t, out in zip(images, outputs):
            _, h, w = im_t.shape
            boxes = out["boxes"].cpu().numpy()
            scores = out["scores"].cpu().numpy()
            labels = out["labels"].cpu().numpy()
            img_preds = []
            for box, score, lbl in zip(boxes, scores, labels):
                if score < ap_conf or lbl <= 0:
                    continue
                x1, y1, x2, y2 = box
                img_preds.append(
                    (
                        int(lbl) - 1,
                        float(score),
                        float(np.clip(x1 / w, 0.0, 1.0)),
                        float(np.clip(y1 / h, 0.0, 1.0)),
                        float(np.clip(x2 / w, 0.0, 1.0)),
                        float(np.clip(y2 / h, 0.0, 1.0)),
                    )
                )
            preds_per_image.append(img_preds)

    metrics = compute_coco_metrics_from_predictions(gt_per_image, preds_per_image, class_names, op_conf=0.35)
    return float(metrics["map50"]), float(metrics["map50_95"])


@torch.no_grad()
def evaluate_ssdlite_and_save(
    model: nn.Module,
    data_loader: Any,
    manifest_df: pd.DataFrame,
    class_names: Sequence[str],
    split_name: str,
    output_dir: Path,
    model_name: str,
    paradigm: str,
    model_path: Path,
    device: torch.device,
    conf_threshold: float = 0.35,
    ap_conf: float = 0.05,
) -> dict[str, Any]:
    """Stream predictions over a TorchVision DataLoader and export metrics in the unified YOLO schema."""
    output_dir.mkdir(parents=True, exist_ok=True)
    model.eval()

    gt_per_image = parse_manifest_gt_xyxy(manifest_df)
    preds_per_image: list[list[tuple[int, float, float, float, float, float]]] = []

    for images, _ in tqdm(data_loader, desc=f"Evaluating {model_name} ({split_name})"):
        imgs_dev = [im.to(device) for im in images]
        outputs = model(imgs_dev)
        for im_t, out in zip(images, outputs):
            _, h, w = im_t.shape
            boxes = out["boxes"].cpu().numpy()
            scores = out["scores"].cpu().numpy()
            labels = out["labels"].cpu().numpy()
            img_preds = []
            for box, score, lbl in zip(boxes, scores, labels):
                if score < ap_conf or lbl <= 0:
                    continue
                x1, y1, x2, y2 = box
                img_preds.append(
                    (
                        int(lbl) - 1,
                        float(score),
                        float(np.clip(x1 / w, 0.0, 1.0)),
                        float(np.clip(y1 / h, 0.0, 1.0)),
                        float(np.clip(x2 / w, 0.0, 1.0)),
                        float(np.clip(y2 / h, 0.0, 1.0)),
                    )
                )
            preds_per_image.append(img_preds)

    metrics = compute_coco_metrics_from_predictions(
        gt_per_image, preds_per_image, class_names, op_conf=conf_threshold
    )

    plot_per_class_ap(metrics["ap50_per_class"], metrics["map50"], model_name, split_name, output_dir / "per-class-ap.png")

    pos_indices = manifest_df.index[manifest_df["n_boxes"] > 0].tolist()[:6]
    plot_gt_vs_pred_grid(
        [manifest_df.loc[i, "image_path"] for i in pos_indices],
        [gt_per_image[i] for i in pos_indices],
        [preds_per_image[i] for i in pos_indices],
        class_names,
        model_name,
        split_name,
        conf_threshold,
        output_dir / "detection-samples.png",
    )

    # Measure single-image inference latency
    dummy = [torch.zeros((3, 320, 320), dtype=torch.float32, device=device)]
    for _ in range(5):
        _ = model(dummy)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    n_runs = 30
    for _ in range(n_runs):
        _ = model(dummy)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    latency_ms = round((time.perf_counter() - t0) * 1000.0 / n_runs, 3)

    model_size_mb = round(model_path.stat().st_size / (1024 ** 2), 3) if model_path.exists() else float("nan")
    params = sum(p.numel() for p in model.parameters())

    ap_lines = "\n".join(f"  AP@0.5 {k:<10}: {v:.4f}" for k, v in metrics["ap50_per_class"].items())
    stats_text = (
        f"Model                  : {model_name}\n"
        f"Paradigm               : {paradigm}\n"
        f"Split                  : {split_name}\n"
        f"Images                 : {len(manifest_df):,}\n"
        f"mAP@0.5                : {metrics['map50']:.4f}\n"
        f"mAP@0.5:0.95           : {metrics['map50_95']:.4f}\n"
        f"Precision (tau={conf_threshold:.2f})  : {metrics['precision']:.4f}\n"
        f"Recall (tau={conf_threshold:.2f})     : {metrics['recall']:.4f}\n"
        f"F1 (tau={conf_threshold:.2f})         : {metrics['f1']:.4f}\n"
        f"Empty-Frame Specificity: {metrics['empty_specificity']:.4f} ({metrics['empty_clean']}/{metrics['empty_total']})\n"
        f"Model Size (MB)        : {model_size_mb}\n"
        f"Parameters             : {params:,}\n"
        f"Latency (ms/image)     : {latency_ms}\n\n"
        f"Per-Class AP@0.5:\n{ap_lines}\n"
    )
    (output_dir / "statistics.txt").write_text(stats_text, encoding="utf-8")

    row: dict[str, Any] = {
        "model": model_name,
        "paradigm": paradigm,
        "split": split_name,
        "map50": round(metrics["map50"], 4),
        "map50_95": round(metrics["map50_95"], 4),
        "precision": round(metrics["precision"], 4),
        "recall": round(metrics["recall"], 4),
        "f1": round(metrics["f1"], 4),
        "empty_specificity": (
            round(float(metrics["empty_specificity"]), 4)
            if not math.isnan(metrics["empty_specificity"])
            else float("nan")
        ),
        "model_size_mb": model_size_mb,
        "latency_ms": latency_ms,
        "params": int(params),
    }
    for k, v in metrics["ap50_per_class"].items():
        row[f"ap50_{k.lower()}"] = round(float(v), 4)

    gc.collect()
    return row
