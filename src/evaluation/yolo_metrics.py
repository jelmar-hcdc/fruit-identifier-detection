"""Unified PyTorch/YOLO object-detection evaluation, AP@0.5/0.95, and visual report helpers."""

from __future__ import annotations

import gc
import json
import math
import time
from pathlib import Path
from typing import Any, Sequence

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import torch
from tqdm.auto import tqdm

CLASS_COLORS_MPL = ["#E53935", "#FDD835", "#FB8C00", "#43A047", "#8E24AA", "#00ACC1"]


def box_iou_xyxy(a: Sequence[float], b: Sequence[float]) -> float:
    """Compute IoU between two [x1, y1, x2, y2] boxes."""
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(area_a + area_b - inter, 1e-6)


def compute_ap_envelope(recalls: np.ndarray, precisions: np.ndarray) -> float:
    """Compute all-point interpolated Average Precision."""
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([0.0], precisions, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def compute_coco_metrics_from_predictions(
    gt_per_image: Sequence[Sequence[tuple[int, float, float, float, float]]],
    preds_per_image: Sequence[Sequence[tuple[int, float, float, float, float, float]]],
    class_names: Sequence[str],
    op_conf: float = 0.35,
) -> dict[str, Any]:
    """Compute mAP@0.5, mAP@0.5:0.95, per-class AP@0.5, operating-point P/R/F1, and empty specificity.

    gt_per_image: list of [(cls, x1, y1, x2, y2), ...] normalized [0, 1].
    preds_per_image: list of [(cls, score, x1, y1, x2, y2), ...] normalized [0, 1].
    """
    num_classes = len(class_names)
    gt_by_cls_img: dict[int, dict[int, list[tuple[float, float, float, float]]]] = {c: {} for c in range(num_classes)}
    gt_counts = {c: 0 for c in range(num_classes)}
    preds_by_cls: dict[int, list[tuple[int, float, tuple[float, float, float, float]]]] = {c: [] for c in range(num_classes)}

    for img_id, gts in enumerate(gt_per_image):
        for c, x1, y1, x2, y2 in gts:
            gt_by_cls_img[c].setdefault(img_id, []).append((x1, y1, x2, y2))
            gt_counts[c] += 1

    for img_id, preds in enumerate(preds_per_image):
        for c, score, x1, y1, x2, y2 in preds:
            if 0 <= c < num_classes:
                preds_by_cls[c].append((img_id, score, (x1, y1, x2, y2)))

    iou_thresholds = np.linspace(0.50, 0.95, 10)
    ap_table = {c: [] for c in range(num_classes)}

    for c in range(num_classes):
        dets = sorted(preds_by_cls[c], key=lambda item: item[1], reverse=True)
        n_gt = gt_counts[c]
        if n_gt == 0 or not dets:
            ap_table[c] = [0.0] * len(iou_thresholds)
            continue
        for thr in iou_thresholds:
            matched = {img_id: np.zeros(len(boxes), dtype=bool) for img_id, boxes in gt_by_cls_img[c].items()}
            tp = np.zeros(len(dets), dtype=np.float32)
            fp = np.zeros(len(dets), dtype=np.float32)
            for i, (img_id, _, pbox) in enumerate(dets):
                gboxes = gt_by_cls_img[c].get(img_id, [])
                best_iou, best_j = 0.0, -1
                for j, gbox in enumerate(gboxes):
                    iou = box_iou_xyxy(pbox, gbox)
                    if iou > best_iou:
                        best_iou, best_j = iou, j
                if best_iou >= thr and best_j >= 0 and not matched[img_id][best_j]:
                    matched[img_id][best_j] = True
                    tp[i] = 1.0
                else:
                    fp[i] = 1.0
            tp_cum = np.cumsum(tp)
            fp_cum = np.cumsum(fp)
            recalls = tp_cum / float(n_gt)
            precisions = tp_cum / np.maximum(tp_cum + fp_cum, 1e-6)
            ap_table[c].append(compute_ap_envelope(recalls, precisions))

    ap50_per_class = {class_names[c]: float(ap_table[c][0]) for c in range(num_classes)}
    map50 = float(np.mean(list(ap50_per_class.values())))
    map50_95 = float(np.mean([np.mean(ap_table[c]) for c in range(num_classes)]))

    # Operating-point precision/recall/F1 + empty-frame specificity
    tp_op = fp_op = fn_op = 0
    empty_total = empty_clean = 0
    for gts, preds in zip(gt_per_image, preds_per_image):
        op_preds = [p for p in preds if p[1] >= op_conf]
        if len(gts) == 0:
            empty_total += 1
            if len(op_preds) == 0:
                empty_clean += 1
            fp_op += len(op_preds)
            continue
        used = set()
        for c, _, x1, y1, x2, y2 in op_preds:
            best_iou, best_j = 0.0, -1
            for j, (gc_id, gx1, gy1, gx2, gy2) in enumerate(gts):
                if j in used or gc_id != c:
                    continue
                iou = box_iou_xyxy((x1, y1, x2, y2), (gx1, gy1, gx2, gy2))
                if iou > best_iou:
                    best_iou, best_j = iou, j
            if best_iou >= 0.50 and best_j >= 0:
                used.add(best_j)
                tp_op += 1
            else:
                fp_op += 1
        fn_op += len(gts) - len(used)

    precision = tp_op / max(tp_op + fp_op, 1)
    recall = tp_op / max(tp_op + fn_op, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-6)
    empty_spec = (empty_clean / empty_total) if empty_total > 0 else float("nan")

    return {
        "map50": map50,
        "map50_95": map50_95,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "empty_specificity": empty_spec,
        "empty_clean": empty_clean,
        "empty_total": empty_total,
        "ap50_per_class": ap50_per_class,
    }


def plot_per_class_ap(ap50_per_class: dict[str, float], map50: float, model_name: str, split_name: str, save_path: Path) -> None:
    """Save bar chart of per-class AP@0.5."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    names = list(ap50_per_class.keys())
    vals = list(ap50_per_class.values())
    ax.bar(names, vals, color=CLASS_COLORS_MPL[: len(names)])
    ax.set_ylim(0, 1.08)
    ax.set_title(f"{model_name} — {split_name} AP@0.5 (mAP@0.5 = {map50:.4f})")
    ax.set_ylabel("AP@0.5")
    for idx, v in enumerate(vals):
        ax.text(idx, v + 0.02, f"{v:.3f}", ha="center", fontsize=9)
    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()
    plt.close(fig)


def plot_gt_vs_pred_grid(
    image_paths: Sequence[str],
    gt_boxes_list: Sequence[Sequence[tuple[int, float, float, float, float]]],
    pred_boxes_list: Sequence[Sequence[tuple[int, float, float, float, float, float]]],
    class_names: Sequence[str],
    model_name: str,
    split_name: str,
    conf_threshold: float,
    save_path: Path,
) -> None:
    """Save side-by-side 2-row grid comparing Ground Truth (top) vs Predicted boxes (bottom)."""
    n = len(image_paths)
    if n == 0:
        return
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, n, figsize=(3.0 * n, 6.2))
    if n == 1:
        axes = np.array([[axes[0]], [axes[1]]])

    for col in range(n):
        with Image.open(image_paths[col]) as im:
            rgb = np.asarray(im.convert("RGB"))
        h, w = rgb.shape[:2]

        axes[0, col].imshow(rgb)
        for c, x1, y1, x2, y2 in gt_boxes_list[col]:
            rect = patches.Rectangle((x1 * w, y1 * h), (x2 - x1) * w, (y2 - y1) * h, linewidth=1.8, edgecolor=CLASS_COLORS_MPL[c], facecolor="none")
            axes[0, col].add_patch(rect)
            axes[0, col].text(x1 * w, max(8, y1 * h - 3), class_names[c], color="white", fontsize=7, bbox=dict(facecolor=CLASS_COLORS_MPL[c], pad=1, edgecolor="none"))
        axes[0, col].set_title("Ground Truth" if col == 0 else "", fontsize=9)
        axes[0, col].axis("off")

        axes[1, col].imshow(rgb)
        for c, score, x1, y1, x2, y2 in pred_boxes_list[col]:
            if score < conf_threshold:
                continue
            rect = patches.Rectangle((x1 * w, y1 * h), (x2 - x1) * w, (y2 - y1) * h, linewidth=1.8, edgecolor=CLASS_COLORS_MPL[c], facecolor="none")
            axes[1, col].add_patch(rect)
            axes[1, col].text(x1 * w, max(8, y1 * h - 3), f"{class_names[c]} {score:.2f}", color="white", fontsize=7, bbox=dict(facecolor=CLASS_COLORS_MPL[c], pad=1, edgecolor="none"))
        axes[1, col].set_title(f"Pred (tau={conf_threshold})" if col == 0 else "", fontsize=9)
        axes[1, col].axis("off")

    plt.suptitle(f"{model_name} — {split_name} Ground Truth vs Predicted Boxes", y=1.01)
    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()
    plt.close(fig)


def plot_yolo_training_curves(results_csv: Path, save_path: Path, model_name: str) -> None:
    """Plot Ultralytics results.csv loss and mAP@0.5 curves."""
    if not results_csv.exists():
        return
    df = pd.read_csv(results_csv)
    df.columns = [c.strip() for c in df.columns]
    epochs = df["epoch"] if "epoch" in df.columns else np.arange(1, len(df) + 1)

    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    for col, label in [("train/box_loss", "Train Box"), ("val/box_loss", "Val Box"), ("train/cls_loss", "Train Cls"), ("val/cls_loss", "Val Cls")]:
        if col in df.columns:
            axes[0].plot(epochs, df[col], label=label)
    axes[0].set_title(f"{model_name} — Training & Validation Losses")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()

    for col, label in [("metrics/mAP50(B)", "Val mAP@0.5"), ("metrics/mAP50-95(B)", "Val mAP@0.5:0.95")]:
        if col in df.columns:
            axes[1].plot(epochs, df[col], label=label)
    axes[1].set_ylim(0, 1.05)
    axes[1].set_title(f"{model_name} — Validation mAP")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("mAP")
    axes[1].legend()

    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()
    plt.close(fig)


def parse_manifest_gt_xyxy(manifest_df: pd.DataFrame) -> list[list[tuple[int, float, float, float, float]]]:
    """Convert manifest boxes_json ([cls, xc, yc, w, h]) into normalized [(cls, x1, y1, x2, y2)]."""
    out = []
    for raw in manifest_df["boxes_json"].tolist():
        gts = []
        for b in json.loads(raw):
            c, xc, yc, bw, bh = int(b[0]), b[1], b[2], b[3], b[4]
            gts.append((c, max(0.0, xc - bw * 0.5), max(0.0, yc - bh * 0.5), min(1.0, xc + bw * 0.5), min(1.0, yc + bh * 0.5)))
        out.append(gts)
    return out


def evaluate_yolo_and_save(
    yolo_model: Any,
    data_yaml: Path,
    manifest_df: pd.DataFrame,
    class_names: Sequence[str],
    split_name: str,
    output_dir: Path,
    model_name: str,
    paradigm: str,
    model_path: Path,
    imgsz: int = 640,
    conf_threshold: float = 0.35,
) -> dict[str, Any]:
    """Evaluate an Ultralytics YOLO model on validation or test, save plots/stats, return summary row."""
    output_dir.mkdir(parents=True, exist_ok=True)
    yolo_split = "val" if split_name == "validation" else split_name

    # Official Ultralytics mAP@0.5 and mAP@0.5:0.95
    val_res = yolo_model.val(data=str(data_yaml), split=yolo_split, imgsz=imgsz, batch=16, verbose=False, plots=False)
    map50 = float(val_res.box.map50)
    map50_95 = float(val_res.box.map)
    precision = float(val_res.box.mp)
    recall = float(val_res.box.mr)
    f1 = 2 * precision * recall / max(precision + recall, 1e-6)
    ap50_arr = val_res.box.ap50
    ap50_per_class = {cls: float(ap50_arr[i]) if i < len(ap50_arr) else 0.0 for i, cls in enumerate(class_names)}

    # Empty-frame specificity on hard-negative (0-box) images
    neg_df = manifest_df[manifest_df["is_negative"] == 1]
    empty_total = len(neg_df)
    empty_clean = 0
    for fp in tqdm(neg_df["image_path"].tolist(), desc=f"Checking empty specificity ({model_name}, {split_name})"):
        res = yolo_model.predict(fp, imgsz=imgsz, conf=conf_threshold, verbose=False)[0]
        if len(res.boxes) == 0:
            empty_clean += 1
    empty_spec = (empty_clean / empty_total) if empty_total > 0 else float("nan")

    # GT vs Pred sample grid on first 6 positive images
    pos_df = manifest_df[manifest_df["n_boxes"] > 0].head(6).reset_index(drop=True)
    gt_preview = parse_manifest_gt_xyxy(pos_df)
    pred_preview = []
    for fp in pos_df["image_path"].tolist():
        res = yolo_model.predict(fp, imgsz=imgsz, conf=conf_threshold, verbose=False)[0]
        boxes_out = []
        if res.boxes is not None and len(res.boxes) > 0:
            xyxyn = res.boxes.xyxyn.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            clss = res.boxes.cls.cpu().numpy().astype(int)
            for c, s, (x1, y1, x2, y2) in zip(clss, confs, xyxyn):
                boxes_out.append((int(c), float(s), float(x1), float(y1), float(x2), float(y2)))
        pred_preview.append(boxes_out)

    plot_per_class_ap(ap50_per_class, map50, model_name, split_name, output_dir / "per-class-ap.png")
    plot_gt_vs_pred_grid(
        pos_df["image_path"].tolist(), gt_preview, pred_preview, class_names,
        model_name, split_name, conf_threshold, output_dir / "detection-samples.png",
    )

    # Measure single-image inference latency (ms)
    dummy = np.zeros((imgsz, imgsz, 3), dtype=np.uint8)
    for _ in range(5):
        _ = yolo_model.predict(dummy, imgsz=imgsz, verbose=False)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    n_runs = 30
    for _ in range(n_runs):
        _ = yolo_model.predict(dummy, imgsz=imgsz, verbose=False)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    latency_ms = round((time.perf_counter() - t0) * 1000.0 / n_runs, 3)

    model_size_mb = round(model_path.stat().st_size / (1024 ** 2), 3) if model_path.exists() else float("nan")
    params = sum(p.numel() for p in yolo_model.model.parameters())

    ap_lines = "\n".join(f"  AP@0.5 {k:<10}: {v:.4f}" for k, v in ap50_per_class.items())
    stats_text = (
        f"Model                  : {model_name}\n"
        f"Paradigm               : {paradigm}\n"
        f"Split                  : {split_name}\n"
        f"Images                 : {len(manifest_df):,}\n"
        f"mAP@0.5                : {map50:.4f}\n"
        f"mAP@0.5:0.95           : {map50_95:.4f}\n"
        f"Precision              : {precision:.4f}\n"
        f"Recall                 : {recall:.4f}\n"
        f"F1                     : {f1:.4f}\n"
        f"Empty-Frame Specificity: {empty_spec:.4f} ({empty_clean}/{empty_total})\n"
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
        "map50": round(map50, 4),
        "map50_95": round(map50_95, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "empty_specificity": round(float(empty_spec), 4) if not math.isnan(empty_spec) else float("nan"),
        "model_size_mb": model_size_mb,
        "latency_ms": latency_ms,
        "params": int(params),
    }
    for k, v in ap50_per_class.items():
        row[f"ap50_{k.lower()}"] = round(float(v), 4)

    gc.collect()
    return row
