"""Path-only YOLO dataset indexer, 3-class filter, and balanced box weight utilities."""

from __future__ import annotations

import json
import os
from collections import Counter
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd
import yaml
from tqdm.auto import tqdm

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

RAW_CLASS_NAMES: list[str] = [
    "Apple",
    "Banana",
    "Grape",
    "Orange",
    "Pineapple",
    "Watermelon",
]

# Filter raw YOLO class IDs (0=Apple, 1=Banana, 3=Orange) -> contiguous [0, 1, 2]
TARGET_CLASS_MAP: dict[int, int] = {0: 0, 1: 1, 3: 2}
TARGET_CLASS_NAMES: list[str] = ["Apple", "Banana", "Orange"]


def parse_yolo_label_file(
    label_path: Path,
    class_map: Mapping[int, int] | None = None,
    min_box_side: float = 0.015,
) -> list[list[float]]:
    """Parse YOLO .txt labels into [[class_idx, xc, yc, w, h], ...] clipped to [0, 1]."""
    if not label_path.exists():
        return []
    boxes: list[list[float]] = []
    for raw_line in label_path.read_text(encoding="utf-8").splitlines():
        parts = raw_line.strip().split()
        if len(parts) != 5:
            continue
        raw_cls = int(float(parts[0]))
        if class_map is not None:
            if raw_cls not in class_map:
                continue
            cls_idx = int(class_map[raw_cls])
        else:
            cls_idx = raw_cls
        xc = float(np.clip(float(parts[1]), 0.0, 1.0))
        yc = float(np.clip(float(parts[2]), 0.0, 1.0))
        bw = float(np.clip(float(parts[3]), 0.0, 1.0))
        bh = float(np.clip(float(parts[4]), 0.0, 1.0))
        if bw < min_box_side or bh < min_box_side:
            continue
        boxes.append([float(cls_idx), xc, yc, bw, bh])
    return boxes


def index_yolo_dataset(
    raw_dir: Path | str,
    class_map: Mapping[int, int] | None = TARGET_CLASS_MAP,
    splits: Sequence[str] = ("train", "valid", "test"),
) -> pd.DataFrame:
    """Scan YOLO train/valid/test folders into a lightweight path-only DataFrame."""
    root = Path(raw_dir)
    if not root.exists():
        raise FileNotFoundError(f"Raw dataset directory not found: {root}")

    rows: list[dict[str, object]] = []
    for split in splits:
        img_dir = root / split / "images"
        lbl_dir = root / split / "labels"
        if not img_dir.is_dir():
            continue
        for img_path in sorted(img_dir.iterdir()):
            if not (img_path.is_file() and img_path.suffix.lower() in IMAGE_EXTENSIONS):
                continue
            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            boxes = parse_yolo_label_file(lbl_path, class_map=class_map)
            unique_cls = sorted({int(b[0]) for b in boxes})
            rows.append(
                {
                    "image_path": str(img_path),
                    "label_path": str(lbl_path),
                    "split": split,
                    "n_boxes": len(boxes),
                    "n_unique_classes": len(unique_cls),
                    "is_negative": int(len(boxes) == 0),
                    "boxes_json": json.dumps(boxes),
                }
            )
    return pd.DataFrame(rows)


def build_filtered_manifest(
    df: pd.DataFrame,
    neg_ratio: float = 0.15,
    seed: int = 42,
) -> pd.DataFrame:
    """Keep all positive images and sample real hard-negative images up to neg_ratio per split."""
    rng = np.random.default_rng(seed)
    kept_parts: list[pd.DataFrame] = []
    for split, grp in df.groupby("split", sort=False):
        pos = grp[grp["n_boxes"] > 0]
        neg = grp[grp["n_boxes"] == 0]
        target_neg = min(len(neg), int(round(len(pos) * neg_ratio / max(1.0 - neg_ratio, 1e-6))))
        if target_neg > 0:
            chosen_idx = rng.choice(neg.index.to_numpy(), size=target_neg, replace=False)
            neg_sample = neg.loc[np.sort(chosen_idx)]
            kept_parts.append(pd.concat([pos, neg_sample], ignore_index=True))
        else:
            kept_parts.append(pos.reset_index(drop=True))
    return pd.concat(kept_parts, ignore_index=True)


def compute_box_class_weights(
    train_df: pd.DataFrame,
    num_classes: int = 3,
    power: float = 0.5,
) -> list[float]:
    """Compute softened inverse-frequency box weights normalized to mean 1.0.

    power=0.5 (square-root dampening) lifts minority classes like Banana without
    destabilizing object-detection gradients.
    """
    counts = Counter()
    for raw in train_df["boxes_json"]:
        for b in json.loads(raw):
            counts[int(b[0])] += 1

    raw_weights = []
    total = sum(counts.values())
    for c in range(num_classes):
        cnt = max(counts.get(c, 1), 1)
        raw_weights.append((total / (num_classes * cnt)) ** power)

    mean_w = float(np.mean(raw_weights))
    return [round(float(w / mean_w), 4) for w in raw_weights]


def export_filtered_yolo_dataset(
    manifest_df: pd.DataFrame,
    out_dir: Path | str,
    class_names: Sequence[str] = TARGET_CLASS_NAMES,
) -> Path:
    """Export filtered manifest to a zero-copy symlinked YOLO dataset + clean data.yaml.

    Images are symlinked from data/raw/ (no disk duplication); filtered .txt label files
    are written cleanly (empty .txt for hard-negative frames).
    """
    root = Path(out_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)

    for split in ("train", "valid", "test"):
        sub = manifest_df[manifest_df["split"] == split].reset_index(drop=True)
        img_out = root / split / "images"
        lbl_out = root / split / "labels"
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)

        # Clean stale files in target split dirs so re-runs stay exact
        for old in img_out.iterdir():
            if old.is_symlink() or old.is_file():
                old.unlink()
        for old in lbl_out.iterdir():
            if old.is_file():
                old.unlink()

        for row in tqdm(sub.itertuples(index=False), total=len(sub), desc=f"Exporting YOLO {split}"):
            src_img = Path(row.image_path).resolve()
            dst_img = img_out / src_img.name
            os.symlink(src_img, dst_img)

            boxes = json.loads(row.boxes_json)
            lines = [
                f"{int(b[0])} {b[1]:.6f} {b[2]:.6f} {b[3]:.6f} {b[4]:.6f}"
                for b in boxes
            ]
            (lbl_out / f"{src_img.stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

        sub.to_csv(root / f"{split}.csv", index=False)

    data_yaml = {
        "path": str(root),
        "train": "train/images",
        "val": "valid/images",
        "test": "test/images",
        "nc": len(class_names),
        "names": list(class_names),
    }
    yaml_path = root / "data.yaml"
    yaml_path.write_text(yaml.safe_dump(data_yaml, sort_keys=False), encoding="utf-8")
    (root / "class_names.json").write_text(json.dumps(list(class_names), indent=2), encoding="utf-8")
    return yaml_path
