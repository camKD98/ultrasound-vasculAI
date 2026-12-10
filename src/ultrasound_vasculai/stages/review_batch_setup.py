#!/usr/bin/env python3
"""Render batch crop/transect setup review montages."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

MODERN = Path(__file__).resolve().parent
DEFAULT_BATCH = MODERN / "batch_scaling"
DEFAULT_SCRATCH = MODERN / "scratch" / "batch_wall_echo_setup"
DEFAULT_SOURCE_ROOT = Path("./videos")
WINDOWS_SOURCE_ROOT = Path("./videos")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--batch-dir", default=str(DEFAULT_BATCH))
    p.add_argument("--setup-images-dir", default=str(DEFAULT_SCRATCH))
    p.add_argument("--output", default=str(DEFAULT_BATCH / "batch_setup_review.png"))
    p.add_argument("--full-frame-output", default=str(DEFAULT_BATCH / "batch_setup_fullframe_review.png"))
    p.add_argument("--source-root", default=str(DEFAULT_SOURCE_ROOT))
    p.add_argument("--enhanced", action=argparse.BooleanOptionalAction, default=True)
    return p.parse_args()


def enhance(img: Image.Image) -> Image.Image:
    arr = np.asarray(img.convert("L"), dtype=np.float32)
    lo, hi = np.percentile(arr, [1, 99])
    arr = np.clip((arr - lo) * 255 / max(hi - lo, 1), 0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="L").convert("RGB")


def load_image(folder: Path, video: str, frame_idx: int, enhanced: bool,
               video_path: Path | None = None):
    suffix = "enhanced" if enhanced else "original"
    path = folder / "images" / f"{video}_f{int(frame_idx):06d}_{suffix}.png"
    if not path.exists() and enhanced:
        path = folder / "images" / f"{video}_f{int(frame_idx):06d}_original.png"
    if path.exists():
        return Image.open(path).convert("RGB")
    # Prototype setup frames need not coincide with the 20/50/80% batch frames;
    # decode the exact frame directly as a fallback.
    if video_path is not None and video_path.exists():
        cap = cv2.VideoCapture(str(video_path))
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))
        ok, frame = cap.read()
        cap.release()
        if ok and frame is not None:
            img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            return enhance(img) if enhanced else img
    return None


def main():
    args = parse_args()
    batch = Path(args.batch_dir)
    scratch = Path(args.setup_images_dir)
    setup = {v["video"]: v for v in json.loads((batch / "wall_echo_setup_batch.json").read_text())["videos"]}
    prompt = json.loads((batch / "prompt_config_batch.json").read_text())["videos"]
    videos = sorted(setup)
    inv_path = batch / "batch_video_inventory.csv"
    inventory = pd.read_csv(inv_path) if inv_path.exists() else pd.DataFrame()
    source_root = Path(args.source_root)
    if not source_root.exists() and WINDOWS_SOURCE_ROOT.exists():
        source_root = WINDOWS_SOURCE_ROOT
    inv_video_path = {}
    if not inventory.empty:
        for _, row in inventory.iterrows():
            inv_video_path[row["video"]] = source_root / str(row["video_relpath"])
    n = len(videos)
    cols = 5
    rows = math.ceil(n / cols)

    # Crop-space montage.
    fig, axes = plt.subplots(rows, cols, figsize=(3.0 * cols, 3.2 * rows), squeeze=False)
    missing = []
    for ax in axes.ravel():
        ax.axis("off")
    for ax, video in zip(axes.ravel(), videos):
        cfg = setup[video]
        crop = prompt[video]["crop_xywh"]
        x, y, w, h = [int(v) for v in crop]
        img = load_image(scratch, video, cfg["setup_frame_idx"], args.enhanced,
                         inv_video_path.get(video))
        if img is None:
            missing.append(video)
            ax.set_title(video + "\nmissing frame", fontsize=7)
            continue
        cimg = img.crop((x, y, x + w, y + h))
        ax.imshow(cimg)
        ax.plot([cfg["x1"], cfg["x2"]], [cfg["y1"], cfg["y2"]], color="#ffd33d", lw=1.7)
        ax.scatter([cfg["x1"]], [cfg["y1"]], c="#39d353", s=18)
        ax.scatter([cfg["x2"]], [cfg["y2"]], c="#ff7b72", s=18)
        ax.set_title(video.replace("Day_", "D").replace("_2024", "\n_2024").replace("_2023", "\n_2023"), fontsize=6.5)
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("Batch setup review: derived crops with A/B transects", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(args.output, dpi=180)
    plt.close(fig)

    # Full-frame montage showing crop rectangle context.
    fig, axes = plt.subplots(rows, cols, figsize=(3.0 * cols, 2.6 * rows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, video in zip(axes.ravel(), videos):
        cfg = setup[video]
        crop = prompt[video]["crop_xywh"]
        x, y, w, h = [int(v) for v in crop]
        img = load_image(scratch, video, cfg["setup_frame_idx"], False,
                         inv_video_path.get(video))
        if img is None:
            continue
        ax.imshow(img)
        rect = plt.Rectangle((x, y), w, h, fill=False, edgecolor="#39c5cf", linewidth=1.6)
        ax.add_patch(rect)
        # Convert crop-coordinate transect back to full-frame coordinates.
        ax.plot([x + cfg["x1"], x + cfg["x2"]], [y + cfg["y1"], y + cfg["y2"]], color="#ffd33d", lw=1.4)
        ax.set_title(video.replace("Day_", "D"), fontsize=6.5)
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("Batch setup review: crop locations in full source frames", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(args.full_frame_output, dpi=180)
    plt.close(fig)

    print(f"wrote {args.output}")
    print(f"wrote {args.full_frame_output}")
    if missing:
        print("missing images:", ", ".join(missing))


if __name__ == "__main__":
    main()
