#!/usr/bin/env python3
"""
Create visual contact sheets for manual review of perceptual-hash matches.

Example (run from backend folder):
python review_duplicate_pairs.py ^
  --dataset-root "downloads/real_vs_fake/real-vs-fake" ^
  --pairs-csv "reports/dataset_audit/duplicate_pairs.csv" ^
  --output-dir "reports/duplicate_visual_review" ^
  --max-pairs 200

The script does not modify source images or dataset labels.
"""
import argparse
import csv
import math
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageFont, ImageOps


def load_font(size=18):
    try:
        return ImageFont.truetype("arial.ttf", size)
    except OSError:
        return ImageFont.load_default()


def resolve_image(root: Path, relative: str) -> Path:
    # Audit CSV stores Windows-style relative paths; normalize for current OS.
    return root.joinpath(*str(relative).replace("\\", "/").split("/"))


def make_pair_tile(root, row, index, tile_w, tile_h):
    header_h = 76
    img_h = tile_h - header_h
    half_w = tile_w // 2
    tile = Image.new("RGB", (tile_w, tile_h), "white")
    draw = ImageDraw.Draw(tile)
    font = load_font(16)
    small = load_font(13)

    p1 = resolve_image(root, row["path_1"])
    p2 = resolve_image(root, row["path_2"])

    for x, path, label, split in [
        (0, p1, row["label_1"], row["split_1"]),
        (half_w, p2, row["label_2"], row["split_2"]),
    ]:
        try:
            with Image.open(path) as im:
                im = ImageOps.exif_transpose(im).convert("RGB")
                im.thumbnail((half_w - 12, img_h - 8))
                px = x + (half_w - im.width) // 2
                py = header_h + (img_h - im.height) // 2
                tile.paste(im, (px, py))
        except Exception as exc:
            draw.text((x + 8, header_h + 12), f"IMAGE ERROR: {exc}", fill="red", font=small)

        draw.text((x + 8, 6), f"{split}/{label}", fill="black", font=font)
        draw.text((x + 8, 31), str(path.name), fill="black", font=small)

    distance = row.get("phash_distance", "")
    cross_split = row.get("cross_split", "")
    cross_label = row.get("cross_label", "")
    draw.rectangle((0, 0, tile_w - 1, tile_h - 1), outline="#777777", width=2)
    draw.line((half_w, 0, half_w, tile_h), fill="#999999", width=2)
    draw.text((8, 54), f"Pair {index} | pHash distance={distance} | cross_split={cross_split} | cross_label={cross_label}",
              fill="#8B0000" if str(cross_label).lower() in ("true", "1") else "black", font=small)
    return tile


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-root", required=True)
    ap.add_argument("--pairs-csv", required=True)
    ap.add_argument("--output-dir", default="reports/duplicate_visual_review")
    ap.add_argument("--max-pairs", type=int, default=200)
    ap.add_argument("--pairs-per-page", type=int, default=20)
    args = ap.parse_args()

    root = Path(args.dataset_root)
    csv_path = Path(args.pairs_csv)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    if not root.is_dir():
        raise SystemExit(f"Dataset root not found: {root}")
    if not csv_path.is_file():
        raise SystemExit(f"Pairs CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)
    required = {"path_1", "path_2", "label_1", "label_2", "split_1", "split_2",
                "phash_distance", "cross_split", "cross_label"}
    missing = required - set(df.columns)
    if missing:
        raise SystemExit(f"CSV is missing columns: {sorted(missing)}")

    # Review conflicting-label pairs first, then cross-split pairs, then lowest distance.
    df["_cross_label"] = df["cross_label"].astype(str).str.lower().isin(["true", "1", "yes"])
    df["_cross_split"] = df["cross_split"].astype(str).str.lower().isin(["true", "1", "yes"])
    df = df.sort_values(
        by=["_cross_label", "_cross_split", "phash_distance"],
        ascending=[False, False, True]
    ).head(max(1, args.max_pairs)).copy()

    selected_path = out / "selected_pairs_for_review.csv"
    df.drop(columns=["_cross_label", "_cross_split"]).to_csv(selected_path, index=False)

    tile_w, tile_h = 900, 390
    per_page = max(1, args.pairs_per_page)
    total_pages = math.ceil(len(df) / per_page)

    for page in range(total_pages):
        chunk = df.iloc[page * per_page:(page + 1) * per_page]
        cols = 1
        rows = len(chunk)
        sheet = Image.new("RGB", (tile_w, rows * tile_h), "#eeeeee")
        for local_i, (_, row) in enumerate(chunk.iterrows()):
            tile = make_pair_tile(root, row, page * per_page + local_i + 1, tile_w, tile_h)
            sheet.paste(tile, (0, local_i * tile_h))
        output_file = out / f"review_page_{page + 1:02d}.jpg"
        sheet.save(output_file, quality=88, optimize=True)
        print(f"Saved: {output_file}")

    print(f"\nSelected {len(df)} pairs for manual review.")
    print(f"CSV: {selected_path}")
    print(f"Output folder: {out}")
    print("Review the images; pHash matches are candidates, not confirmed duplicates.")


if __name__ == "__main__":
    main()
