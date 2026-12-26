#!/usr/bin/env python3
"""Cross-match DeepGuard raw images against the complete original dataset.

Read-only: never moves, renames, edits, or deletes source images.
Uses 64-bit perceptual hashes (pHash) and a chunk index to shortlist candidates.
Matches are review candidates, NOT proof of duplicate identity or label errors.
"""
from pathlib import Path
from collections import defaultdict, Counter
import argparse, csv, sys, time

try:
    from PIL import Image, ImageOps
    import imagehash
except ImportError as exc:
    print(f"Missing dependency: {exc}\nInstall with: python -m pip install Pillow ImageHash")
    raise SystemExit(1)

EXTS = {'.jpg', '.jpeg', '.png', '.webp', '.bmp', '.tif', '.tiff'}

def image_files(folder):
    p = Path(folder)
    if not p.is_dir():
        raise FileNotFoundError(f"Folder not found: {p}")
    return sorted(x for x in p.rglob('*') if x.is_file() and x.suffix.lower() in EXTS)

def phash(path):
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert('RGB')
        return int(str(imagehash.phash(im)), 16)

def progress(i, total, label):
    if i == total or i % 500 == 0:
        print(f"{label}: {i:,}/{total:,}", flush=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--original-root', default='downloads/real_vs_fake/real-vs-fake')
    ap.add_argument('--raw-root', default='data/raw')
    ap.add_argument('--output-dir', default='reports/raw_original_crossmatch')
    ap.add_argument('--max-distance', type=int, default=6, help='pHash Hamming distance threshold (default 6/64)')
    args = ap.parse_args()
    if not 0 <= args.max_distance <= 64:
        ap.error('--max-distance must be between 0 and 64')

    orig_root, raw_root = Path(args.original_root), Path(args.raw_root)
    original_specs = [
        ('train','real'), ('train','fake'), ('valid','real'), ('valid','fake'),
        ('test','real'), ('test','fake')]
    originals = []
    for split, label in original_specs:
        for p in image_files(orig_root / split / label):
            originals.append((p, split, label))
    raws = [(p, label) for label in ('real','fake') for p in image_files(raw_root / label)]

    print(f'Original images: {len(originals):,}')
    print(f'Raw images:      {len(raws):,}')
    if len(originals) != 140000 or len(raws) != 4000:
        print('WARNING: counts differ from expected 140,000 original / 4,000 raw. Continuing with discovered files.')

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    index = defaultdict(list)
    original_hashes = []
    unreadable_original = []
    start = time.time()
    # Eight 8-bit chunks. A distance <= 7 guarantees at least one exact chunk,
    # so the union of chunk buckets is a candidate superset for this threshold.
    for i, (path, split, label) in enumerate(originals, 1):
        try:
            h = phash(path)
            original_hashes.append((path, split, label, h))
            for chunk in range(8):
                key = (chunk, (h >> (chunk * 8)) & 0xff)
                index[key].append(len(original_hashes)-1)
        except Exception as e:
            unreadable_original.append((str(path), str(e)))
        progress(i, len(originals), 'Hashed originals')

    matches_path = out / 'candidate_matches.csv'
    raw_summary_path = out / 'raw_image_summary.csv'
    unreadable_raw = []
    matched_raw = set()
    pair_count = 0
    distance_counts = Counter()
    label_conflict_count = 0
    with matches_path.open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(['raw_path','raw_label','original_path','original_split','original_label','phash_distance','label_conflict'])
        for i, (raw_path, raw_label) in enumerate(raws, 1):
            try:
                rh = phash(raw_path)
            except Exception as e:
                unreadable_raw.append((str(raw_path), str(e)))
                progress(i, len(raws), 'Compared raw images')
                continue
            candidate_ids = set()
            for chunk in range(8):
                candidate_ids.update(index.get((chunk, (rh >> (chunk * 8)) & 0xff), ()))
            local = []
            for oi in candidate_ids:
                op, split, original_label, oh = original_hashes[oi]
                d = (rh ^ oh).bit_count()
                if d <= args.max_distance:
                    conflict = raw_label != original_label
                    local.append((d, op, split, original_label, conflict))
            local.sort(key=lambda x: (x[0], str(x[1])))
            if local:
                matched_raw.add(str(raw_path))
            for d, op, split, original_label, conflict in local:
                w.writerow([str(raw_path), raw_label, str(op), split, original_label, d, conflict])
                pair_count += 1
                distance_counts[d] += 1
                if conflict:
                    label_conflict_count += 1
            progress(i, len(raws), 'Compared raw images')

    # One summary row per raw image, including images with no candidate matches.
    match_rows = defaultdict(list)
    with matches_path.open(newline='', encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            match_rows[r['raw_path']].append(r)
    with raw_summary_path.open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(['raw_path','raw_label','candidate_match_count','best_distance','matched_original_splits','matched_original_labels','has_label_conflict'])
        for raw_path, raw_label in raws:
            rows = match_rows.get(str(raw_path), [])
            best = min((int(r['phash_distance']) for r in rows), default='')
            splits = sorted({r['original_split'] for r in rows})
            labels = sorted({r['original_label'] for r in rows})
            conflict = any(r['label_conflict'] == 'True' for r in rows)
            w.writerow([str(raw_path), raw_label, len(rows), best, ';'.join(splits), ';'.join(labels), conflict])

    with (out / 'unreadable_files.csv').open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f); w.writerow(['path','error'])
        w.writerows(unreadable_original + unreadable_raw)

    print('\nCROSS-MATCH AUDIT COMPLETE')
    print(f'Original hashes created: {len(original_hashes):,}')
    print(f'Unreadable original files: {len(unreadable_original):,}')
    print(f'Unreadable raw files: {len(unreadable_raw):,}')
    print(f'Raw images with >=1 candidate: {len(matched_raw):,}/{len(raws):,}')
    print(f'Candidate pairs: {pair_count:,}')
    print(f'Candidate pairs with label conflict: {label_conflict_count:,}')
    print(f'Distance counts: {dict(sorted(distance_counts.items()))}')
    print(f'Threshold: {args.max_distance}/64 pHash bits')
    print(f'Elapsed: {(time.time()-start)/60:.1f} minutes')
    print(f'Reports: {out}')
    print('IMPORTANT: pHash candidates are not confirmed duplicates or identity matches. Review before making dataset decisions.')

if __name__ == '__main__':
    main()
