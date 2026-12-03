#!/usr/bin/env python3
"""Convert frozen VOC target CSVs into official CoCo MLDataset format.

CoCo train.py uses data/<data>/test.txt as VALIDATION when selecting best EMA.
Hence test.txt is deliberately EvalVal166, while holdout_test.txt is Test475.
No image data is copied. Existing frozen CSVs are never modified.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

LABELS = ('dog', 'chair', 'sofa')
SPLITS = {'train': 'train.csv', 'calibration': 'calibration.csv',
          'val': 'val.csv', 'holdout_test': 'test.csv'}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_rows(src, check_images):
    with src.open('r', encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        required = {'image_id', 'image_path', *LABELS}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f'{src} missing columns: {required - set(reader.fieldnames or [])}')
        rows = []
        for line_no, row in enumerate(reader, 2):
            image_path = row['image_path'].strip()
            if not image_path or '\t' in image_path or '\n' in image_path:
                raise ValueError(f'{src}:{line_no}: invalid image_path')
            if check_images and not Path(image_path).is_file():
                raise FileNotFoundError(f'{src}:{line_no}: image missing: {image_path}')
            vals = [row[k].strip() for k in LABELS]
            if any(x not in {'0', '1'} for x in vals):
                raise ValueError(f'{src}:{line_no}: non-binary labels: {vals}')
            if not any(x == '1' for x in vals):
                raise ValueError(f'{src}:{line_no}: all-negative image requires loader patch')
            rows.append({'image_id': row['image_id'].strip(), 'path': image_path,
                         'labels': [label for label, value in zip(LABELS, vals) if value == '1']})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--target-dir', type=Path, required=True,
                    help='Directory containing train.csv, calibration.csv, val.csv, test.csv')
    ap.add_argument('--out-dir', type=Path, required=True,
                    help='e.g. CoCo/data/voc_target3_official')
    ap.add_argument('--check-images', action='store_true',
                    help='Verify image files exist on this machine')
    args = ap.parse_args()
    inputs = {name: args.target_dir / filename for name, filename in SPLITS.items()}
    for name, path in inputs.items():
        if not path.is_file():
            raise FileNotFoundError(f'{name}: {path}')
    rows = {name: load_rows(path, args.check_images) for name, path in inputs.items()}
    expected = {'train': 282, 'calibration': 100, 'val': 166, 'holdout_test': 475}
    for name, n in expected.items():
        if len(rows[name]) != n:
            raise ValueError(f'Frozen split size mismatch: {name}={len(rows[name])}; expected {n}')
    ids = {name: {r['image_id'] for r in rr} for name, rr in rows.items()}
    for name, rr in rows.items():
        if len(ids[name]) != len(rr):
            raise ValueError(f'Duplicate image_id inside {name}')
    for i, a in enumerate(SPLITS):
        for b in list(SPLITS)[i+1:]:
            if ids[a] & ids[b]:
                raise ValueError(f'Image ID leakage: {a} vs {b}: {len(ids[a] & ids[b])}')
    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        raise FileExistsError(f'Output directory already contains files: {args.out_dir}')
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / 'label.txt').write_text('\n'.join(LABELS) + '\n', encoding='utf8')
    for name, rr in rows.items():
        outname = 'test.txt' if name == 'val' else name + '.txt'
        text = ''.join(f"{r['path']}\t{','.join(r['labels'])}\n" for r in rr)
        (args.out_dir / outname).write_text(text, encoding='utf8')
    manifest = {
        'protocol': 'Frozen VOC Target3 for CoCo official architecture',
        'labels': list(LABELS), 'split_sizes': {k: len(v) for k,v in rows.items()},
        'important': 'CoCo train.py validates on test.txt; here test.txt=EvalVal166, holdout_test.txt=Test475',
        'input_csv_sha256': {k: digest(v) for k,v in inputs.items()},
        'output_files': ['label.txt','train.txt','calibration.txt','test.txt','holdout_test.txt'],
        'check_images': args.check_images,
    }
    (args.out_dir / 'conversion_manifest.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False)+'\n', encoding='utf8')
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    print('SUCCESS: source CSVs unchanged; output only in', args.out_dir)

if __name__ == '__main__':
    main()
