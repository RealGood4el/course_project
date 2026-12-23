"""Read-only validation of the prepared CSV dataset. No re-splitting or edits."""
import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

SPLITS = ('train', 'val', 'test')
COORDS = ('xmin', 'ymin', 'xmax', 'ymax')
REFERENCE = Path(__file__).resolve().parents[1] / 'reference_results/final_comparison/protocol.json'

def sha256(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def read_table(path, required):
    with path.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        missing = set(required) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f'{path.name}: missing columns {sorted(missing)}')
        return list(reader), set(reader.fieldnames)

def check(root, size, reference=False):
    root = root.resolve()
    img_file, ann_file = root/'images.csv', root/'annotations.csv'
    rows, fields = read_table(img_file, ('image_id', 'path', 'split', 'source'))
    anns, ann_fields = read_table(ann_file, ('image_id', *COORDS))
    errors, warnings = [], []
    ids, paths, groups = {}, set(), defaultdict(lambda: defaultdict(set))
    counts, boxes, positive = Counter(), Counter(), defaultdict(set)
    for row in rows:
        iid, split, source = row['image_id'], row['split'], row['source']
        if not iid or iid in ids or split not in SPLITS or not source:
            errors.append(f'Invalid/duplicate id, split or source: {iid!r} {split!r}')
            continue
        ids[iid] = split
        counts[split] += 1
        rel = Path(row['path'])
        path = (root / rel).resolve()
        if not row['path'] or rel.is_absolute() or not path.is_relative_to(root) or path in paths:
            errors.append(f'Invalid, nonportable or duplicate path: {row["path"]}')
            continue
        paths.add(path)
        try:
            with Image.open(path) as im:
                im.load()
                if im.size != (size, size):
                    errors.append(f'Unexpected image size: {path.name}: {im.size}')
        except (OSError, ValueError) as e:
            errors.append(f'Cannot decode {path}: {e}')
        for field in ('original_image_id', 'group', 'robot_id', 'session_id'):
            value = (row.get(field) or '').strip()
            if value:
                groups[field][(source, value)].add(split)
    seen = set()
    for row in anns:
        iid = row['image_id']
        try:
            x1,y1,x2,y2 = (float(row[k]) for k in COORDS)
            if (iid not in ids or not all(math.isfinite(x) for x in (x1,y1,x2,y2))
                or not (0 <= x1 < x2 <= size and 0 <= y1 < y2 <= size)
                or ('class_id' in ann_fields and float(row['class_id']) != 0)):
                raise ValueError('invalid id, coordinates or class')
            key = (iid,x1,y1,x2,y2)
            if key in seen:
                errors.append(f'Duplicate CSV box: {iid}: {key[1:]}')
            seen.add(key)
            boxes[ids[iid]] += 1
            positive[ids[iid]].add(iid)
        except (ValueError, TypeError) as e:
            errors.append(f'Invalid annotation {iid}: {e}')
    for split in SPLITS:
        if not counts[split]:
            errors.append(f'Empty split: {split}')
    for field in ('original_image_id','group','robot_id','session_id'):
        if field not in fields:
            warnings.append(f'{field}: column absent; group independence cannot be verified')
            continue
        crossings = [k for k,v in groups[field].items() if len(v) > 1]
        if crossings:
            message = f'{field}: {len(crossings)} groups in multiple splits (examples: {crossings[:3]})'
            (errors if field == 'original_image_id' else warnings).append(message)
        if not groups[field]:
            warnings.append(f'{field}: no nonempty identifiers')
    checksums = {img_file.name:sha256(img_file), ann_file.name:sha256(ann_file)}
    split_counts = {k:{'images':counts[k], 'gt':boxes[k],
                       'negative_images':counts[k]-len(positive[k])} for k in SPLITS}
    if reference:
        protocol = json.loads(REFERENCE.read_text(encoding='utf-8'))
        expected = {'train':(1818,4464),'val':(173,434),'test':(86,246)}
        for split,(i,g) in expected.items():
            if (counts[split],boxes[split]) != (i,g):
                errors.append(f'Reference count mismatch: {split}')
        for filename,key in [('images.csv','images_csv_sha256'),('annotations.csv','annotations_csv_sha256')]:
            if checksums[filename] != protocol[key]:
                errors.append(f'Reference SHA-256 mismatch: {filename}')
    result = dict(root=str(root), image_size=size, counts=split_counts,
                  csv_sha256=checksums, reference=reference, warnings=warnings,
                  issues=len(errors), first_errors=errors[:30])
    print(json.dumps(result,ensure_ascii=False,indent=2))
    return not errors

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('dataset'))
    p.add_argument('--image-size',type=int,default=512)
    p.add_argument('--reference',action='store_true',help='Check counts and CSV hashes of final dataset')
    a = p.parse_args()
    if a.image_size < 1:
        p.error('image size must be positive')
    raise SystemExit(0 if check(a.root,a.image_size,a.reference) else 1)

if __name__ == '__main__':
    main()
