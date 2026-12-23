"""Benchmark real dataset batches and inference, using saved model settings.

Run from the root of the existing robot detector project. No training code,
dataset files or checkpoint is modified. Each fraction is a fresh process.
"""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import statistics
import subprocess
import sys
import time

MIB = 2 ** 20


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('dataset'))
    p.add_argument('--settings', type=Path, default=Path('results/D_exp43/settings.json'))
    p.add_argument('--checkpoint', type=Path, default=Path('results/D_exp43/best_model.pth'))
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    p.add_argument('--mode', choices=['scale', 'inference'], default='scale')
    p.add_argument('--epochs', type=int, default=3)
    p.add_argument('--threads', type=int, default=6)
    p.add_argument('--batch-size', type=int, default=None, help='Default: baseline batch size')
    p.add_argument('--seed', type=int, default=42, help='Subset selection and training seed')
    p.add_argument('--fractions', nargs='+', type=int, choices=[25, 50, 100], default=[25, 50, 100])
    p.add_argument('--images', type=int, default=30, help='Validation images for inference')
    p.add_argument('--warmup', type=int, default=5, help='Untimed inference passes')
    p.add_argument('--score-threshold', type=float, default=.70, help='Inference only')
    p.add_argument('--nms-threshold', type=float, default=.45, help='Inference only')
    p.add_argument('--top-k', type=int, default=100, help='Inference only')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--_child', type=int, choices=[25, 50, 100], help=argparse.SUPPRESS)
    a = p.parse_args()
    if min(a.epochs, a.threads, a.images, a.top_k) < 1 or a.warmup < 0:
        p.error('Positive epochs/threads/images/top-k; warmup >= 0')
    if a.batch_size is not None and a.batch_size < 1:
        p.error('batch-size must be positive')
    if not (0 <= a.score_threshold <= 1 and 0 <= a.nms_threshold <= 1):
        p.error('Thresholds must be in [0,1]')
    if len(set(a.fractions)) != len(a.fractions):
        p.error('Fractions must be unique')
    for key in ('root', 'settings', 'checkpoint', 'output'):
        setattr(a, key, getattr(a, key).resolve())
    return a


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n',
                    encoding='utf-8')


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def peak_ram_mib():
    # OS lifetime peak of resident/working-set memory. One process per scale
    # measurement and workers=0, so no worker memory is omitted.
    if sys.platform == 'win32':
        import psutil
        return psutil.Process().memory_info().peak_wset / MIB
    import resource
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return value / MIB if sys.platform == 'darwin' else value / 1024


def seed_all(torch, seed, device):
    random.seed(seed)
    torch.manual_seed(seed)
    if device.type == 'cuda':
        torch.cuda.manual_seed_all(seed)


def sync(torch, device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def machine(torch, device, args):
    import psutil
    return dict(
        system=platform.platform(), processor=platform.processor() or platform.machine(),
        physical_cores=psutil.cpu_count(logical=False), logical_cores=psutil.cpu_count(),
        ram_total_mib=psutil.virtual_memory().total / MIB,
        python=platform.python_version(), torch_version=str(torch.__version__),
        cuda_version=torch.version.cuda, device=str(device),
        gpu=torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
        gpu_total_mib=torch.cuda.get_device_properties(device).total_memory / MIB
            if device.type == 'cuda' else None, threads=args.threads, amp=False, seed=args.seed,
    )


def subset_indices(n, fraction, seed):
    if n < 1:
        raise ValueError('Empty training dataset')
    order = random.Random(seed).sample(range(n), n)
    count = min(n, max(1, math.floor(n * fraction / 100 + .5)))
    return sorted(order[:count])


def scale_child(args):
    import torch
    from torch.utils.data import DataLoader, Subset
    import train
    from src.dataset import RobotDataset, collate_batch

    settings = json.loads(args.settings.read_text(encoding='utf-8-sig'))
    if settings.get('mode') != 'D':
        raise ValueError('Expected D model settings')
    size, grid, stride = train.model_geometry(settings)
    device = train.resolve_device(args.device)
    torch.set_num_threads(args.threads)
    seed_all(torch, args.seed, device)
    batch_size = args.batch_size or int(settings['batch_size'])
    sigma = float(settings.get('gaussian_sigma', 0))
    dest = args.output / f'pct_{args._child:03d}'
    dest.mkdir(exist_ok=False)

    # Preparation: metadata/annotations + subset selection + loaders.
    # Images are decoded lazily inside the measured training/validation epochs.
    t0 = time.perf_counter()
    full = RobotDataset(args.root, split='train', use_augmentation=True,
                        gaussian_sigma=sigma, image_size=size, stride=stride)
    indices = subset_indices(len(full), args._child, args.seed)
    subset = Subset(full, indices)
    # run_epoch uses dataset geometry. Subset has no proxy attributes.
    subset.image_size, subset.stride, subset.grid_size = size, stride, grid
    train_loader = DataLoader(
        subset, batch_size=batch_size, shuffle=True, num_workers=0,
        collate_fn=collate_batch, generator=torch.Generator().manual_seed(args.seed),
        pin_memory=device.type == 'cuda',
    )
    val_loader = train.make_loader(
        args.root, 'val', batch_size, 0, args.seed + 1,
        gaussian_sigma=sigma, image_size=size, stride=stride, device=device,
    )
    prep_s = time.perf_counter() - t0
    selected = full.images.iloc[indices]
    selected.to_csv(dest / 'train_images.csv', index=False, encoding='utf-8-sig')
    val_loader.dataset.images.to_csv(dest / 'val_images.csv', index=False, encoding='utf-8-sig')

    # Fresh weights for all fractions, identical initialization seed.
    seed_all(torch, args.seed, device)
    sync(torch, device)
    t0 = time.perf_counter()
    model = train.build_model(settings).to(device)
    criterion = train.make_criterion(settings).to(device)
    opt_class = {'adamw': torch.optim.AdamW, 'adam': torch.optim.Adam}[settings['optimizer']]
    optimizer = opt_class(model.parameters(), lr=settings['lr'],
                          weight_decay=settings['weight_decay'],
                          betas=tuple(settings['adam_betas']), eps=settings['adam_eps'])
    sync(torch, device)
    setup_s = time.perf_counter() - t0

    rows = []
    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        tr = train.run_epoch(model, train_loader, criterion, optimizer, device=device, amp=False)
        sync(torch, device)
        train_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        # Fixed full validation split and historical evaluation threshold.
        va = train.run_epoch(model, val_loader, criterion, score_threshold=.5,
                             nms_threshold=settings['nms_threshold'], top_k=settings['top_k'],
                             device=device, amp=False, quality=bool(settings.get('quality', False)))
        sync(torch, device)
        val_s = time.perf_counter() - t0
        if int(tr['image']) != len(indices) or int(va['image']) != len(val_loader.dataset):
            raise RuntimeError('Unexpected number of processed images')
        row = dict(epoch=epoch, train_seconds=train_s, val_seconds=val_s,
                   total_epoch_seconds=train_s + val_s, train_images=int(tr['image']),
                   val_images=int(va['image']), train_loss=float(tr['loss']),
                   val_loss=float(va['loss']), val_ap50=float(va['ap50']),
                   train_images_per_second=len(indices)/train_s,
                   ram_peak_mib=peak_ram_mib(),
                   train_vram_allocated_mib=tr.get('peak_cuda_allocated_mib'),
                   train_vram_reserved_mib=tr.get('peak_cuda_reserved_mib'),
                   val_vram_allocated_mib=va.get('peak_cuda_allocated_mib'),
                   val_vram_reserved_mib=va.get('peak_cuda_reserved_mib'))
        rows.append(row)
        write_csv(dest / 'epochs.csv', rows)
        print(f"{args._child}% epoch {epoch}/{args.epochs}: "
              f"train={train_s:.2f}s val={val_s:.2f}s RAM={row['ram_peak_mib']:.1f} MiB",
              flush=True)

    def peak(keys):
        values = [r[k] for r in rows for k in keys if r[k] is not None]
        return max(values) if values else None

    summary = dict(fraction_pct=args._child, train_images=len(indices), full_train_images=len(full),
                   val_images=len(val_loader.dataset), train_batches=math.ceil(len(indices)/batch_size),
                   negative_train_images=sum(len(full.boxes.get(i, [])) == 0 for i in selected.image_id),
                   image_size=size, stride=stride, batch_size=batch_size, epochs=args.epochs,
                   metadata_prep_seconds=prep_s, model_setup_seconds=setup_s,
                   first_train_seconds=rows[0]['train_seconds'],
                   mean_train_seconds=statistics.mean(r['train_seconds'] for r in rows),
                   mean_val_seconds=statistics.mean(r['val_seconds'] for r in rows),
                   mean_total_epoch_seconds=statistics.mean(r['total_epoch_seconds'] for r in rows),
                   mean_train_images_per_second=len(indices)/statistics.mean(r['train_seconds'] for r in rows),
                   ram_peak_mib=peak_ram_mib(),
                   vram_peak_allocated_mib=peak(('train_vram_allocated_mib','val_vram_allocated_mib')),
                   vram_peak_reserved_mib=peak(('train_vram_reserved_mib','val_vram_reserved_mib')),
                   parameters=sum(p.numel() for p in model.parameters() if p.requires_grad))
    write_json(dest / 'summary.json', summary)
    write_json(dest / 'environment.json', machine(torch, device, args))
    print(json.dumps(summary, indent=2), flush=True)


def scale_parent(args):
    import pandas as pd

    args.output.mkdir(parents=True, exist_ok=False)
    images = pd.read_csv(args.root / 'images.csv', dtype={'image_id': str})
    if images.image_id.duplicated().any():
        raise ValueError('Duplicate image IDs')
    if not set(images.split) <= {'train', 'val', 'test'}:
        raise ValueError('Unexpected split in images.csv')
    stats = []
    for split in ('train', 'val', 'test'):
        group = images[images.split == split]
        paths = {args.root / p for p in group.path}
        stats.append(dict(split=split, images=len(group), unique_paths=len(paths),
                          image_file_bytes=sum(p.stat().st_size for p in paths)))
    write_csv(args.output / 'dataset_volume.csv', stats)
    write_json(args.output / 'protocol.json', dict(
        settings_path=str(args.settings), settings_sha256=sha256(args.settings),
        images_csv_sha256=sha256(args.root/'images.csv'),
        annotations_csv_sha256=sha256(args.root/'annotations.csv'),
        annotation_and_image_csv_bytes=sum((args.root/p).stat().st_size
                                          for p in ('images.csv','annotations.csv')),
        root=str(args.root), device=args.device, seed=args.seed, workers=0,
        fractions=args.fractions, epochs=args.epochs, threads=args.threads, amp=False,
        preparation='CSV, annotations, subset, DataLoaders; no eager image decoding',
        ram='OS process lifetime peak RSS/working set including imports, setup and epochs',
        vram='PyTorch peak allocated/reserved across train and validation epochs',
        timing='train and full fixed validation separately; full epoch excludes saving',
        selection='nested random subsets without replacement; fixed seed',
        score_threshold=.5))
    summaries = []
    for fraction in args.fractions:
        cmd = [sys.executable, str(Path(__file__).resolve()), '--mode','scale',
               '--root',str(args.root), '--settings',str(args.settings),
               '--device',args.device,'--epochs',str(args.epochs),
               '--threads',str(args.threads),'--seed',str(args.seed),
               '--output',str(args.output),'--_child',str(fraction)]
        if args.batch_size is not None:
            cmd += ['--batch-size',str(args.batch_size)]
        subprocess.run(cmd, check=True)
        summaries.append(json.loads((args.output/f'pct_{fraction:03d}'/'summary.json').read_text()))
        write_csv(args.output / 'summary.csv', summaries)
    print(f'Results: {args.output}', flush=True)


def inference(args):
    import torch
    from PIL import Image
    from src.dataset import RobotDataset
    from src.transform import to_tensor
    from src.decoder import decode_predictions
    import train

    dest = args.output
    dest.mkdir(parents=True, exist_ok=False)
    device = train.resolve_device(args.device)
    torch.set_num_threads(args.threads)
    seed_all(torch, args.seed, device)
    ckpt = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    settings = ckpt['settings']
    size, grid, stride = train.model_geometry(settings)
    model = train.build_model(settings)
    model.load_state_dict(ckpt['model_state'], strict=True)
    model = model.to(device).eval()
    dataset = RobotDataset(args.root, split='val', use_augmentation=False,
                           image_size=size, stride=stride)
    indices = random.Random(args.seed).sample(range(len(dataset)), min(args.images,len(dataset)))
    rows = []
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)

    def load_image(index):
        row = dataset.images.iloc[index]
        with Image.open(args.root / row['path']) as opened:
            image = opened.convert('RGB')
        if image.size != (size,size):
            raise ValueError(f'Unexpected image size: {image.size}')
        return to_tensor(image).unsqueeze(0).to(device)

    def decode(logits):
        return decode_predictions(logits.float().cpu(), score_threshold=args.score_threshold,
                                  nms_threshold=args.nms_threshold, top_k=args.top_k,
                                  image_size=size, stride=stride)

    with torch.inference_mode():
        for j in range(args.warmup):
            decode(model(load_image(indices[j % len(indices)])))
            sync(torch, device)
        for index in indices:
            sync(torch, device)
            start = time.perf_counter()
            x = load_image(index)
            sync(torch, device)
            ready = time.perf_counter()
            logits = model(x)
            sync(torch, device)
            forwarded = time.perf_counter()
            decode(logits)
            sync(torch, device)
            end = time.perf_counter()
            rows.append(dict(image_id=str(dataset.images.iloc[index]['image_id']),
                             preprocessing_ms=(ready-start)*1000,
                             forward_ms=(forwarded-ready)*1000,
                             decoding_ms=(end-forwarded)*1000,
                             full_detection_ms=(end-start)*1000))
    write_csv(dest / 'inference_images.csv', rows)
    stats = {}
    for key in ('preprocessing_ms','forward_ms','decoding_ms','full_detection_ms'):
        values = [r[key] for r in rows]
        stats[key] = dict(mean=statistics.mean(values), median=statistics.median(values),
                          min=min(values), max=max(values),
                          p95=sorted(values)[max(0,math.ceil(.95*len(values))-1)])
    report = dict(**machine(torch,device,args), checkpoint=str(args.checkpoint),
                  checkpoint_sha256=sha256(args.checkpoint), image_size=size,
                  stride=stride, images=len(rows), batch_size=1, warmup=args.warmup,
                  score_threshold=args.score_threshold,nms_threshold=args.nms_threshold,top_k=args.top_k,
                  parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                  ram_peak_mib=peak_ram_mib(),
                  vram_peak_allocated_mib=torch.cuda.max_memory_allocated(device)/MIB if device.type=='cuda' else None,
                  vram_peak_reserved_mib=torch.cuda.max_memory_reserved(device)/MIB if device.type=='cuda' else None,
                  latency=stats, sequential_fps=1000/stats['full_detection_ms']['mean'])
    write_json(dest/'inference_summary.json',report)
    print(json.dumps(report,indent=2),flush=True)


def main():
    args = parse_args()
    if args._child is not None:
        scale_child(args)
    elif args.mode == 'scale':
        scale_parent(args)
    else:
        inference(args)


if __name__ == '__main__':
    main()
