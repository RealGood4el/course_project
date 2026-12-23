"""Visual diagnosis of A/B/C/D robot detectors. Place next to train.py."""
import argparse
import json
import shutil
from pathlib import Path

import pandas as pd
import torch
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader

from config import IMAGE_SIZE
from train import build_model, model_geometry, resolve_device
from src.dataset import RobotDataset, collate_batch
from src.decoder import decode_predictions, box_iou
from src.metrics import DetectionMetrics

PROJECT = Path(__file__).resolve().parent
COLORS = {'gt': (250, 210, 40), 'tp': (40, 230, 90), 'fp': (255, 65, 65),
          'fn': (255, 155, 30)}


def project_path(path):
    p = Path(path)
    return p if p.is_absolute() else PROJECT / p


def match_predictions(pred, truth, score_threshold):
    """Same greedy matching as DetectionMetrics at IoU=0.5.
    FP subtypes are geometric diagnostics, not semantic classifications.
    """
    boxes, scores = pred['boxes'], pred['scores']
    overlaps = box_iou(boxes, truth)
    matched = torch.zeros(len(truth), dtype=torch.bool)
    records = []
    for i in scores.argsort(descending=True, stable=True).tolist():
        score = float(scores[i])
        best_iou = float(overlaps[i].max()) if len(truth) else 0.0
        gt_index = None
        if len(truth) and (~matched).any():
            value, j = overlaps[i].masked_fill(matched, 0).max(dim=0)
            if float(value) >= 0.5:
                gt_index = int(j)
                matched[j] = True
        tp = gt_index is not None
        kind = ('TP' if tp else 'duplicate' if best_iou >= 0.5 else
                'partial_overlap' if best_iou >= 0.1 else 'low_overlap')
        records.append(dict(score=score, tp=int(tp), kind=kind,
                            selected=int(score >= score_threshold),
                            matched_gt=gt_index, best_iou=best_iou,
                            xmin=float(boxes[i, 0]), ymin=float(boxes[i, 1]),
                            xmax=float(boxes[i, 2]), ymax=float(boxes[i, 3])))
    # Only matches above the operating threshold count as detected GT.
    found = {r['matched_gt'] for r in records if r['selected'] and r['tp']}
    missed = [j for j in range(len(truth)) if j not in found]
    selected = [r for r in records if r['selected']]
    tp = sum(r['tp'] for r in selected)
    fp = len(selected) - tp
    fn = len(missed)
    stats = dict(gt=len(truth), candidates=len(records), detections=len(selected),
                 tp=tp, fp=fp, fn=fn,
                 precision=tp / max(tp + fp, 1), recall=tp / max(len(truth), 1),
                 f1=2 * tp / max(2 * tp + fp + fn, 1),
                 fp_duplicate=sum(r['kind'] == 'duplicate' for r in selected),
                 fp_partial_overlap=sum(r['kind'] == 'partial_overlap' for r in selected),
                 fp_low_overlap=sum(r['kind'] == 'low_overlap' for r in selected))
    return records, missed, stats


def image_from_tensor(tensor, size):
    rgb = (tensor.detach().cpu().clamp(0, 1) * 255).round().to(torch.uint8)
    rgb = rgb.permute(1, 2, 0).contiguous()
    return Image.frombytes('RGB', (rgb.shape[1], rgb.shape[0]), rgb.numpy().tobytes()).resize(
        (size, size), Image.Resampling.BILINEAR)


def draw_box(draw, box, color, size, width=2, label=None, *, image_size=IMAGE_SIZE):
    factor = size / image_size
    x1, y1, x2, y2 = [min(size - 1, max(0, round(float(x) * factor))) for x in box]
    draw.rectangle((x1, y1, x2, y2), outline=color, width=width)
    if label:
        bb = draw.textbbox((0, 0), label)
        tw, th = bb[2] - bb[0] + 6, bb[3] - bb[1] + 5
        xx, yy = min(x1, max(0, size - tw)), max(0, y1 - th)
        draw.rectangle((xx, yy, xx + tw, yy + th), fill=color)
        draw.text((xx + 3, yy + 2 - bb[1]), label, fill=(0, 0, 0))


def draw_ground_truth(base, truth, *, image_size=IMAGE_SIZE):
    im = base.copy()
    draw = ImageDraw.Draw(im)
    for box in truth:
        draw_box(draw, box, COLORS['gt'], im.width, width=2, image_size=image_size)
    return im


def draw_predictions(base, truth, records, missed, max_draw, *, image_size=IMAGE_SIZE):
    im = draw_ground_truth(base, truth, image_size=image_size)
    draw = ImageDraw.Draw(im)
    # Limit only the picture, never the numerical metrics. Default: no limit.
    selected = [r for r in records if r['selected']]
    if max_draw:
        selected = selected[:max_draw]
    # Draw low-confidence FP first and TP last for visibility.
    for r in sorted(selected, key=lambda x: (x['tp'], x['score'])):
        box = [r[k] for k in ('xmin', 'ymin', 'xmax', 'ymax')]
        draw_box(draw, box, COLORS['tp' if r['tp'] else 'fp'], im.width,
                 width=2, label=f"{r['score']:.3f}", image_size=image_size)
    for j in missed:
        draw_box(draw, truth[j], COLORS['fn'], im.width, width=3, label='FN', image_size=image_size)
    return im, len(selected)


def heatmap_image(base, logits, truth, *, image_size=IMAGE_SIZE):
    # Fixed scale [0,1] across every image and model (no min-max rescaling).
    scores = logits[0].sigmoid().cpu().flatten().tolist()
    colors = []
    for v in scores:
        # Dark blue -> cyan -> yellow -> red.
        t = 3 * v
        if t < 1:
            rgb = (0, round(220*t), round(100+155*t))
        elif t < 2:
            rgb = (round(255*(t-1)), round(220+35*(t-1)), round(255*(2-t)))
        else:
            rgb = (255, round(255*(3-t)), 0)
        colors.append(rgb)
    heat = Image.new('RGB', (logits.shape[-1], logits.shape[-2]))
    heat.putdata(colors)
    heat = heat.resize(base.size, Image.Resampling.NEAREST)
    im = Image.blend(base, heat, 0.6)
    draw = ImageDraw.Draw(im)
    for b in truth:
        x = float((b[0]+b[2])/2) * im.width / image_size
        y = float((b[1]+b[3])/2) * im.height / image_size
        draw.line((x-5,y,x+5,y), fill='white', width=2)
        draw.line((x,y-5,x,y+5), fill='white', width=2)
    return im


def panel_sheet(panels, size, footer, heading):
    gap, header, title_h, foot = 10, 28, 28, 32
    rows = (len(panels) + 1) // 2
    canvas = Image.new('RGB', (2*size+3*gap, header+rows*(size+title_h+gap)+foot), '#18202a')
    draw = ImageDraw.Draw(canvas)
    draw.text((gap, 8), heading[:140], fill='white')
    for i, (image, label) in enumerate(panels):
        x = gap+(i%2)*(size+gap)
        y = header+(i//2)*(size+title_h+gap)
        draw.text((x, y+5), label, fill='white')
        canvas.paste(image, (x, y+title_h))
    draw.text((gap, canvas.height-foot+8), footer, fill='white')
    return canvas


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', default=None, help='Dataset root; default from checkpoint')
    p.add_argument('--device', choices=['cpu','cuda','auto'], default='cpu')
    p.add_argument('--amp', action=argparse.BooleanOptionalAction, default=False)
    p.add_argument('--image-size', type=int, default=None, help='Optional check against checkpoint input size')
    p.add_argument('--experiment', default='02')
    p.add_argument('--modes', nargs='+', choices=['A','B','C','D'], default=['A','B','C'])
    p.add_argument('--checkpoint', choices=['best_model.pth','last_model.pth'], default='best_model.pth')
    p.add_argument('--output', default=None)
    p.add_argument('--score_threshold', type=float, default=0.5)
    p.add_argument('--nms-threshold', type=float, default=0.45)
    p.add_argument('--top-k', type=int, default=100)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--batch_size', type=int, default=4)
    p.add_argument('--limit', type=int, default=0, help='0 = all validation images; otherwise first N')
    p.add_argument('--panel-size', type=int, default=480)
    p.add_argument('--max-draw', type=int, default=0, help='0 = draw every selected prediction')
    p.add_argument('--error-count', type=int, default=10, help='Worst images per model and category')
    p.add_argument('--cache-logits', action='store_true', help='Save raw logits for later postprocessing experiments')
    args = p.parse_args()
    if not 0 <= args.score_threshold <= 1 or not 0 <= args.nms_threshold <= 1:
        p.error('Thresholds must be in [0,1]')
    if min(args.threads,args.batch_size,args.top_k) < 1 or args.panel_size < 320 or min(args.limit,args.max_draw,args.error_count) < 0:
        p.error('Invalid numeric argument')
    if len(set(args.modes)) != len(args.modes) or not args.experiment.isdigit():
        p.error('Use unique modes and numeric experiment identifier')
    return args


@torch.inference_mode()
def main():
    args = parse_args()
    torch.set_num_threads(args.threads)
    device = resolve_device(args.device)
    if args.amp and device.type != 'cuda':
        raise ValueError('AMP requires CUDA')
    output = project_path(args.output or f'results/visualization_exp{args.experiment}')
    geometry = None
    roots = set()
    if output.exists():
        raise FileExistsError(f'Output already exists: {output}. Choose a new --output.')
    models, checkpoint_info = {}, {}
    for mode in args.modes:
        path = PROJECT/'results'/f'{mode}_exp{args.experiment}'/args.checkpoint
        ckpt = torch.load(path, map_location='cpu', weights_only=True)
        settings = ckpt['settings']
        if settings['mode'] != mode:
            raise ValueError(f'Incompatible checkpoint: {path}')
        size, grid, stride = model_geometry(settings)
        if args.image_size is not None and size != args.image_size:
            raise ValueError(f'--image-size differs from checkpoint: {path}')
        if geometry is not None and geometry != (size, grid, stride):
            raise ValueError('Different input sizes or grid steps: visualize separately and compare using test.py --baseline')
        geometry = (size, grid, stride)
        if settings.get('root'):
            roots.add(project_path(settings['root']).resolve())
        model = build_model(settings)
        model.load_state_dict(ckpt['model_state'], strict=True)
        models[mode] = model.eval().to(device)
        checkpoint_info[mode] = dict(path=str(path), epoch=ckpt.get('epoch'),
                                     training_settings=settings)
        print(f'Loaded {mode}: epoch {ckpt.get("epoch")}', flush=True)
    image_size, grid_size, stride = geometry
    if args.root is None:
        if len(roots) != 1:
            raise ValueError('Specify --root: checkpoints have missing or different dataset roots')
        root = next(iter(roots))
    else:
        root = project_path(args.root).resolve()
    args.root = str(root)
    args.output = str(output)
    args.image_size = image_size
    args.device = str(device)
    dataset = RobotDataset(root, split='val', use_augmentation=False,
                           image_size=image_size, stride=stride)
    count = min(args.limit,len(dataset)) if args.limit else len(dataset)
    subset = torch.utils.data.Subset(dataset, list(range(count)))
    loader = DataLoader(subset, batch_size=args.batch_size, shuffle=False,
                        num_workers=0, collate_fn=collate_batch, pin_memory=device.type == 'cuda')
    for folder in ('comparisons','heatmaps','false_positives','missed_objects'):
        (output/folder).mkdir(parents=True, exist_ok=True)
    metrics = {m: DetectionMetrics(iou_threshold=0.5, score_threshold=args.score_threshold) for m in models}
    stats_rows, prediction_rows, cache = [], [], []
    index = 0
    for batch in loader:
        images, truths = batch['images'], batch['boxes']
        ids = batch['images_ids']  # Actual key in supplied dataset.py.
        batch_device = images.to(device, non_blocking=device.type == 'cuda')
        logits = {}
        for m, model in models.items():
            with torch.autocast(device_type=device.type, enabled=args.amp):
                pred = model(batch_device)
            pred = pred.float().cpu()
            if not torch.isfinite(pred).all():
                raise ValueError(f'Non-finite logits: {m}')
            logits[m] = pred
        decoded = {m: decode_predictions(logits[m], score_threshold=0.0,
                    nms_threshold=args.nms_threshold, top_k=args.top_k,
                    image_size=image_size, stride=stride) for m in models}
        for m in models:
            metrics[m].update(decoded[m], truths)
        for j, image_id in enumerate(ids):
            row = dataset.images.iloc[index]
            source = str(row.get('source',''))
            filename = f'{index+1:04d}.png'
            truth = truths[j]
            base = image_from_tensor(images[j], args.panel_size)
            comparison = [(draw_ground_truth(base,truth,image_size=image_size), f'Ground truth | GT={len(truth)}')]
            heatmaps = [(draw_ground_truth(base,truth,image_size=image_size), f'Ground truth | GT={len(truth)}')]
            for m in models:
                pred = decoded[m][j]
                records, missed, stats = match_predictions(pred, truth, args.score_threshold)
                painted, shown = draw_predictions(base,truth,records,missed,args.max_draw,image_size=image_size)
                comparison.append((painted, f'{m} | TP={stats["tp"]} FP={stats["fp"]} FN={stats["fn"]} | shown={shown}'))
                heatmaps.append((heatmap_image(base,logits[m][j],truth,image_size=image_size), f'{m} | max score={float(logits[m][j,0].sigmoid().max()):.4f}'))
                common = dict(image_id=str(image_id), source=source, image_path=str(row['path']), file=filename, mode=m)
                stats_rows.append({**common, **stats})
                prediction_rows.extend({**common, **r} for r in records)
            heading = f'{index+1}/{count} | {image_id} | {source}'
            panel_sheet(comparison,args.panel_size,'GT=yellow | TP=green | FP=red | FN=orange | labels=confidence',heading).save(output/'comparisons'/filename)
            panel_sheet(heatmaps,args.panel_size,'Fixed scale: dark blue=0, cyan/yellow=mid, red=1 | white cross=GT center',heading).save(output/'heatmaps'/filename)
            if args.cache_logits:
                cache.append(dict(image_id=str(image_id), boxes=truth.clone(),
                                  logits={m:logits[m][j].clone() for m in models}))
            index += 1
        print(f'Processed {index}/{count}', flush=True)
    stats_df = pd.DataFrame(stats_rows)
    stats_df.to_csv(output/'statistics.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(prediction_rows,columns=['image_id','source','image_path','file','mode','score','tp','kind','selected','matched_gt','best_iou','xmin','ymin','xmax','ymax']).to_csv(output/'predictions.csv',index=False,encoding='utf-8-sig')
    summary, curves = {}, []
    # Reuse project metric class: AP50 is independent of score_threshold here.
    thresholds = sorted(set([0.0,1.0,0.99,0.995,0.999,args.score_threshold] + [i/20 for i in range(1,20)]))
    for m,metric in metrics.items():
        result = metric.compute()
        frame = stats_df[stats_df['mode']==m]
        for k in ('tp','fp','fn','gt'):
            assert int(frame[k].sum()) == result[k], f'Inconsistent {m} {k}'
        summary[m] = {**result, 'images':count, 'fp_per_image':result['fp']/count,
                      **{k:int(frame[k].sum()) for k in ('fp_duplicate','fp_partial_overlap','fp_low_overlap')}}
        for threshold in thresholds:
            metric.score_threshold = threshold
            curves.append(dict(mode=m,score_threshold=threshold,**metric.compute()))
        metric.score_threshold = args.score_threshold
        for column,folder in [('fp','false_positives'),('fn','missed_objects')]:
            worst = frame[frame[column]>0].sort_values(column,ascending=False,kind='stable').head(args.error_count)
            for rank,(_,r) in enumerate(worst.iterrows(),1):
                dest = output/folder/f'{m}_{rank:02d}_{column}{r[column]}_{r["file"]}'
                shutil.copyfile(output/'comparisons'/r['file'],dest)
    pd.DataFrame(curves).to_csv(output/'thresholds.csv',index=False,encoding='utf-8-sig')
    (output/'summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf-8')
    metadata = dict(args=vars(args), split='val', images=count, complete_validation=count==len(dataset),
                    image_size=image_size,grid_size=grid_size,stride=stride,checkpoints=checkpoint_info,
                    iou_threshold=0.5)
    (output/'visualization_settings.json').write_text(json.dumps(metadata,indent=2,ensure_ascii=False),encoding='utf-8')
    if args.cache_logits:
        torch.save(dict(metadata=metadata, samples=cache),output/'raw_logits.pth')
    print(json.dumps(summary,indent=2,ensure_ascii=False),flush=True)
    print(f'Saved to {output}',flush=True)


if __name__ == '__main__':
    main()
