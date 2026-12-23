"""Запуск обучения модели."""

import argparse
import csv
import json
import math
from pathlib import Path
import random
import time
import torch
from torch.utils.data import DataLoader
import config as cfg
from src.dataset import RobotDataset, collate_batch
from src.model import RobotDetector, DeepRobotDetector
from src.loss import DetectionLoss, validate_quality_targets
from src.decoder import decode_predictions, box_iou
from src.metrics import DetectionMetrics


def seed_worker(worker_id):
    random.seed(torch.initial_seed() % (2**32))

DEEP_KEYS = ('stem_channels', 'stage_channels', 'stage_blocks',
             'stage_dilations', 'fusion_channels', 'head_channels',
             'activation', 'decoupled_head', 'upsample_mode')


def add_model_arguments(p):
    """Shared options for train.py and train_all.py."""
    p.add_argument('--image-size', type=int, default=None)
    p.add_argument('--output-stride', type=int, choices=(4, 8), default=8,
                   help='Output grid step in input pixels. Step 4 is available for model D only.')
    p.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default=None)
    p.add_argument('--amp', action=argparse.BooleanOptionalAction, default=cfg.AMP)
    p.add_argument('--stem-channels', type=int, default=cfg.STEM_CHANNELS)
    p.add_argument('--stage-channels', nargs=4, type=int, default=cfg.STAGE_CHANNELS)
    p.add_argument('--stage-blocks', nargs=4, type=int, default=cfg.STAGE_BLOCKS)
    p.add_argument('--stage-dilations', nargs=4, type=int, default=cfg.STAGE_DILATIONS)
    p.add_argument('--fusion-channels', type=int, default=cfg.FUSION_CHANNELS)
    p.add_argument('--head-channels', type=int, default=cfg.HEAD_CHANNELS)
    p.add_argument('--activation', choices=['relu', 'leaky_relu', 'silu'], default=cfg.ACTIVATION)
    p.add_argument('--decoupled-head', action=argparse.BooleanOptionalAction, default=cfg.DECOUPLED_HEAD)
    p.add_argument('--upsample-mode', choices=['nearest', 'bilinear'], default=cfg.UPSAMPLE_MODE)
    p.add_argument('--optimizer', choices=['adam', 'adamw'], default='adamw')
    p.add_argument('--adam-betas', nargs=2, type=float, default=cfg.ADAM_BETAS)
    p.add_argument('--adam-eps', type=float, default=cfg.ADAM_EPS)
    p.add_argument('--offset-weight', type=float, default=cfg.OFFSET_WEIGHT)
    p.add_argument('--size-weight', type=float, default=cfg.SIZE_WEIGHT)
    p.add_argument('--smooth-l1-beta', type=float, default=cfg.SMOOTH_L1_BETA)
    p.add_argument('--hard-negative-fraction', type=float, default=0.10)
    p.add_argument('--hard-negative-mix', type=float, default=0.0)
    p.add_argument('--quality-target-mix', type=float, default=0.0,
                   help='Weight of box IoU in the confidence target of labeled centers (0–1).')


def resolve_device(name):
    if name == 'auto':
        name = 'cuda' if torch.cuda.is_available() else 'cpu'
    if name == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA недоступна: проверьте GPU, драйвер и сборку PyTorch')
    if name not in ('cpu', 'cuda'):
        raise ValueError(f'Unsupported device: {name}')
    return torch.device(name)


def model_geometry(settings):
    """Return image size, grid size and stride from training or checkpoint settings."""
    image_size = settings.get('image_size', cfg.IMAGE_SIZE)
    stride = settings.get('stride', 8)
    if type(stride) is not int or stride not in (4, 8):
        raise ValueError('Output stride must be 4 or 8')
    if stride == 4 and settings['mode'] != 'D':
        raise ValueError('Output stride 4 is available for model D only')
    if type(image_size) is not int or image_size < 32 or image_size % 32:
        raise ValueError('image_size must be a positive multiple of 32')
    grid_size = image_size // stride
    if settings.get('grid_size', grid_size) != grid_size:
        raise ValueError('Grid size must equal image_size / stride')
    return image_size, grid_size, stride


def model_settings(args):
    deep = args.mode == 'D'
    settings = {'mode': args.mode, 'architecture': 'deep' if deep else 'legacy',
                'dilation': args.dilation, 'stride': getattr(args, 'output_stride', 8),
                'image_size': args.image_size if args.image_size is not None else
                              (cfg.TRAIN_IMAGE_SIZE if deep else cfg.IMAGE_SIZE)}
    _, settings['grid_size'], _ = model_geometry(settings)
    if deep:
        if args.dilation != 1:
            raise ValueError('Mode D: use --stage-dilations, not --dilation')
        settings.update({key: getattr(args, key) for key in DEEP_KEYS})
        settings.update(bn_eps=cfg.BN_EPS, bn_momentum=cfg.BN_MOMENTUM)
    return settings


def build_model(settings):
    """Restore architecture from checkpoint, never infer it from tensor shapes."""
    mode = settings['mode']
    _, _, stride = model_geometry(settings)
    architecture = settings.get('architecture', 'legacy' if mode in 'ABC' else 'deep')
    if architecture == 'legacy' and mode in ('A', 'B', 'C'):
        return RobotDetector(mode, dilation=settings.get('dilation', 1))
    if architecture != 'deep' or mode != 'D':
        raise ValueError(f'Unknown architecture/mode: {architecture}/{mode}')
    # The stage-1 constructor reads BN settings from config at construction.
    # Temporarily restore the saved values, then restore config defaults.
    old_eps, old_momentum = cfg.BN_EPS, cfg.BN_MOMENTUM
    try:
        cfg.BN_EPS = settings['bn_eps']
        cfg.BN_MOMENTUM = settings['bn_momentum']
        return DeepRobotDetector(output_stride=stride, **{key: settings[key] for key in DEEP_KEYS})
    finally:
        cfg.BN_EPS, cfg.BN_MOMENTUM = old_eps, old_momentum


def make_criterion(settings):
    return DetectionLoss(
        offset_weight=settings.get('offset_weight', 2.0),
        size_weight=settings.get('size_weight', 2.0),
        negative_weight=settings.get('negative_weight', 1.0),
        focal_gamma=settings.get('focal_gamma', 0.0),
        smooth_l1_beta=settings.get('smooth_l1_beta', 1.0),
        hard_negative_fraction=settings.get('hard_negative_fraction', 0.10),
        hard_negative_mix=settings.get('hard_negative_mix', 0.0),
        quality_target_mix=settings.get('quality_target_mix', 0.0),
        image_size=settings.get('image_size', cfg.IMAGE_SIZE),
        stride=settings.get('stride', cfg.STRIDE))


def make_loader(root, split, batch_size, workers, seed, gaussian_sigma=0.0, *,
                image_size=cfg.IMAGE_SIZE, stride=cfg.STRIDE, device='cpu'):
    training = split == 'train'
    dataset = RobotDataset(root, split=split, use_augmentation=training,
                           gaussian_sigma=gaussian_sigma, image_size=image_size, stride=stride)
    return DataLoader(dataset, batch_size=batch_size, shuffle=training,
                      num_workers=workers, collate_fn=collate_batch,
                      generator=torch.Generator().manual_seed(seed), worker_init_fn=seed_worker,
                      pin_memory=torch.device(device).type == 'cuda')


QUALITY_CRITERIA = {
    'ap50':(0.70, 25), 'precision': (0.85, 20),
    'recall': (0.85, 20), 'mean_iou': (0.75, 10),
    'custom_ap50': (0.65, 20), 'negative_fp_per_image': (0.10, 5),
}

def quality_score(values):
    """Q v1.0, 0--100. Missing inputs are errors, never silently zeroed."""
    points = {}
    for key, (target, weight) in QUALITY_CRITERIA.items():
        value = float(values[key])
        if not math.isfinite(value) or value < 0:
            raise ValueError(f'Invalid Q component: {key}={value}')
        if key == 'negative_fp_per_image':
            normalized = 1.0 if value == 0 else min(1.0, target / value)
        else:
            normalized = min(1.0, value / target)
        points[key] = weight * normalized
    return sum(points.values())


class QualityAccumulator:
    """Компоненты оценки Q.

    Среднее значение IoU использует центральную ячейку GT (oracle), а не IoU выбранного по TP.
    Кастомный AP вычисляется с использованием той же метрики проекта и всех кандидатов.
    """
    def __init__(self, dataset, score_threshold, image_size, stride):
        if score_threshold != 0.5:
            raise ValueError('Historical Q requires score_threshold=0.5')
        self.size, self.stride = image_size, stride
        self.grid = image_size // stride
        self.sources = {str(r.image_id): str(r.source)
                        for r in dataset.images.itertuples(index=False)}
        if len(self.sources) != len(dataset.images):
            raise ValueError('Duplicate validation image IDs')
        self.custom = DetectionMetrics(iou_threshold=0.5, score_threshold=0.5)
        self.custom_gt = self.negative_images = self.negative_fp = 0
        self.iou_sum = 0.0
        self.objects = 0

    def update(self, logits, decoded, truths, ids):
        for item, pred, raw_truth, image_id in zip(logits, decoded, truths, ids, strict=True):
            truth = raw_truth.cpu().float()
            if self.sources[str(image_id)] == 'custom':
                self.custom.update([pred], [truth])
                self.custom_gt += len(truth)
            if not len(truth):
                self.negative_images += 1
                self.negative_fp += int((pred['scores'] >= 0.5).sum())
                continue
            # Exact center-cell geometry from diagnose_localization.py.
            center = (truth[:, :2].double() + truth[:, 2:].double()) / 2
            xy = (center / self.stride).long().clamp(0, self.grid - 1)
            x, y = xy.unbind(1)
            cx = self.stride * (x + item[1, y, x].sigmoid())
            cy = self.stride * (y + item[2, y, x].sigmoid())
            wh = item[3:5, y, x].clamp(
                math.log(.001 / self.stride),
                math.log(4 * self.size / self.stride)).exp() * self.stride
            w, h = wh[0], wh[1]
            boxes = torch.stack((cx - w/2, cy - h/2, cx + w/2, cy + h/2),
                                dim=1).clamp(0, self.size)
            self.iou_sum += float(box_iou(boxes, truth).diagonal().sum())
            self.objects += len(truth)

    def compute(self, metrics):
        if not self.objects or not self.custom_gt or not self.negative_images:
            raise ValueError('Q requires GT, custom GT and negative validation images')
        result = {
            'mean_iou': self.iou_sum / self.objects,
            'custom_ap50': float(self.custom.compute()['ap50']),
            'negative_fp_per_image': self.negative_fp / self.negative_images,
            'negative_images': self.negative_images,
        }
        result['q'] = quality_score({**metrics, **result})
        return result


def run_epoch(model, loader, criterion, optimizer=None, score_threshold=cfg.SCORE_THRESHOLD,
              nms_threshold=cfg.NMS_THRESHOLD, top_k=cfg.TOP_K, *, device=None,
              amp=False, scaler=None, quality=False):
    training = optimizer is not None
    device = next(model.parameters()).device if device is None else torch.device(device)
    cuda = device.type == 'cuda'
    if amp and not cuda:
        raise ValueError('AMP requires CUDA in this implementation')
    if training and amp and (scaler is None or not scaler.is_enabled()):
        raise ValueError('AMP training requires an enabled persistent GradScaler')
    model.train(training)
    criterion.train(training)
    metrics = None if training else DetectionMetrics(score_threshold=score_threshold)
    image_size = loader.dataset.image_size
    stride = loader.dataset.stride
    if quality and training:
        raise ValueError('Q is validation-only')
    q_acc = QualityAccumulator(loader.dataset, score_threshold, image_size, stride) if quality else None
    sums = dict(loss=0.0, object=0.0, offset=0.0, size=0.0)
    count = collisions = 0
    if cuda:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    with torch.set_grad_enabled(training):
        for batch in loader:
            images = batch['images'].to(device, non_blocking=cuda)
            targets = batch['targets'].to(device, non_blocking=cuda)
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=amp):
                pred = model(images)
            # Calculate loss outside autocast in FP32 (stage 1 loss also promotes FP16).
            loss, parts = criterion(pred.float(), targets.float())
            if not torch.isfinite(loss).item():
                raise RuntimeError('Функция потерь не конечна; проверьте данные и модель')
            if training:
                if amp:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()
            else:
                # Preserve the old CPU candidate selection, NMS and metric implementation.
                logits = pred.detach().float().cpu()
                decoded = decode_predictions(logits, score_threshold=0.0,
                                             nms_threshold=nms_threshold, top_k=top_k,
                                             image_size=image_size, stride=stride)
                metrics.update(decoded, batch['boxes'])
                if q_acc is not None:
                    q_acc.update(logits, decoded, batch['boxes'], batch['images_ids'])
            n = len(images)
            count += n
            collisions += batch['collisions']
            sums['loss'] += loss.item() * n
            for key, value in parts.items():
                sums[key] += value.item() * n
    if count == 0:
        raise ValueError('Пустой загрузчик')
    if cuda:
        torch.cuda.synchronize(device)
    result = {k: v/count for k, v in sums.items()}
    result.update(seconds=time.perf_counter() - start, collisions=collisions, image=count)
    if cuda:
        result.update(peak_cuda_allocated_mib=torch.cuda.max_memory_allocated(device)/2**20,
                      peak_cuda_reserved_mib=torch.cuda.max_memory_reserved(device)/2**20)
    if metrics is not None:
        result.update(metrics.compute())
    if q_acc is not None:
        result.update(q_acc.compute(result))
    return result



def train(args, *, epoch_callback=None):
    """Run one experiment; callback(epoch, train_metrics, val_metrics, is_best).

    The callback may raise an exception (e.g. optuna.TrialPruned). The history
    and current checkpoint have already been written when it is called.
    """
    args = argparse.Namespace(**vars(args))
    if args.patience is None:
        args.patience = args.epochs
    if getattr(args, 'experiment', None) is not None:
        if not args.experiment.isdigit():
            raise ValueError('--experiment must be numeric, e.g. 41')
        if args.output is not None:
            raise ValueError('Use --experiment or --output, not both')
        args.output = f'results/{args.mode}_exp{args.experiment}'
    project = Path(__file__).resolve().parent
    root = Path(args.root)
    args.root = str((project / root).resolve() if not root.is_absolute() else root.resolve())
    if not Path(args.root).is_dir():
        raise FileNotFoundError(f'Dataset directory not found: {args.root}')
    output = Path(args.output or f'results/{args.mode}')
    if not output.is_absolute():
        output = project / output
    if output.exists():
        raise FileExistsError(f'Output already exists: {output}')
    args.output = str(output)
    if getattr(args, 'quality', False) and args.score_threshold != 0.5:
        raise ValueError('Q v1.0 requires --score-threshold 0.5')
    if min(args.epochs, args.batch_size, args.threads, args.patience, args.top_k, args.dilation) < 1 or args.workers < 0:
        raise ValueError('Некорректные параметры обучения')
    if not 0 < args.negative_weight < float('inf'):
        raise ValueError('Некорректный отрицательный вес')
    if not 0 <= args.focal_gamma < float('inf'):
        raise ValueError('Invalid focal gamma')
    if args.lr <= 0 or args.weight_decay < 0 or not 0 <= args.score_threshold <= 1 or not 0 <= args.nms_threshold <= 1:
        raise ValueError('Некорректные параметры оптимизации или пороги')
    if not 0 <= args.gaussian_sigma <= 3:
        raise ValueError('Invalid Gaussian sigma')
    if args.gaussian_sigma > 0 and args.focal_gamma != 0:
        raise ValueError('Gaussian targets require focal_gamma=0')
    validate_quality_targets(getattr(args, 'quality_target_mix', 0.0),
                             args.focal_gamma, args.gaussian_sigma)
    if not (math.isfinite(args.lr) and math.isfinite(args.weight_decay)):
        raise ValueError('Learning rate and weight decay must be finite')
    if not all(0 <= b < 1 for b in args.adam_betas) or not 0 < args.adam_eps < float('inf'):
        raise ValueError('Invalid Adam betas or epsilon')
    architecture = model_settings(args)
    requested_device = args.device or (cfg.DEVICE if args.mode == 'D' else 'cpu')
    device = resolve_device(requested_device)
    if args.amp and device.type != 'cuda':
        raise ValueError('--amp requires CUDA; use --no-amp on CPU')
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    if device.type == 'cuda':
        torch.cuda.manual_seed_all(args.seed)
    loader_kwargs = dict(gaussian_sigma=args.gaussian_sigma,
                         image_size=architecture['image_size'], stride=architecture['stride'], device=device)
    train_loader = make_loader(args.root, 'train', args.batch_size, args.workers, args.seed, **loader_kwargs)
    val_loader = make_loader(args.root, 'val', args.batch_size, args.workers, args.seed+1, **loader_kwargs)
    if not any(len(val_loader.dataset.boxes.get(i, [])) for i in val_loader.dataset.images['image_id']):
        raise ValueError('В валидационной выборке нет размеченных роботов; AP не определен')
    model = build_model(architecture).to(device)
    criterion = make_criterion({**vars(args), **architecture}).to(device)
    opt_class = torch.optim.AdamW if args.optimizer == 'adamw' else torch.optim.Adam
    optimizer = opt_class(model.parameters(), lr=args.lr, weight_decay=args.weight_decay,
                          betas=tuple(args.adam_betas), eps=args.adam_eps)
    scaler = torch.amp.GradScaler('cuda', enabled=True) if args.amp else None
    # Protect existing runs, including direct train.py invocations.
    output.mkdir(parents=True, exist_ok=False)
    settings = vars(args).copy()
    settings.pop('output_stride', None)  # Store the grid step under the checkpoint key "stride".
    # Exclude unused deep-only options from legacy settings.
    if args.mode != 'D':
        for key in DEEP_KEYS:
            settings.pop(key, None)
    settings.update(architecture)
    settings.update(device=str(device), requested_device=requested_device,
                    parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                    conv_layers=sum(isinstance(m, torch.nn.Conv2d) for m in model.modules()),
                    torch_vision=str(torch.__version__), torch_version=str(torch.__version__),
                    cuda_version=torch.version.cuda,
                    gpu_name=torch.cuda.get_device_name(device) if device.type == 'cuda' else None)
    (output/'settings.json').write_text(json.dumps(settings, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f"Device: {device}; AMP: {args.amp}; optimizer: {args.optimizer}; input: {settings['image_size']}; grid: {settings['grid_size']}; conv layers: {settings['conv_layers']}", flush=True)
    best = (-1.0, float('-inf'))
    stale = 0
    print(f'Model {args.mode}: {settings["parameters"]:,} parameters; train={len(train_loader.dataset)}, val={len(val_loader.dataset)}', flush=True)
    with (output/'history.csv').open('w', newline='', encoding='utf-8') as file:
        writer = None
        for epoch in range(1, args.epochs+1):
            tr = run_epoch(model, train_loader, criterion, optimizer, device=device, amp=args.amp, scaler=scaler)
            va = run_epoch(model, val_loader, criterion, score_threshold=args.score_threshold,
                           nms_threshold=args.nms_threshold, top_k=args.top_k, device=device, amp=args.amp,
                           quality=getattr(args, 'quality', False))
            row = {'epoch':epoch, **{f'train_{k}':v for k,v in tr.items()}, **{f'val_{k}':v for k,v in va.items()}}
            if writer is None:
                writer = csv.DictWriter(file, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            file.flush()
            checkpoint = {'model_state':model.state_dict(), 'optimizer_state':optimizer.state_dict(),
                          'epoch': epoch, 'settings': settings, 'validation': va}
            if scaler is not None:
                checkpoint['scaler_state'] = scaler.state_dict()

            torch.save(checkpoint, output/'last_model.pth')
            key = (va['ap50'], -va['loss'])
            if key > best:
                best, stale = key, 0
                torch.save(checkpoint, output/'best_model.pth')
                mark = ' best'
            else:
                stale += 1
                mark = ''
            print(f'{epoch:03d}/{args.epochs} train={tr["loss"]:.4f} val={va["loss"]:.4f} AP50={va["ap50"]:.4f} P={va["precision"]:.3f} R={va["recall"]:.3f} F1={va["f1"]:.3f} time={tr["seconds"]+va["seconds"]:1f}s{mark}', flush=True)
            if epoch_callback is not None:
                epoch_callback(epoch, tr, va, mark == ' best')
            if stale >= args.patience:
                print('Early stopping: нет улучшения AP50 (при равенстве - val loss).', flush=True)
                break
    return output

def parser():
    p = argparse.ArgumentParser(description='Обучение CNN для детекции на CPU/GPU')
    p.add_argument('--root', default=cfg.TRAIN_ROOT)
    p.add_argument('--mode', '--modes', choices=['A', 'B', 'C', 'D'], default=cfg.TRAIN_MODE)
    p.add_argument('--dilation', type=int, default=cfg.DILATION)
    p.add_argument('--negative-weight', type=float, default=cfg.TRAIN_NEGATIVE_WEIGHT)
    p.add_argument('--focal-gamma', type=float, default=cfg.FOCAL_GAMMA)
    p.add_argument('--gaussian-sigma', type=float, default=cfg.GAUSSIAN_SIGMA)
    p.add_argument('--epochs', type=int, default=cfg.TRAIN_EPOCHS)
    p.add_argument('--batch_size', '--batch-size', type=int, default=cfg.TRAIN_BATCH_SIZE)
    p.add_argument('--lr', type=float, default=cfg.LEARNING_RATE)
    p.add_argument('--weight-decay', type=float, default=cfg.WEIGHT_DECAY)
    p.add_argument('--patience', type=int, default=None)
    p.add_argument('--workers', type=int, default=cfg.NUM_WORKERS)
    p.add_argument('--threads', type=int, default=cfg.THREADS)
    p.add_argument('--seed', type=int, default=cfg.SEED)
    p.add_argument('--score_threshold', '--score-threshold', type=float, default=cfg.SCORE_THRESHOLD)
    p.add_argument('--nms-threshold', type=float, default=cfg.NMS_THRESHOLD)
    p.add_argument('--top-k', type=int, default=cfg.TOP_K)
    out = p.add_mutually_exclusive_group()
    out.add_argument('--output', default=None)
    out.add_argument('--experiment', default=None, help='Numeric ID, output results/D_exp<ID>')
    p.add_argument('--quality', action='store_true', help='Compute Q v1.0 and its components on validation each epoch')
    add_model_arguments(p)
    return p

def main():
    args = parser().parse_args()
    start = time.perf_counter()
    output = train(args)
    print(f'Finished: {output}; {(time.perf_counter()-start)/60:.2f} min', flush=True)


if __name__ == '__main__':
    train(parser().parse_args())
