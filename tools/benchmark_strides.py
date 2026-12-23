"""Compare training throughput of D/640 with output strides 8 and 4."""
import argparse
from itertools import repeat
import json
from pathlib import Path
import platform
from types import SimpleNamespace

import torch

import config as cfg
from src.target_encoder import encode_targets
from train import build_model, make_criterion, model_settings, parser, resolve_device, run_epoch


class RepeatedBatch:
    """Provide one preloaded batch repeatedly through the training loop."""

    def __init__(self, batch, steps, image_size, stride):
        self.batch = batch
        self.steps = steps
        self.dataset = SimpleNamespace(image_size=image_size, stride=stride)

    def __iter__(self):
        return repeat(self.batch, self.steps)


def benchmark(images, boxes, stride, args, device):
    settings = parser().parse_args([
        '--mode', 'D', '--output-stride', str(stride), '--negative-weight', '1.5',
        '--hard-negative-mix', '0', '--no-amp',
    ])
    settings.image_size = images.shape[-1]
    architecture = model_settings(settings)
    target, collisions = encode_targets(boxes, image_size=settings.image_size, stride=stride)
    targets = target.unsqueeze(0).repeat(args.batch_size, 1, 1, 1).to(device)
    batch = {'images': images, 'targets': targets, 'collisions': collisions * args.batch_size}
    torch.manual_seed(args.seed)
    model = build_model(architecture).to(device)
    criterion = make_criterion(vars(settings)).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=settings.lr, weight_decay=settings.weight_decay,
        betas=tuple(settings.adam_betas), eps=settings.adam_eps,
    )
    if args.warmup:
        warmup = RepeatedBatch(batch, args.warmup, settings.image_size, stride)
        run_epoch(model, warmup, criterion, optimizer, device=device)
    batches = RepeatedBatch(batch, args.steps, settings.image_size, stride)
    result = run_epoch(model, batches, criterion, optimizer, device=device)
    return {
        'stride': stride,
        'grid_size': architecture['grid_size'],
        'parameters': sum(p.numel() for p in model.parameters()),
        'seconds': result['seconds'],
        'seconds_per_step': result['seconds'] / args.steps,
        'images_per_second': result['image'] / result['seconds'],
        **{key: result[key] for key in ('peak_cuda_allocated_mib', 'peak_cuda_reserved_mib')
           if key in result},
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    p.add_argument('--batch-size', type=int, default=1)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--warmup', type=int, default=2)
    p.add_argument('--steps', type=int, default=5)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--output', type=Path, help='Optional path for the JSON summary')
    args = p.parse_args()
    if min(args.batch_size, args.threads, args.steps) < 1 or args.warmup < 0:
        p.error('Batch size, threads and steps must be positive. Warmup can be zero.')
    device = resolve_device(args.device)
    torch.set_num_threads(args.threads)
    generator = torch.Generator().manual_seed(args.seed)
    size = cfg.DEEP_IMAGE_SIZE
    images = torch.rand(args.batch_size, 3, size, size, generator=generator).to(device)
    boxes = torch.tensor([[42., 53., 65., 80.], [200., 210., 256., 265.], [418., 350., 530., 468.]])
    results = [benchmark(images, boxes, stride, args, device) for stride in (8, 4)]
    report = {
        'device': str(device),
        'gpu': torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
        'system': platform.platform(),
        'processor': platform.processor(),
        'torch_version': str(torch.__version__),
        'image_size': size,
        'batch_size': args.batch_size,
        'threads': args.threads,
        'warmup_steps': args.warmup,
        'timed_steps': args.steps,
        'seed': args.seed,
        'amp': False,
        'results': results,
        'stride_4_over_8_time': results[1]['seconds'] / results[0]['seconds'],
    }
    summary = json.dumps(report, indent=2)
    print(summary)
    if args.output:
        args.output.write_text(summary + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
