import argparse
import json
import torch
from train import make_loader, run_epoch, build_model, make_criterion, model_geometry, resolve_device

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--root', default=None)
    p.add_argument('--split', choices=['val', 'test'], default='test')
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--batch_size', '--batch-size', type=int, default=8)
    p.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='cpu')
    p.add_argument('--amp', action=argparse.BooleanOptionalAction, default=False)
    p.add_argument('--workers', type=int, default=0)
    # Optional operating-point overrides; the original checkpoint settings remain defaults.
    p.add_argument('--score-threshold', '--score_threshold', type=float, default=None)
    p.add_argument('--nms-threshold', type=float, default=None)
    p.add_argument('--top-k', type=int, default=None)
    args = p.parse_args()
    for value in (args.score_threshold, args.nms_threshold):
        if value is not None and not 0 <= value <= 1:
            p.error('Thresholds must lie in [0,1]')
    if args.top_k is not None and args.top_k < 1:
        p.error('top-k must be positive')
    if min(args.threads, args.batch_size) < 1 or args.workers < 0:
        p.error('Invalid threads, batch_size or workers')
    device = resolve_device(args.device)
    if args.amp and device.type != 'cuda':
        p.error('--amp requires CUDA')
    torch.set_num_threads(args.threads)
    ckpt = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    settings = ckpt['settings']
    model = build_model(settings)
    model.load_state_dict(ckpt['model_state'], strict=True)
    model = model.to(device)
    image_size, _, stride = model_geometry(settings)
    root = args.root or settings.get('root') or 'data/processed'
    loader = make_loader(root, args.split, args.batch_size, args.workers, settings.get('seed', 42),
                         gaussian_sigma=settings.get('gaussian_sigma', 0.0),
                         image_size=image_size, stride=stride, device=device)
    criterion = make_criterion(settings).to(device)
    score = settings['score_threshold'] if args.score_threshold is None else args.score_threshold
    nms = settings['nms_threshold'] if args.nms_threshold is None else args.nms_threshold
    top_k = settings['top_k'] if args.top_k is None else args.top_k
    result = run_epoch(model, loader, criterion,
                       score_threshold=score, nms_threshold=nms, top_k=top_k,
                       device=device, amp=args.amp)
    result.update(device=str(device), amp=args.amp, image_size=image_size, stride=stride, split=args.split,
                  score_threshold=score, nms_threshold=nms, top_k=top_k)

    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()

