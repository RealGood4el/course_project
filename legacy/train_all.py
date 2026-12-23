import argparse
import subprocess
import sys
import time
from pathlib import Path
import config as cfg
from train import add_model_arguments
from src.loss import validate_quality_targets


PROJECT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description='Sequential training of robot detector architectures')
    parser.add_argument('--modes', nargs='+', choices=['A', 'B', 'C', 'D'], default=['A', 'B', 'C'])
    parser.add_argument('--dilation', type=int, default=1)
    parser.add_argument('--negative-weight', type=float, default=1.0)
    parser.add_argument('--focal-gamma', type=float, default=0.0)
    parser.add_argument('--gaussian-sigma', type=float, default=0.0)
    parser.add_argument('--experiment', default='02')
    parser.add_argument('--root', default=None)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--weight-decay', type=float, default=0.0001)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--patience', type=int, default=None)
    parser.add_argument('--workers', type=int, default=0)
    parser.add_argument('--score_threshold', type=float, default=0.5)
    parser.add_argument('--nms-threshold', type=float, default=0.45)
    parser.add_argument('--top-k', type=int, default=cfg.TOP_K)
    add_model_arguments(parser)
    args = parser.parse_args()

    try:
        validate_quality_targets(args.quality_target_mix, args.focal_gamma, args.gaussian_sigma)
    except ValueError as error:
        parser.error(str(error))
    if not (PROJECT / 'train.py').is_file():
        parser.error('Place train_all.py in the project directory next to train.py.')
    if args.output_stride == 4 and args.modes != ['D']:
        parser.error('--output-stride 4 requires --modes D')
    # All selected models use the same prepared dataset and input resolution.
    if args.image_size is None:
        if 'D' in args.modes and len(args.modes) > 1:
            parser.error('Mixed legacy/D runs require explicit --image-size and --root')
        args.image_size = cfg.DEEP_IMAGE_SIZE if args.modes == ['D'] else cfg.IMAGE_SIZE
    if args.root is None:
        if 'D' in args.modes or args.image_size != cfg.IMAGE_SIZE:
            parser.error('Specify --root for the prepared dataset at the selected resolution')
        args.root = 'dataset_builder/output/yolo_1000_full_custom'
    if 'D' in args.modes and args.dilation != 1:
        parser.error('Mode D uses --stage-dilations; run legacy dilation experiments separately')
    root = Path(args.root)
    if not root.is_absolute():
        root = PROJECT / root
    if not root.is_dir():
        parser.error(f'Dataset directory not found: {root}')
    if len(set(args.modes)) != len(args.modes):
        parser.error('Each architecture must be specified at most once.')
    if not args.experiment.isdigit():
        parser.error('--experiment must be a numeric identifier, e.g. 02')
    if min(args.epochs, args.batch_size, args.threads) < 1 or args.workers < 0:
        parser.error('epochs, batch_size and threads must be positive; workers cannot be negative.')
    patience = args.epochs if args.patience is None else args.patience
    if patience < 1:
        parser.error('patience must be positive.')

    runs = [(mode, Path('results') / f'{mode}_exp{args.experiment}') for mode in args.modes]
    # Preflight all output paths before starting, to protect earlier results.
    for _, output in runs:
        if (PROJECT / output).exists():
            parser.error(f'Output already exists: {output}. Choose a new --experiment or omit this model from --modes.')

    start = time.perf_counter()
    durations = []
    for index, (mode, output) in enumerate(runs, 1):
        command = [
            sys.executable, '-u', str(PROJECT / 'train.py'),
            '--root', str(root),
            '--mode', mode,
            '--dilation', str(args.dilation),
            '--negative-weight', str(args.negative_weight),
            '--hard-negative-fraction', str(args.hard_negative_fraction),
            '--hard-negative-mix', str(args.hard_negative_mix),
            '--quality-target-mix', str(args.quality_target_mix),
            '--focal-gamma', str(args.focal_gamma),
            '--gaussian-sigma', str(args.gaussian_sigma),
            '--epochs', str(args.epochs),
            '--batch_size', str(args.batch_size),
            '--threads', str(args.threads),
            '--lr', str(args.lr),
            '--weight-decay', str(args.weight_decay),
            '--patience', str(patience),
            '--workers', str(args.workers),
            '--seed', str(args.seed),
            '--score_threshold', str(args.score_threshold),
            '--nms-threshold', str(args.nms_threshold),
            '--top-k', str(args.top_k),
            '--image-size', str(args.image_size),
            '--output-stride', str(args.output_stride),
            '--optimizer', args.optimizer,
            '--adam-betas', *map(str, args.adam_betas),
            '--adam-eps', str(args.adam_eps),
            '--offset-weight', str(args.offset_weight),
            '--size-weight', str(args.size_weight),
            '--smooth-l1-beta', str(args.smooth_l1_beta),
            '--stem-channels', str(args.stem_channels),
            '--stage-channels', *map(str, args.stage_channels),
            '--stage-blocks', *map(str, args.stage_blocks),
            '--stage-dilations', *map(str, args.stage_dilations),
            '--fusion-channels', str(args.fusion_channels),
            '--head-channels', str(args.head_channels),
            '--activation', args.activation,
            '--decoupled-head' if args.decoupled_head else '--no-decoupled-head',
            '--upsample-mode', args.upsample_mode,
            '--amp' if args.amp else '--no-amp',
            '--output', str(output),
        ]
        if args.device is not None:
            command.extend(['--device', args.device])
        print(f'\n[{index}/{len(runs)}] Starting model {mode}: {output}', flush=True)
        run_start = time.perf_counter()
        try:
            subprocess.run(command, cwd=PROJECT, check=True)
        except subprocess.CalledProcessError as error:
            print(f'\nModel {mode} failed (exit code {error.returncode}). Remaining runs were not started.', file=sys.stderr, flush=True)
            return error.returncode or 1
        except KeyboardInterrupt:
            print('\nTraining sequence interrupted.', file=sys.stderr, flush=True)
            return 130
        duration = time.perf_counter() - run_start
        durations.append((mode, duration))
        print(f'Model {mode} finished in {duration / 60:.2f} min.', flush=True)

    print('\nAll selected training runs finished successfully.')
    for mode, duration in durations:
        print(f'  {mode}: {duration / 60:.2f} min')
    print(f'Total time: {(time.perf_counter() - start) / 60:.2f} min', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
