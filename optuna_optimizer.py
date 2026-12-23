"""Отпимизатор Optuna для текущей архитектуры"""
import argparse
from functools import lru_cache
import gc
import hashlib
import json
import math
from pathlib import Path
import re
import time
from types import SimpleNamespace

import optuna
import pandas as pd
import torch

from train import QualityAccumulator, parser as train_parser, train
from src.decoder import decode_predictions
from src.metrics import DetectionMetrics

PROJECT = Path(__file__).resolve().parent
MODES = ('postprocessing', 'objectness', 'localization', 'optimizer', 'combined')
SPACE = {
    'negative_weight' : (1.0, 8.0, 0.5),
    'hard_negative_mix': (0.0, 1.0, 0.1),
    'hard_negative_fraction': (0.05, 0.30, 0.05),
    'quality_target_mix': (0.0, 1.0, 0.1),
    'lr': (5e-5, 3e-3, None),
    'weight_decay': (1e-5, 1e-2, None),
}
GROUPS = {
    'objectness': ('negative_weight', 'hard_negative_mix', 'hard_negative_fraction'),
    'localization': ('quality_target_mix',),
    'optimizer': ('lr', 'weight_decay'),
    'combined': tuple(SPACE),
}
SCORES = [round(i / 100, 2) for i in range(50, 100)] + [
    round(i / 1000, 3) for i in range(991, 1000)]
NMS = [round(i / 20, 2) for i in range(4, 16)]
TOP_K = [20, 50, 75, 100, 150, 200, 300, 400]


def path(value):
    p = Path(value)
    return p.resolve() if p.is_absolute() else (PROJECT / p).resolve()


def canonical(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False)


def save_json(file, obj):
    tmp = file.with_suffix(file.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=True, indent=2, allow_nan=False),
                   encoding='utf-8')
    tmp.replace(file)


def digest_file(file):
    h = hashlib.sha256()
    with file.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def dataset_signature(root):
    """Перед каждым запуском исследования создается отпечаток(хеш-сумма) CSV-файлов,
    а также байтовых данных изображений из обучающей и валидационной выборок.
    Тестовые изображения не открываются, а тестовые метки не используются для оценки"""

    images = pd.read_csv(root / 'images.csv', dtype={'image_id': str}, keep_default_na=False)
    if images.image_id.duplicated().any():
        raise ValueError('Duplicate IDs in images.csv')
    if not {'train', 'val'} <= set(images.split):
        raise ValueError('Expected train and val splits in images.csv')
    rows = images[images.split.isin(['train', 'val'])].sort_values('image_id')
    h = hashlib.sha256()
    for name in ('images.csv', 'annotations.csv'):
        h.update(digest_file(root / name).encode())
    for row in rows.itertuples(index=False):
        file = Path(row.path)
        if not file.is_absolute():
            file = root / file
        h.update(canonical([row.image_id, str(row.path), digest_file(file)]).encode())
    return h.hexdigest()



def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--study', choices=MODES, required=True, help='Group of parameters')
    p.add_argument('--name', default=None, help='Unique/resumable study name')
    p.add_argument('--trials', type=int, default=20, help='Additional trials per invocation')
    p.add_argument('--epochs', type=int, default=None, help='Override baseline epochs (training studies)')
    p.add_argument('--baseline-settings', default='results/D_exp40/settings.json')
    p.add_argument('--root', default=None, help='Dataset root override; default from baseline')
    p.add_argument('--output-dir', default='results/optuna')
    p.add_argument('--device', choices=('cpu', 'cuda', 'auto'), default=None)
    p.add_argument('--amp', action=argparse.BooleanOptionalAction, default=None)
    p.add_argument('--threads', type=int, default=None)
    p.add_argument('--batch-size', type=int, default=None)
    p.add_argument('--sampler-seed', type=int, default=42)
    p.add_argument('--prune', action=argparse.BooleanOptionalAction, default=False,
                   help='Opt in after validating objective; disabled by default')
    p.add_argument('--warmup-epochs', type=int, default=30)
    p.add_argument('--timeout-minutes', type=float, default=None,
                   help='Stop starting new trials after this time')
    p.add_argument('--cache', default='results/visualization_exp40/raw_logits.pth')
    p.add_argument('--min-recall', type=float, default=0.60, help='Postprocessing only')
    args = p.parse_args()
    args.name = args.name or f'exp40_{args.study}'
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', args.name):
        p.error('Invalid study name')
    if args.trials < 1 or args.warmup_epochs < 0:
        p.error('Invalid trials or warmup')
    if any(v is not None and v < 1 for v in (args.epochs, args.threads, args.batch_size)):
        p.error('Epochs, threads and batch size must be positive')
    if args.timeout_minutes is not None and (not math.isfinite(args.timeout_minutes) or args.timeout_minutes <= 0):
        p.error('Timeout must be finite and positive')
    if not 0 <= args.min_recall <= 1:
        p.error('Recall bound must lie in [0,1]')
    if args.study == 'postprocessing' and args.prune:
        p.error('Pruning is only for training studies')
    return args


def baseline_args(cli):
    saved = json.loads(path(cli.baseline_settings).read_text(encoding='utf-8-sig'))
    if saved.get('mode') != 'D':
        raise ValueError('Only D baseline checkpoints are supported')
    args = train_parser().parse_args([])
    # Keep every relevant baseline CLI option rather than using new defaults.
    for key in vars(args):
        if key in saved and key not in ('output', 'experiment', 'quality', 'output_stride'):
            setattr(args, key, saved[key])
    args.output_stride = saved.get('stride', 8)
    args.output = args.experiment = None
    args.root = str(path(cli.root or saved['root']))
    args.quality = True
    args.score_threshold = 0.5  # fixed historical Q
    if cli.epochs is not None:
        args.epochs = cli.epochs
    # Match the original 100/100 protocol and give each trial the same budget.
    args.patience = args.epochs
    for key in ('device', 'amp', 'threads', 'batch_size'):
        value = getattr(cli, key)
        if value is not None:
            setattr(args, key, value)
    if cli.study in ('localization', 'combined') and (args.focal_gamma or args.gaussian_sigma):
        raise ValueError('quality_target_mix optimization requires focal_gamma=gaussian_sigma=0')
    # This profile is intentionally tied to D_exp40 geometry.
    if args.mode != 'D' or args.image_size != 512 or args.output_stride != 8:
        raise ValueError('Expected model D, input 512, stride 8')
    return args


def training_params(trial, group):
    params = {}
    for key in GROUPS[group]:
        lo, hi, step = SPACE[key]
        params[key] = (trial.suggest_float(key, lo, hi, log=True) if step is None
                       else trial.suggest_float(key, lo, hi, step=step))
    return params



def training_objective(cli, base, directory):
    def objective(trial):
        args = argparse.Namespace(**vars(base))
        sampled = training_params(trial, cli.study)
        if 'hard_negative_fraction' in sampled and sampled.get('hard_negative_mix') == 0:
            # It has no effect when hard negative mining is off.
            trial.set_user_attr('hard_negative_fraction_inactive', True)
        for key, value in sampled.items():
            setattr(args, key, value)
        args.output = str(directory / 'trials' / f'trial_{trial.number:05d}')
        trial.set_user_attr('output', args.output)
        best = {}
        def on_epoch(epoch, tr, va, is_best):
            if is_best:
                best.update(epoch=epoch, **va)
                trial.set_user_attr('best_epoch', epoch)
                for key in ('q', 'ap50', 'precision', 'recall', 'f1', 'mean_iou',
                            'custom_ap50', 'negative_fp_per_image', 'negative_images'):
                    trial.set_user_attr(key, float(va[key]))
            # Follow the same best-AP50 checkpoint as the manual workflow.
            trial.report(float(best['q']), step=epoch - 1)
            if cli.prune and trial.should_prune():
                raise optuna.TrialPruned(f'Pruned at epoch {epoch}')
        start = time.perf_counter()
        try:
            train(args, epoch_callback=on_epoch)
            if not best:
                raise RuntimeError('No validation checkpoint was produced')
            return float(best['q'])
        finally:
            trial.set_user_attr('seconds', time.perf_counter() - start)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    return objective


class PredictionCache:
    def __init__(self, filename, root, baseline_settings):
        data = torch.load(filename, map_location='cpu', weights_only=True)
        meta, self.samples = data['metadata'], data['samples']
        if meta.get('split') != 'val' or not meta.get('complete_validation'):
            raise ValueError('Use a complete validation-only cache')
        self.size, self.stride = int(meta['image_size']), int(meta['stride'])
        if (self.size, self.stride, meta.get('grid_size')) != (512, 8, 64):
            raise ValueError('Expected D_exp40 cache geometry: 512/8/64')
        checkpoint = meta.get('checkpoints', {}).get('D', {})
        if not checkpoint or checkpoint.get('training_settings', {}).get('mode') != 'D':
            raise ValueError('Missing D checkpoint metadata')
        self.checkpoint = checkpoint
        cached_settings = checkpoint['training_settings']
        # Check the model recipe as well as geometry. The cache's root/output
        # can legitimately differ after moving the project to a different PC.
        for key in ('mode', 'image_size', 'stride', 'seed', 'parameters',
                    'negative_weight', 'hard_negative_fraction', 'hard_negative_mix',
                    'quality_target_mix', 'focal_gamma', 'gaussian_sigma',
                    'stage_channels', 'stage_blocks', 'stage_dilations',
                    'activation', 'head_channels', 'fusion_channels', 'lr',
                    'weight_decay', 'epochs', 'batch_size'):
            if key in baseline_settings and canonical(cached_settings.get(key)) != canonical(baseline_settings[key]):
                raise ValueError(f'Cache differs from baseline settings: {key}')
        if not self.samples or len(self.samples) != meta.get('images'):
            raise ValueError('Invalid cache sample count')
        images = pd.read_csv(root / 'images.csv', dtype={'image_id': str}, keep_default_na=False)
        val = images[images.split == 'val'].copy()
        if val.image_id.duplicated().any():
            raise ValueError('Duplicate validation image IDs')
        ids = [str(x['image_id']) for x in self.samples]
        if len(set(ids)) != len(ids) or set(ids) != set(val.image_id):
            raise ValueError('Cache does not match validation IDs')
        annotations = pd.read_csv(root / 'annotations.csv', dtype={'image_id': str})
        coords = ['xmin', 'ymin', 'xmax', 'ymax']
        groups = {i: torch.tensor(g[coords].values.tolist(), dtype=torch.float32)
                  for i, g in annotations[annotations.image_id.isin(ids)].groupby('image_id', sort=False)}
        self.logits = []
        self.truths = []
        self.ids = ids
        self.dataset = SimpleNamespace(images=val)
        for sample, image_id in zip(self.samples, ids, strict=True):
            logits, truth = sample['logits']['D'].float().cpu(), sample['boxes'].float().cpu()
            expected = groups.get(image_id, torch.empty((0, 4)))
            if truth.shape != expected.shape or not torch.allclose(truth, expected, rtol=0, atol=1e-5):
                raise ValueError(f'GT differs from current validation CSV: {image_id}')
            if tuple(logits.shape) != (5, 64, 64) or not torch.isfinite(logits).all():
                raise ValueError(f'Invalid logits: {image_id}')
            self.logits.append(logits)
            self.truths.append(truth)
        self.samples = None



    @lru_cache(maxsize=8)
    def decoded_metrics(self, nms_threshold, top_k):
        metrics = DetectionMetrics(iou_threshold=0.5, score_threshold=0.5)
        quality = QualityAccumulator(self.dataset, 0.5, self.size, self.stride)
        # Reuse project decoder and metric, without inference and without
        # removing candidates at the operating threshold.
        for start in range(0, len(self.logits), 16):
            end = start + 16
            logits = torch.stack(self.logits[start:end])
            truths = self.truths[start:end]
            pred = decode_predictions(logits, score_threshold=0.0,
                                      nms_threshold=nms_threshold, top_k=top_k,
                                      image_size=self.size, stride=self.stride)
            metrics.update(pred, truths)
            quality.update(logits, pred, truths, self.ids[start:end])
        fixed = {**metrics.compute()}
        fixed.update(quality.compute(fixed))
        return metrics, fixed

    def evaluate(self, score, nms_threshold, top_k):
        metrics, fixed = self.decoded_metrics(nms_threshold, top_k)
        metrics.score_threshold = score
        operating = metrics.compute()
        metrics.score_threshold = 0.5
        return operating, fixed


def postprocessing_objective(cli, cache):
    def objective(trial):
        score = trial.suggest_categorical('score_threshold', SCORES)
        nms = trial.suggest_categorical('nms_threshold', NMS)
        top_k = trial.suggest_categorical('top_k', TOP_K)
        operating, fixed = cache.evaluate(score, nms, top_k)
        for key in ('ap50', 'precision', 'recall', 'f1', 'tp', 'fp', 'fn', 'gt'):
            trial.set_user_attr(key, float(operating[key]))
        trial.set_user_attr('q_at_0_5', float(fixed['q']))
        eligible = operating['recall'] >= cli.min_recall
        trial.set_user_attr('recall_constraint_met', bool(eligible))
        # All feasible F1 values >= 0; infeasible values are negative.
        # The optimizer therefore prefers feasible solutions, even with lower F1.
        return float(operating['f1'] if eligible else operating['recall'] - cli.min_recall)
    return objective


def report(study, directory):
    rows = []
    for trial in study.trials:
        rows.append({'number': trial.number, 'state': trial.state.name,
                     'value': trial.value, **{f'param_{k}': v for k, v in trial.params.items()},
                     **trial.user_attrs})
    if rows:
        pd.DataFrame(rows).to_csv(directory / 'trials.csv', index=False, encoding='utf-8-sig')
    completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    if completed:
        best = study.best_trial
        save_json(directory / 'best_params.json', {
            'trial': best.number, 'value': best.value, 'params': best.params,
            'metrics': best.user_attrs, 'objective': study.user_attrs['objective'],
        })


def save_plots(study, directory):
    completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    if not completed:
        return
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from optuna.visualization.matplotlib import plot_optimization_history, plot_param_importances
    except ImportError as error:
        print(f'Optional plots skipped: {error}', flush=True)
        return
    out = directory / 'plots'
    out.mkdir(exist_ok=True)
    for name, plot, minimum in (
        ('optimization_history.png', plot_optimization_history, 1),
        ('param_importances.png', plot_param_importances, 10),
    ):
        if len(completed) < minimum:
            continue
        try:
            ax = plot(study)
            ax.figure.savefig(out / name, dpi=160, bbox_inches='tight')
            plt.close(ax.figure)
        except (ValueError, RuntimeError) as error:
            print(f'Optional plot {name} skipped: {error}', flush=True)


def main():
    cli = parse_args()
    base = baseline_args(cli)
    root = Path(base.root)
    directory = path(cli.output_dir) / cli.name
    directory.mkdir(parents=True, exist_ok=True)
    metadata = {
        'profile_version': 1, 'study': cli.study,
        'objective': 'constrained_f1' if cli.study == 'postprocessing' else 'Q_v1_best_AP50',
        'baseline': vars(base),
        'dataset_sha256': dataset_signature(root),
        'baseline_sha256': digest_file(path(cli.baseline_settings)),
        'sampler_seed': cli.sampler_seed, 'prune': cli.prune,
        'warmup_epochs': cli.warmup_epochs,
        'space': ({'score_threshold': SCORES, 'nms_threshold': NMS, 'top_k': TOP_K}
                  if cli.study == 'postprocessing' else {k: SPACE[k] for k in GROUPS[cli.study]}),
        'torch_version': str(torch.__version__), 'optuna_version': optuna.__version__,
        'code_sha256': {str(p.relative_to(PROJECT)): digest_file(p) for p in
                        [PROJECT / 'train.py', PROJECT / 'config.py',
                         Path(__file__).resolve(), *sorted((PROJECT / 'src').glob('*.py'))]},
    }
    if cli.study == 'postprocessing':
        filename = path(cli.cache)
        metadata.update(cache_sha256=digest_file(filename), min_recall=cli.min_recall)
    # Refuse to mix datasets, settings or search spaces when resuming.
    meta_path = directory / 'study_settings.json'
    if meta_path.exists():
        if canonical(json.loads(meta_path.read_text(encoding='utf-8'))) != canonical(metadata):
            raise ValueError('Study settings changed; use a new --name')
    elif (directory / 'studies.db').exists():
        raise ValueError('Existing DB has no validated study_settings.json')
    else:
        save_json(meta_path, metadata)
    sampler = optuna.samplers.TPESampler(seed=cli.sampler_seed)
    pruner = (optuna.pruners.MedianPruner(n_startup_trials=5,
               n_warmup_steps=cli.warmup_epochs, interval_steps=5)
              if cli.prune else optuna.pruners.NopPruner())
    study = optuna.create_study(
        study_name=cli.name, direction='maximize',
        storage=f"sqlite:///{(directory / 'studies.db').as_posix()}",
        load_if_exists=True, sampler=sampler, pruner=pruner)
    study.set_user_attr('objective', metadata['objective'])
    if cli.study == 'postprocessing':
        torch.set_num_threads(base.threads)
        cache = PredictionCache(filename, root, json.loads(path(cli.baseline_settings).read_text(encoding='utf-8-sig')))
        objective = postprocessing_objective(cli, cache)
        initial = {'score_threshold': float(base.score_threshold),
                   'nms_threshold': float(base.nms_threshold), 'top_k': int(base.top_k)}
        if not (initial['score_threshold'] in SCORES and initial['nms_threshold'] in NMS
                and initial['top_k'] in TOP_K):
            raise ValueError('Baseline postprocessing parameters outside search space')
    else:
        objective = training_objective(cli, base, directory)
        initial = {k: getattr(base, k) for k in GROUPS[cli.study]}
    if not study.trials:
        study.enqueue_trial(initial)
    print(f'Study {cli.name}: {cli.trials} additional trial(s); {metadata["objective"]}', flush=True)
    def after_trial(current, _):
        report(current, directory)
    try:
        # One GPU, one model, one trial. No silent catch of coding/data errors.
        study.optimize(objective, n_trials=cli.trials,
                       timeout=None if cli.timeout_minutes is None else 60 * cli.timeout_minutes,
                       n_jobs=1, callbacks=[after_trial], gc_after_trial=True)
    finally:
        report(study, directory)
    save_plots(study, directory)
    print(f'Results: {directory}', flush=True)


if __name__ == '__main__':
    main()
