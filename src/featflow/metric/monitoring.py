"""Per-run training logs, CSV, plots and TensorBoard (epoch scalars)."""
from __future__ import annotations

import csv
import json
import logging
import math
import os
import sys
from pathlib import Path

import yaml
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from tqdm.auto import tqdm



def flatten_row(row):
    flat = {k: v for k, v in row.items() if k != 'validation'}
    flat['images_per_second'] = row['images'] / max(row['seconds'], 1e-9)
    flat.update({f'val/{k}': v for k, v in row.get('validation', {}).items()})
    return flat


def atomic_text(path, write):
    tmp = path.with_name(path.name + '.tmp')
    try:
        with tmp.open('w', encoding='utf-8', newline='') as stream:
            write(stream)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def save_figure(fig, path):
    tmp = path.with_name(path.name + '.tmp')
    try:
        FigureCanvasAgg(fig).print_png(str(tmp))
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
        fig.clear()


def plot_results(history, path):
    rows = [flatten_row(r) for r in history]
    fig = Figure(figsize=(12, 8), dpi=120, layout='constrained')
    axs = fig.subplots(2, 3).ravel()
    def panel(ax, title, keys):
        for key in keys:
            pts = [(r['epoch'], r[key]) for r in rows if isinstance(r.get(key), (int, float)) and math.isfinite(r[key])]
            if pts:
                x, y = zip(*pts)
                ax.plot(x, y, '.-', linewidth=1.4, label=key.removeprefix('val/'))
        ax.set_title(title); ax.set_xlabel('Epoch'); ax.grid(alpha=.2)
        if ax.lines: ax.legend(fontsize=8)
        else: ax.text(.5, .5, 'Not available yet', ha='center', va='center', transform=ax.transAxes)
    panel(axs[0], 'Training loss', ['train_loss']+sorted({k for r in rows for k in r if k.endswith('_loss') and k!='train_loss'}))
    panel(axs[1], 'Learning rate', ['lr', 'next_lr'])
    panel(axs[2], 'Throughput (images/s)', ['images_per_second'])
    panel(axs[3], 'Retrieval', ['val/recall@1', 'val/recall@5', 'val/recall@10'])
    panel(axs[4], 'Verification', ['val/auc', 'val/eer_approx'])
    panel(axs[5], 'FNMR at target FMR', ['val/fnmr@0.01', 'val/fnmr@0.001', 'val/fnmr@0.0001'])
    save_figure(fig, path)
    keys=sorted({k for r in rows for k in r if k.startswith('val/') and k.count('/')>=2 and k.endswith(('/accuracy','/balanced_accuracy','/auc','/recall','/f1','/mae','/rmse'))})
    if keys:
        fig=Figure(figsize=(12,5),dpi=120,layout='constrained')
        panel(fig.add_subplot(111),'Auxiliary validation metrics',keys)
        save_figure(fig,path.with_name('auxiliary_results.png'))


def plot_roc(roc, path):
    fig = Figure(figsize=(11, 4.8), dpi=130, layout='constrained')
    a, b = fig.subplots(1, 2)
    fpr, tpr = roc['fpr'], roc['tpr']
    label = f"Epoch {roc['epoch']} | AUC {roc['auc']:.4f}"
    a.plot(fpr, tpr, label=label); a.plot([0, 1], [0, 1], '--', alpha=.4)
    a.set(xlabel='FMR (false match rate)', ylabel='TAR (true accept rate)', title='ROC — linear scale', xlim=(0,1), ylim=(0,1.02))
    positive = [(x, y) for x, y in zip(fpr,tpr) if x > 0]
    if positive:
        x, y = zip(*positive); b.semilogx(x,y, label=label)
        b.set_xlim(min(min(x)*.8, .1), 1.05)
    b.set(xlabel='FMR (log scale; excludes zero)', ylabel='TAR', title='ROC — low FMR', ylim=(0,1.02))
    for ax in (a,b):
        ax.grid(alpha=.25)
        if ax.lines: ax.legend(fontsize=8, loc='lower right')
    fig.suptitle(f"Latest validation • {roc['genuine_pairs_sampled']:,} genuine / {roc['impostor_pairs_sampled']:,} impostor sampled pairs")
    save_figure(fig, path)


class RunMonitor:
    def __init__(self, out, cfg):
        self.out = Path(out); self.cfg = cfg; self.writer = None
        self.logger = logging.Logger('featflow.metric.train', level=logging.INFO)
        self.logger.propagate = False
        self.interactive = sys.stderr.isatty()

    def __enter__(self):
        self.out.mkdir(parents=True, exist_ok=True)
        (self.out/'tensorboard').mkdir(exist_ok=True)
        file = logging.FileHandler(self.out/'train.log', mode='a', encoding='utf-8')
        file.setFormatter(logging.Formatter('%(asctime)s | %(levelname)s | %(message)s'))
        console = logging.StreamHandler(sys.stderr)
        console.setFormatter(logging.Formatter('%(message)s'))
        self.logger.addHandler(file); self.logger.addHandler(console)
        return self

    def __exit__(self, kind, exc, tb):
        try:
            if exc is not None: self.logger.error('Training interrupted: %s', exc, exc_info=(kind,exc,tb))
            if self.writer is not None:
                try: self.writer.close()
                except Exception as error: self.logger.warning('TensorBoard close failed: %s',error)
        finally:
            for handler in list(self.logger.handlers):
                self.logger.removeHandler(handler); handler.close()
        return False

    def start(self, history):
        atomic_text(self.out/'config.yaml', lambda f: yaml.safe_dump(self.cfg.to_dict(), f, sort_keys=False))
        self.logger.info('FeatFlow | %s | output=%s | resume_epoch=%s', self.cfg.backbone, self.out, history[-1]['epoch'] if history else 0)
        self.logger.info('Config: %s', self.cfg.to_dict())
        try:
            from torch.utils.tensorboard import SummaryWriter
            self.writer = SummaryWriter(log_dir=str(self.out/'tensorboard'), purge_step=1 if self.cfg.resume else None)
            for row in history: self.scalars(row)
            self.writer.flush()
        except Exception as exc:
            self.logger.warning('TensorBoard disabled: %s',exc)
            if self.writer is not None:
                try: self.writer.close()
                except Exception: pass
            self.writer=None

    def scalars(self, row):
        if self.writer is None: return
        for key, value in flatten_row(row).items():
            if key != 'epoch' and isinstance(value, (int, float)) and math.isfinite(value):
                self.writer.add_scalar(key if key.startswith('val/') else f'train/{key}', value, row['epoch'])

    def progress(self, loader, epoch):
        return tqdm(loader, total=len(loader), desc=f'Epoch {epoch}/{self.cfg.epochs}', unit='batch', disable=not self.interactive, dynamic_ncols=True, leave=False)

    def batch(self, bar, step, total_steps, loss, speed, lr, gpu_mb=None):
        values = {'loss': f'{loss:.4f}', 'img/s': f'{speed:.1f}', 'lr': f'{lr:.3g}'}
        if gpu_mb is not None: values['GPU MB'] = f'{gpu_mb:.0f}'
        if self.interactive: bar.set_postfix(values, refresh=False)
        if step == 1 or step % 50 == 0 or step == total_steps:
            msg = f'Batch {step}/{total_steps} | ' + ' | '.join(f'{k}={v}' for k,v in values.items())
            if self.interactive:
                # Avoid console output disrupting the progress bar; still persist batch logs.
                rec = self.logger.makeRecord(self.logger.name, logging.INFO, __file__, 0, msg, (), None)
                for h in self.logger.handlers:
                    if isinstance(h, logging.FileHandler): h.handle(rec)
            else: self.logger.info(msg)

    def persist(self, history, roc):
        # Regenerate reports from checkpoint-backed history instead of appending duplicates.
        atomic_text(self.out/'history.json', lambda f: json.dump(history, f, indent=2, allow_nan=False))
        rows = [flatten_row(r) for r in history]
        columns = list(dict.fromkeys(k for row in rows for k in row))
        def write_csv(f):
            writer = csv.DictWriter(f, fieldnames=columns); writer.writeheader(); writer.writerows(rows)
        atomic_text(self.out/'results.csv', write_csv)
        plot_results(history, self.out/'results.png')
        if roc is not None: plot_roc(roc, self.out/'roc_curve.png')

    def epoch(self, history, roc):
        self.persist(history, roc)
        try:
            self.scalars(history[-1])
            if self.writer is not None: self.writer.flush()
        except Exception as error:
            self.logger.warning('TensorBoard disabled: %s',error)
            if self.writer is not None:
                try: self.writer.close()
                except Exception: pass
            self.writer=None
