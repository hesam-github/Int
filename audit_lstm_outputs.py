"""audit_lstm_outputs.py -- standalone audit of saved PIE head outputs.

What this file reads
--------------------
ped_intents_{split}.pkl written by pie_intent_experiment.test_chunk:

    {
        'ped_id':  list, one entry per window,
        'images':  list, one entry per window,
        'results': list of model outputs, one per window,
        'gt':      list of labels, one per window,
    }

What this file does NOT read
-----------------------------
The 128-d LSTM hidden state is not in that pickle. The number in
'results' is the sigmoid of decoder_dense, after gated_add fusion.
Calling it "LSTM output" in a paper is inaccurate. It is the head
probability.

Usage
-----
    python audit_lstm_outputs.py D:\path\to\run_dir
    python audit_lstm_outputs.py --split test run_a run_b run_c
    python audit_lstm_outputs.py --split val --out report.json run_dir

The script never trains, never loads a model, and never writes into
the run directory. Reports go to the current folder.
"""
import argparse
import json
import os
import pickle
from pathlib import Path

import numpy as np


def _load(run_dir, split):
    path = Path(run_dir) / ('ped_intents_%s.pkl' % split)
    if not path.is_file():
        raise FileNotFoundError(str(path))
    with path.open('rb') as fid:
        blob = pickle.load(fid)
    rows = [np.asarray(r, dtype=float).ravel() for r in blob['results']]
    if not rows:
        raise ValueError('%s has no windows' % path)
    if rows[0].size != 1:
        raise ValueError(
            '%s looks multi-class (width=%d). This script is binary only.'
            % (path, rows[0].size))
    y_prob = np.asarray([float(r[0]) for r in rows], dtype=np.float64)
    y_true = np.asarray(blob['gt'], dtype=np.float64).ravel().astype(int)
    if y_true.shape[0] != y_prob.shape[0]:
        raise ValueError(
            'gt length %d != results length %d in %s'
            % (y_true.shape[0], y_prob.shape[0], path))
    ped = blob.get('ped_id') or []
    track_id = []
    for item in ped:
        try:
            track_id.append(str(item[-1][0]))
        except Exception:
            track_id.append(None)
    if len(track_id) != len(y_prob):
        track_id = [None] * len(y_prob)
    return y_true, y_prob, track_id, str(path)


def _safe_div(a, b):
    return float(a) / float(b) if b else float('nan')


def _binary_at(y_true, y_prob, threshold):
    pred = (y_prob >= threshold).astype(int)
    tp = int(((pred == 1) & (y_true == 1)).sum())
    tn = int(((pred == 0) & (y_true == 0)).sum())
    fp = int(((pred == 1) & (y_true == 0)).sum())
    fn = int(((pred == 0) & (y_true == 1)).sum())
    return {
        'threshold': float(threshold),
        'tp': tp, 'tn': tn, 'fp': fp, 'fn': fn,
        'accuracy': _safe_div(tp + tn, tp + tn + fp + fn),
        'precision': _safe_div(tp, tp + fp),
        'recall': _safe_div(tp, tp + fn),
        'specificity': _safe_div(tn, tn + fp),
        'f1': _safe_div(2 * tp, 2 * tp + fp + fn),
        'balanced_acc': 0.5 * (
            _safe_div(tp, tp + fn) + _safe_div(tn, tn + fp)),
    }


def _auc_trapezoid(x, y):
    order = np.argsort(x)
    return float(np.trapz(y[order], x[order]))


def _roc_pr(y_true, y_prob):
    pos = int((y_true == 1).sum())
    neg = int((y_true == 0).sum())
    if pos == 0 or neg == 0:
        return {'roc_auc': float('nan'), 'pr_auc': float('nan')}
    order = np.argsort(-y_prob)
    yt = y_true[order]
    tps = np.cumsum(yt == 1)
    fps = np.cumsum(yt == 0)
    tpr = tps / pos
    fpr = fps / neg
    prec = tps / np.maximum(tps + fps, 1)
    roc = _auc_trapezoid(
        np.concatenate([[0.0], fpr]), np.concatenate([[0.0], tpr]))
    recall = np.concatenate([[0.0], tpr])
    precision = np.concatenate([[1.0], prec])
    pr = _auc_trapezoid(recall, precision)
    return {'roc_auc': roc, 'pr_auc': pr}


def _brier(y_true, y_prob):
    return float(np.mean((y_prob - y_true) ** 2))


def _nll(y_true, y_prob):
    p = np.clip(y_prob, 1e-7, 1.0 - 1e-7)
    return float(-np.mean(
        y_true * np.log(p) + (1 - y_true) * np.log(1 - p)))


def _ece(y_true, y_prob, n_bins=10):
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins = []
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i == n_bins - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        count = int(mask.sum())
        if count == 0:
            bins.append({'lo': float(lo), 'hi': float(hi), 'n': 0})
            continue
        conf = float(y_prob[mask].mean())
        acc = float(y_true[mask].mean())
        ece += (count / n) * abs(acc - conf)
        bins.append({
            'lo': float(lo), 'hi': float(hi), 'n': count,
            'mean_prob': conf, 'positive_rate': acc,
            'gap': float(acc - conf),
        })
    return float(ece), bins


def _score_by_class(y_true, y_prob):
    out = {}
    for label, name in ((0, 'neg'), (1, 'pos')):
        s = y_prob[y_true == label]
        if s.size == 0:
            out[name] = {'n': 0}
            continue
        out[name] = {
            'n': int(s.size),
            'mean': float(s.mean()),
            'std': float(s.std()),
            'p05': float(np.percentile(s, 5)),
            'p50': float(np.percentile(s, 50)),
            'p95': float(np.percentile(s, 95)),
            'frac_ge_0.5': float((s >= 0.5).mean()),
            'frac_lt_0.1': float((s < 0.1).mean()),
            'frac_gt_0.9': float((s > 0.9).mean()),
        }
    return out


def _track_level(y_true, y_prob, track_id):
    if not track_id or track_id[0] is None:
        return {'available': False}
    buckets = {}
    for tid, yt, yp in zip(track_id, y_true, y_prob):
        buckets.setdefault(tid, {'y': [], 'p': []})
        buckets[tid]['y'].append(int(yt))
        buckets[tid]['p'].append(float(yp))
    labels, means = [], []
    mixed = 0
    for bucket in buckets.values():
        ys = set(bucket['y'])
        if len(ys) != 1:
            mixed += 1
            continue
        labels.append(ys.pop())
        means.append(float(np.mean(bucket['p'])))
    if not labels:
        return {'available': False, 'mixed_label_tracks': mixed}
    yt = np.asarray(labels, dtype=int)
    yp = np.asarray(means, dtype=np.float64)
    at = _binary_at(yt, yp, 0.5)
    curves = _roc_pr(yt, yp)
    return {
        'available': True,
        'n_tracks': int(len(buckets)),
        'n_used': int(len(labels)),
        'mixed_label_tracks': mixed,
        'positive_rate': float(yt.mean()),
        'roc_auc': curves['roc_auc'],
        'at_0.5': at,
        'note': ('Track label is constant in PIE intention tracks. '
                 'Mean window probability is one number per track. '
                 'This is not the paper metric; window-level is.'),
    }


def _collapse_flags(y_prob, at):
    flags = []
    if at['recall'] == 1.0 and at['specificity'] == 0.0:
        flags.append('COLLAPSE_ALWAYS_POSITIVE at 0.5')
    if at['recall'] == 0.0 and at['specificity'] == 1.0:
        flags.append('COLLAPSE_ALWAYS_NEGATIVE at 0.5')
    if float((y_prob >= 0.5).mean()) > 0.98:
        flags.append('more than 98 percent of windows scored >= 0.5')
    if float((y_prob < 0.5).mean()) > 0.98:
        flags.append('more than 98 percent of windows scored < 0.5')
    if float(y_prob.std()) < 0.02:
        flags.append('score std < 0.02: head is nearly constant')
    return flags


def audit_one(run_dir, split):
    y_true, y_prob, track_id, path = _load(run_dir, split)
    at = _binary_at(y_true, y_prob, 0.5)
    curves = _roc_pr(y_true, y_prob)
    ece, bins = _ece(y_true, y_prob)
    sweep = [_binary_at(y_true, y_prob, t) for t in np.arange(0.1, 0.95, 0.05)]
    best_f1 = max(sweep, key=lambda r: r['f1'] if r['f1'] == r['f1'] else -1)
    return {
        'run_dir': str(run_dir),
        'pkl': path,
        'split': split,
        'n_windows': int(len(y_true)),
        'positive_rate': float(y_true.mean()),
        'majority_acc': float(max(y_true.mean(), 1.0 - y_true.mean())),
        'score': _score_by_class(y_true, y_prob),
        'at_0.5': at,
        'roc_auc': curves['roc_auc'],
        'pr_auc': curves['pr_auc'],
        'brier': _brier(y_true, y_prob),
        'nll': _nll(y_true, y_prob),
        'ece_10': ece,
        'calibration_bins': bins,
        'threshold_sweep': sweep,
        'best_f1_on_THIS_split': best_f1,
        'track_level': _track_level(y_true, y_prob, track_id),
        'flags': _collapse_flags(y_prob, at),
        'warning': (
            'best_f1_on_THIS_split is diagnostic. If split is test, '
            'do not use that threshold in the paper. Select on val only.'),
    }


def _fmt(row):
    lines = []
    lines.append('run: %s' % row['run_dir'])
    lines.append('pkl: %s' % row['pkl'])
    lines.append('windows=%d  positive_rate=%.4f  majority_acc=%.4f' % (
        row['n_windows'], row['positive_rate'], row['majority_acc']))
    lines.append('ROC-AUC=%.4f  PR-AUC=%.4f  Brier=%.4f  NLL=%.4f  ECE=%.4f' % (
        row['roc_auc'], row['pr_auc'], row['brier'], row['nll'], row['ece_10']))
    a = row['at_0.5']
    lines.append(
        'at 0.5: acc=%.4f  prec=%.4f  rec=%.4f  spec=%.4f  f1=%.4f  bAcc=%.4f'
        % (a['accuracy'], a['precision'], a['recall'],
           a['specificity'], a['f1'], a['balanced_acc']))
    lines.append('confusion at 0.5: tp=%d tn=%d fp=%d fn=%d' % (
        a['tp'], a['tn'], a['fp'], a['fn']))
    sc = row['score']
    for name in ('pos', 'neg'):
        s = sc[name]
        if s.get('n', 0) == 0:
            continue
        lines.append(
            'score %s: n=%d mean=%.3f p50=%.3f  frac>=0.5=%.3f  <0.1=%.3f  >0.9=%.3f'
            % (name, s['n'], s['mean'], s['p50'],
               s['frac_ge_0.5'], s['frac_lt_0.1'], s['frac_gt_0.9']))
    tr = row['track_level']
    if tr.get('available'):
        lines.append(
            'track-level: n=%d  pos_rate=%.4f  ROC-AUC=%.4f  (mean window prob)'
            % (tr['n_used'], tr['positive_rate'], tr['roc_auc']))
    if row['flags']:
        lines.append('FLAGS: ' + ' | '.join(row['flags']))
    b = row['best_f1_on_THIS_split']
    lines.append(
        'diagnostic best F1 on this split: thr=%.2f f1=%.4f rec=%.4f spec=%.4f'
        % (b['threshold'], b['f1'], b['recall'], b['specificity']))
    lines.append(row['warning'])
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run_dirs', nargs='+')
    parser.add_argument('--split', default='test')
    parser.add_argument('--out', default='lstm_output_audit.json')
    args = parser.parse_args()
    rows = []
    for run_dir in args.run_dirs:
        try:
            row = audit_one(run_dir, args.split)
        except Exception as exc:
            row = {'run_dir': run_dir, 'error': '%s: %s' % (type(exc).__name__, exc)}
        rows.append(row)
        print('=' * 70)
        if 'error' in row:
            print('FAILED %s\n%s' % (run_dir, row['error']))
        else:
            print(_fmt(row))
    Path(args.out).write_text(
        json.dumps(rows, indent=2, default=str), encoding='utf-8')
    print('=' * 70)
    print('wrote %s' % args.out)
    print('Head probability only. LSTM hidden state is not in the pickle.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
