"""branch_sweep.py -- unattended factorial of the residual branches.

Put this file in the same folder as train_pipeline.py
(D:\\PIE codes\\PIE\\branch_sweep.py) and run it with the same Python
that already trains the model.

Own protocol (15-frame windows, final eval overlap=1). This is NOT the
ClipCross table:

  python branch_sweep.py

ClipCross table (WACV 2025, Uziel and Bialer). Requires the patches in
train_pipeline.py, pie_data_Hesam.py and pie_intent.py. A 2-second
sequence (60 frames) is cut with 0.6 seconds of overlap. The network
reads only the last 0.5 seconds (15 frames).

  python branch_sweep.py --protocol clipcross

Other commands, always with the same --protocol you trained:

  python branch_sweep.py --protocol clipcross --rank
  python branch_sweep.py --protocol clipcross --test-all
  python branch_sweep.py --menu-check

Selection uses validation ROC-AUC of the protocol being trained.
Test is reported after training and is not used to pick a winner.
"""
import argparse
import builtins
import json
import os
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
PIE_PATH = os.environ.get('PIE_PATH', r'D:\PIE codes\PIE_dataset')
OUT = HERE / 'branch_sweep_runs'
PROTOCOL = 'own'

HP = dict(
    framework='tensorflow', lr=1e-5, clipvalue=None, batch_size=64,
    hidden_units=128, reg=0.001, lstm_dropout=0.4, lstm_recurrent_dropout=0.2,
    convlstm_filters=64, convlstm_kernel=2,
    es_min_delta=1e-4, es_patience=10,
    plateau_patience=3, plateau_factor=0.5, plateau_min_lr=1e-7, plateau_min_delta=1e-4,
    n_epochs=400, seed=1, data_seed=42, split_seed=42, deterministic_ops=True,
    attach_pose=True, log_mode='clean', threshold_space='raw', decision_threshold=0.5,
)
DATA_OPTS = {
    'fstride': 1, 'sample_type': 'all', 'height_rng': [0, float('inf')], 'squarify_ratio': 0,
    'data_split_type': 'default', 'seq_type': 'intention',
    'min_track_size': 15, 'max_size_observe': 15, 'max_size_predict': 5, 'seq_overlap_rate': 0.5,
    'balance': True, 'crop_type': 'context', 'crop_mode': 'pad_resize',
    'encoder_input_type': [], 'decoder_input_type': ['bbox'], 'output_type': ['intention_binary'],
}

ARMS = [
    dict(id='bbox', star=False, feats=[], sidewalk='n'),
    dict(id='pose', star=False, feats=['pose_dyn'], sidewalk='n'),
    dict(id='scrit', star=False, feats=['scene_critical'], sidewalk='n'),
    dict(id='pose_scrit', star=False, feats=['pose_dyn', 'scene_critical'], sidewalk='n'),
    dict(id='cwtl', star=False, feats=['cw_node', 'tl_node'], sidewalk='n'),
    dict(id='cwtl_pose', star=False, feats=['cw_node', 'tl_node', 'pose_dyn'], sidewalk='n'),
    dict(id='cwtl_scrit', star=False, feats=['cw_node', 'tl_node', 'scene_critical'], sidewalk='n'),
    dict(id='cwtl_pose_scrit', star=False, feats=['cw_node', 'tl_node', 'pose_dyn', 'scene_critical'], sidewalk='n'),
    dict(id='star', star=True, feats=['scene_star'], sidewalk='n'),
    dict(id='star_pose', star=True, feats=['scene_star', 'pose_dyn'], sidewalk='n'),
    dict(id='star_scrit', star=True, feats=['scene_star', 'scene_critical'], sidewalk='n'),
    dict(id='star_pose_scrit', star=True, feats=['scene_star', 'pose_dyn', 'scene_critical'], sidewalk='n'),
    dict(id='scrit_sw', star=False, feats=['scene_critical', 'sidewalk_rel'], sidewalk='s'),
    dict(id='scrit_pcrit', star=False, feats=['scene_critical', 'pose_critical'], sidewalk='n'),
    dict(id='scrit_sw2', star=False, feats=['scene_critical', 'sidewalk_rel'], sidewalk='s'),
    dict(id='cwtl_sw2', star=False, feats=['cw_node', 'tl_node', 'sidewalk_rel'], sidewalk='s'),
    dict(id='star_pose_sw2', star=True, feats=['scene_star', 'pose_dyn', 'sidewalk_rel'], sidewalk='s'),
    dict(id='cwtl_pose_scrit_sw2', star=False,
         feats=['cw_node', 'tl_node', 'pose_dyn', 'scene_critical', 'sidewalk_rel'], sidewalk='s'),
    dict(id='cwtl_pcrit', star=False, feats=['cw_node', 'tl_node', 'pose_critical'], sidewalk='n'),
    dict(id='agent_rel', star=False, feats=['agent_rel'], sidewalk='n'),
    dict(id='cwtl_agent', star=False, feats=['cw_node', 'tl_node', 'agent_rel'], sidewalk='n'),
]

ARM_BY_ID = {arm['id']: arm for arm in ARMS}


class Tee:
    def __init__(self, stream, logfile, buf):
        self.stream, self.logfile, self.buf = stream, logfile, buf

    def write(self, s):
        self.stream.write(s)
        if self.logfile is not None and not self.logfile.closed:
            self.logfile.write(s)
        self.buf.append(s)
        return len(s)

    def flush(self):
        self.stream.flush()
        if self.logfile is not None and not self.logfile.closed:
            self.logfile.flush()

    def __getattr__(self, name):
        return getattr(self.stream, name)


class Feeder:
    """Answer every input() from the prompt text. A missing menu raises.

    The audit line is written to the real stdout and the log file, not to
    buf. decide() also drops any [feeder] line. Without both, the previous
    prompt tag stays in the next buffer and the next menu receives the
    previous answer.
    """

    def __init__(self, arm, buf, tee=None):
        self.arm = arm
        self.buf = buf
        self.tee = tee
        self.audit = []

    def __call__(self, prompt=''):
        text = ''.join(self.buf) + str(prompt)
        self.buf.clear()
        ans = decide(text, self.arm)
        self.audit.append({'prompt': str(prompt).strip()[:160], 'answer': ans})
        line = '[feeder] %r  <= %s\n' % (ans, str(prompt).strip()[:100])
        if self.tee is None:
            print(line, end='', flush=True)
        else:
            self.tee.stream.write(line)
            self.tee.stream.flush()
            if self.tee.logfile is not None and not self.tee.logfile.closed:
                self.tee.logfile.write(line)
                self.tee.logfile.flush()
        return ans


def _menu_index(text, name):
    import re
    found = {n: idx for idx, n in re.findall(r'\[(\d+)\] \+(\w+)', text)}
    if name not in found:
        raise RuntimeError(
            '[feeder] %r is not in the decoder menu.\nAvailable: %s\n--- menu ---\n%s'
            % (name, sorted(found), text[-2500:]))
    return found[name]


def decide(text, arm):
    # A [feeder] echo contains the previous prompt tag. Matching it first
    # hands the previous answer to the current menu.
    p = '\n'.join(line for line in str(text).splitlines() if '[feeder]' not in line)
    if '[sidewalk_rel]' in p and 'n/s/p' in p:
        return arm.get('sidewalk', 'n')
    if '[offline_features]' in p:
        return '0,1'
    if '[use_visual]' in p:
        return 'y'
    if '[backbone]' in p:
        return '0'
    if '--- Branch fusion ---' in p and 'Select [1-4]' in p:
        return '4'
    if '[grouping] 0 or a list' in p:
        return '0'
    if 'default: keep pack' in p:
        return ''
    if '0..' in p and '[default:' in p:
        return '1'
    if '[scene_star]' in p and 'y/n' in p:
        return 'y' if arm['star'] else 'n'
    if '--- Architecture ---' in p and 'Select [1-' in p:
        return '5'
    if '[branch] replace' in p:
        return 'n'
    if '[bbox_mode]' in p:
        return '0'
    if '[visual_norm]' in p:
        return 'n'
    if '[visual_percentile]' in p:
        return 'n'
    if '[capacity] select preset' in p:
        return '0'
    if '[capacity]' in p and 'log1p' in p:
        return 'n'
    if '[capacity]' in p and 'return_sequences' in p:
        return 'n'
    if '[visual_pipeline] proceed' in p:
        return 'y'
    if '[log_mode]' in p:
        return '0'
    if '[balance_mode]' in p:
        return '2'
    if '[flow_representation]' in p:
        raise RuntimeError('[feeder] flow menu appeared. Offline must be 0,1, not flow.')
    if '[monitor_metric]' in p:
        return '1'
    if '[sampling_protocol]' in p:
        if PROTOCOL == 'clipcross':
            return '1'
        return '0'
    if '--- label task ---' in p or 'Select [0/1] (default 0)' in p:
        return '0'
    if '[loss_function]' in p:
        return '4'
    if '[bce_plus_focal] gamma' in p or 'gamma [default: 2.0]' in p:
        return ''
    if 'focal_weight' in p:
        return ''
    if 'custom pos_weight' in p:
        return '0.6'
    if 'choice [0/1]' in p:
        return '1'
    if '[clip_mode]' in p:
        return '3'
    if '[weight_decay]' in p:
        return ''
    if 'Choose [1/2]' in p:
        return '2'
    if '[normalize_bbox]' in p:
        return '0'
    if '[plateau]' in p:
        return 'y'
    if '[eval_every]' in p:
        return '4'
    if '[final_eval]' in p:
        if '! enter 0, 1 or 2' in p:
            raise RuntimeError(
                '[feeder] final_eval has no val-only choice. Add menu answer 3 in '
                'train_helpers.interactive_pick_final_splits before this sweep.')
        return '3'
    if '[pose_scale]' in p:
        return '1'
    if '[pose_min_height]' in p and '0/1/2' in p:
        return '1'
    if '[tte]' in p:
        return 'n'
    if '[data_split_type]' in p:
        return '0'
    if '[seed] train seed' in p:
        return '1'
    if '[seed] shuffle seed' in p:
        return ''
    if '[seed] data seed' in p:
        return '42'
    if '[static_pack]' in p:
        return 'n'
    if '[pedestrian attributes]' in p or "Enter comma-separated indices, 'a' or 'n'" in p:
        return 'n'
    if '[scene] 0, a, or' in p:
        return '0'
    if '[decoder_features]' in p:
        if not arm['feats']:
            return '0'
        return ','.join(_menu_index(p, name) for name in arm['feats'])
    if '[extra_norm]' in p:
        return '1'
    if 'aux_loss_weight' in p:
        return '0.25'
    if '[run_name]' in p:
        prefix = 'swcc_' if PROTOCOL == 'clipcross' else 'sw_'
        return prefix + arm['id']
    raise RuntimeError('[feeder] no answer for this menu:\n%s' % p[-1500:])


def _arm(spec_id):
    if spec_id not in ARM_BY_ID:
        raise SystemExit('unknown arm %s. Choices: %s' % (spec_id, list(ARM_BY_ID)))
    return ARM_BY_ID[spec_id]


def _require_clipcross_patches():
    """Stop before fit if the pipeline would still feed 60 frames."""
    if PROTOCOL != 'clipcross':
        return
    import inspect
    import train_pipeline
    import pie_data_Hesam
    src = inspect.getsource(train_pipeline.apply_sampling_protocol)
    tracks = inspect.getsource(pie_data_Hesam.get_tracks)
    if "sample_span" not in src or "keep_tail" not in tracks:
        raise SystemExit(
            '[sweep] ClipCross patches are missing.\n'
            'train_pipeline.apply_sampling_protocol must set sample_span=60 and '
            'max_size_observe=15.\n'
            'pie_data_Hesam.get_tracks must accept keep_tail.\n'
            'Do not start this sweep: the network must read 15 frames, not 60.')


def _install_plot_guard():
    """A missing split must not crash the comparison plot."""
    try:
        import plot_metrics
    except Exception as exc:
        print('[sweep] plot guard not installed: %r' % (exc,))
        return
    orig = plot_metrics.plot_metrics_comparison

    def safe(train_metrics, val_metrics, test_metrics, save_path, title):
        def box(d):
            return d if isinstance(d, dict) else {}
        return orig(box(train_metrics), box(val_metrics), box(test_metrics), save_path, title)

    plot_metrics.plot_metrics_comparison = safe


def child(spec_id):
    arm = _arm(spec_id)
    out = OUT / arm['id']
    out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(HERE))
    os.environ['PIE_PATH'] = PIE_PATH
    _require_clipcross_patches()
    logf = open(out / 'console.log', 'w', encoding='utf-8')
    buf = []
    tee = Tee(sys.stdout, logf, buf)
    sys.stdout = tee
    feeder = Feeder(arm, buf, tee)
    builtins.input = feeder
    t0, status, result, err = time.time(), 'ok', None, None
    print('[sweep] protocol=%s arm=%s star=%s feats=%s' % (
        PROTOCOL, arm['id'], arm['star'], arm['feats']), flush=True)
    if PROTOCOL == 'clipcross':
        print('[sweep] ClipCross: cut 60-frame sequences, overlap 0.3 (stride 42). '
              'The network reads the last 15 frames. batch=%s' % HP['batch_size'], flush=True)
    print('[sweep] es_patience=%s es_min_delta=%s plateau_patience=%s pos_weight=0.6'
          % (HP['es_patience'], HP['es_min_delta'], HP['plateau_patience']), flush=True)
    try:
        _install_plot_guard()
        from train_pipeline import run_training_pipeline
        result = run_training_pipeline(dict(HP), DATA_OPTS, PIE_PATH)
        _check_arm(result, arm)
    except BaseException:
        status, err = 'failed', traceback.format_exc()
        print(err)
    row = _summarize(result, arm, (time.time() - t0) / 60.0, status, err)
    with open(OUT / 'index.jsonl', 'a', encoding='utf-8') as fid:
        fid.write(json.dumps(row, default=str) + '\n')
    (out / 'answers.json').write_text(json.dumps(feeder.audit, indent=2), encoding='utf-8')
    if status == 'ok':
        (out / 'done.json').write_text(json.dumps(row, default=str), encoding='utf-8')
    sys.stdout = tee.stream
    logf.close()
    return 0 if status == 'ok' else 1


def _saved_data_opts(result):
    path = Path(result['saved_files_path']) / 'hyperparams.json'
    if not path.is_file():
        return {}
    blob = json.loads(path.read_text(encoding='utf-8'))
    return blob.get('data_opts') or {}


def _check_arm(result, arm):
    o = result['opts']
    bad = []
    if PROTOCOL == 'clipcross':
        if o.get('sampling_protocol') != 'clipcross':
            bad.append(('sampling_protocol', o.get('sampling_protocol')))
        data_opts = _saved_data_opts(result)
        if int(data_opts.get('max_size_observe') or 0) != 15:
            bad.append(('max_size_observe', data_opts.get('max_size_observe')))
        if int(data_opts.get('sample_span') or 0) != 60:
            bad.append(('sample_span', data_opts.get('sample_span')))
        if float(data_opts.get('seq_overlap_rate') or -1) != 0.3:
            bad.append(('seq_overlap_rate', data_opts.get('seq_overlap_rate')))
    if o.get('architecture') != 'branchattn_temporal':
        bad.append('architecture')
    if o.get('branch_mode') != 'gated_add':
        bad.append('branch_mode')
    if bool(o.get('use_scene_graph')) != bool(arm['star']):
        bad.append('scene_star')
    if abs(float(o.get('aux_loss_weight') or 0) - 0.25) > 1e-9:
        bad.append('aux')
    if 'pw0.6' not in str(o.get('loss_name')):
        bad.append(('loss', o.get('loss_name')))
    if list(o.get('final_splits') or []) != ['val']:
        bad.append(('final_splits', o.get('final_splits')))
    saved = Path(result['saved_files_path']) / 'choices.json'
    chosen = []
    if saved.is_file():
        choices = json.loads(saved.read_text(encoding='utf-8'))
        chosen = list(choices.get('decoder_features') or [])
    expected = ['bbox'] + _expected_columns(arm)
    if set(chosen) != set(expected):
        bad.append(('decoder', chosen, expected))
    if bad:
        raise AssertionError('arm %s did not match the spec: %s' % (arm['id'], bad))


def _expected_columns(arm):
    cols = []
    for name in arm['feats']:
        if name == 'scene_star':
            cols.extend(['tl_node', 'cw_node'])
        else:
            cols.append(name)
    return cols


def _summarize(result, arm, minutes, status, err):
    row = dict(arm=arm['id'], star=arm['star'], feats=arm['feats'], status=status,
               protocol=PROTOCOL, minutes=round(minutes, 1), error=(err or '')[-800:])
    if not result:
        return row
    run_dir = Path(result['saved_files_path'])
    row['run_dir'] = str(run_dir)
    val = (result.get('metrics') or {}).get('val') or {}
    row['val_protocol'] = (result.get('opts') or {}).get('sampling_protocol', 'own')
    row['val_roc_auc'] = val.get('roc_auc')
    row['val_recall'] = val.get('recall')
    row['val_specificity'] = val.get('specificity')
    row['val_n'] = val.get('n_test_samples')
    if row['val_protocol'] == 'own':
        row['val_overlap1_roc_auc'] = val.get('roc_auc')
        row['val_overlap1_recall'] = val.get('recall')
        row['val_overlap1_specificity'] = val.get('specificity')
    metrics_path = run_dir / 'epoch_metrics.json'
    if metrics_path.is_file():
        em = json.loads(metrics_path.read_text(encoding='utf-8'))
        if em:
            key = 'val_roc_auc' if 'val_roc_auc' in em[0] else 'val_auc'
            best = max(em, key=lambda r: r.get(key) if isinstance(r.get(key), (int, float)) else -1)
            row['best_epoch'] = best.get('epoch')
            row['best_epoch_val_auc'] = best.get(key)
    if row.get('val_roc_auc') is None and row.get('val_overlap1_roc_auc') is None:
        row['status'] = 'no_val'
        row['error'] = (row.get('error') or '') + ' val roc_auc missing. Is final_eval answer 3 wired?'
    return row


def _rows():
    rows = {}
    path = OUT / 'index.jsonl'
    if path.is_file():
        for line in path.read_text(encoding='utf-8').splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            prev = rows.get(row['arm'])
            if prev and prev.get('status') == 'ok' and row.get('status') != 'ok':
                continue
            rows[row['arm']] = row
    if OUT.is_dir():
        for arm_dir in OUT.iterdir():
            done = arm_dir / 'done.json'
            if done.is_file():
                row = json.loads(done.read_text(encoding='utf-8'))
                if row.get('status') == 'ok':
                    rows[row['arm']] = row
    return rows


def _auc(row):
    if row.get('val_roc_auc') is not None:
        return row['val_roc_auc']
    return row.get('val_overlap1_roc_auc')


def rank():
    rows = [r for r in _rows().values() if r.get('status') == 'ok' and _auc(r) is not None]
    if not rows:
        print('[rank] no finished arm with a validation ROC-AUC.')
        return None
    rows.sort(key=lambda r: -float(_auc(r)))
    label = 'paperVal' if PROTOCOL == 'clipcross' else 'valAUC'
    print('%-18s %8s %8s %8s  %s' % ('arm', label, 'recall', 'spec', 'features'))
    for r in rows:
        print('%-18s %8.4f %8.4f %8.4f  %s' % (
            r['arm'], float(_auc(r)),
            r.get('val_recall') or r.get('val_overlap1_recall') or float('nan'),
            r.get('val_specificity') or r.get('val_overlap1_specificity') or float('nan'),
            ','.join(r['feats']) or 'bbox only'))
    if PROTOCOL == 'clipcross':
        print('[rank] winner by ClipCross VAL roc_auc. obs=15, sample span=60, overlap=0.3.')
        print('[rank] this is not the old overlap=1 table of 49792 windows.')
    else:
        print('[rank] winner by overlap=1 VAL roc_auc: %s  (test was not used)' % rows[0]['arm'])
    if len(rows) >= 2:
        gap = float(_auc(rows[0])) - float(_auc(rows[1]))
        print('[rank] gap to second place = %.4f' % gap)
        if gap < 0.01:
            print('[rank] one seed cannot separate a gap under 0.01. Do not call it a proven winner.')
    return rows[0]


ORACLE_ARMS = {
    'cwtl', 'cwtl_pose', 'cwtl_scrit', 'cwtl_pose_scrit',
    'star', 'star_pose', 'star_scrit', 'star_pose_scrit',
    'cwtl_sw2', 'star_pose_sw2', 'cwtl_pose_scrit_sw2', 'cwtl_pcrit',
    'agent_rel', 'cwtl_agent',
}


def _score_test(row):
    """Score TEST for one finished arm. Does not train and does not rank."""
    run_dir = row.get('run_dir')
    if not run_dir:
        raise RuntimeError('%s has no run_dir in done.json' % row.get('arm'))
    buf = []
    real_out = sys.stdout
    sys.stdout = Tee(real_out, None, buf)

    spec = ARM_BY_ID.get(row.get('arm'), {})
    sidewalk_ans = spec.get('sidewalk', 'n')

    def _input(prompt=''):
        text = ''.join(buf) + str(prompt)
        buf.clear()
        if '[sidewalk_rel]' in text and 'n/s/p' in text:
            ans = sidewalk_ans
        elif '[pedestrian attributes]' in text or "Enter comma-separated indices, 'a' or 'n'" in text:
            ans = 'n'
        elif '[scene] 0, a, or' in text:
            ans = '0'
        else:
            raise RuntimeError('[test-all] unexpected menu:\n%s' % text[-1500:])
        print('[feeder] %r' % ans, flush=True)
        return ans

    builtins.input = _input
    sys.path.insert(0, str(HERE))
    os.environ['PIE_PATH'] = PIE_PATH
    import evaluate_saved_run as saved_eval
    original = saved_eval.evaluate_saved_run
    choices_path = Path(run_dir) / 'choices.json'

    def _eval_test_only(path, pie_path=None):
        blob = json.loads(choices_path.read_text(encoding='utf-8'))
        blob.setdefault('hp', {})['final_splits'] = ['test']
        blob.setdefault('opts', {})['final_splits'] = ['test']
        backup = choices_path.read_text(encoding='utf-8')
        choices_path.write_text(json.dumps(blob, indent=2, default=str), encoding='utf-8')
        try:
            return original(path, pie_path)
        finally:
            choices_path.write_text(backup, encoding='utf-8')

    try:
        result = _eval_test_only(run_dir, PIE_PATH)
    finally:
        sys.stdout = real_out
        try:
            import tensorflow as tf
            tf.keras.backend.clear_session()
        except Exception:
            pass
    test = (result.get('metrics') or {}).get('test') or {}
    return {k: test.get(k) for k in (
        'roc_auc', 'recall', 'specificity', 'precision', 'f1',
        'accuracy', 'balanced_acc', 'pr_auc', 'nll',
        'n_test_samples', 'positive_rate_gt', 'confusion_matrix')}


def _class_counts(test):
    n = test.get('n_test_samples')
    cm = test.get('confusion_matrix')
    if isinstance(cm, list) and len(cm) == 2 and all(isinstance(r, list) and len(r) == 2 for r in cm):
        tn, fp = int(cm[0][0]), int(cm[0][1])
        fn, tp = int(cm[1][0]), int(cm[1][1])
        return tn + fn, tp + fp, (tn + fp + fn + tp)
    if n is None or test.get('positive_rate_gt') is None:
        return None, None, n
    pos = int(round(float(test['positive_rate_gt']) * int(n)))
    return int(n) - pos, pos, int(n)


def _print_windows(test):
    neg, pos, n = _class_counts(test)
    print('[windows] test n=%s non-cross=%s cross=%s' % (n, neg, pos))
    if PROTOCOL != 'clipcross':
        return
    print('[windows] ClipCross supplement section 4 claims test 807 non-cross + 1975 cross.')
    print('[windows] ClipCross supplement section 5 claims test 414 non-cross + 1386 cross.')
    print('[windows] The paper itself disagrees. This run reports the count it built.')
    if n == 2782 and neg == 807 and pos == 1975:
        print('[windows] this count matches supplement section 4. Your features stay.')
    elif n == 1800 and neg == 414 and pos == 1386:
        print('[windows] this count matches supplement section 5. Your features stay.')
    else:
        print('[windows] this count is neither published pair, so do not write it on their row yet.')


def test_all(only=None):
    """Score TEST for every finished arm. Selection stays on val."""
    rows = [r for r in _rows().values() if r.get('status') == 'ok' and _auc(r) is not None]
    if only:
        wanted = set(only)
        rows = [r for r in rows if r.get('arm') in wanted]
        missing = wanted - {r.get('arm') for r in rows}
        if missing:
            print('[test-all] no done.json for %s' % sorted(missing))
    if not rows:
        print('[test-all] no finished arm.')
        return 1
    rows.sort(key=lambda r: -float(_auc(r)))
    if PROTOCOL == 'clipcross':
        print('[test-all] %d arms. Rank stays on ClipCross VAL (span=60, obs=15, overlap=0.3).' % len(rows))
    else:
        print('[test-all] %d arms. Rank stays by overlap=1 VAL. Test is reported, not used for selection.' % len(rows))
    print('[test-all] oracle arms are labelled. Do not headline them.')
    out_rows = []
    for n, row in enumerate(rows, 1):
        arm = row['arm']
        print('[test-all] %d/%d %s  val_auc=%.4f  %s' % (
            n, len(rows), arm, float(_auc(row)), row.get('run_dir')), flush=True)
        try:
            test = _score_test(row)
            status = 'ok'
            err = ''
        except Exception as exc:
            test = {}
            status = 'fail'
            err = '%s: %s' % (type(exc).__name__, exc)
            traceback.print_exc()
        _print_windows(test)
        item = {
            'arm': arm,
            'oracle': arm in ORACLE_ARMS,
            'feats': row.get('feats') or [],
            'val_roc_auc': _auc(row),
            'run_dir': row.get('run_dir'),
            'status': status,
            'error': err,
            'test': test,
        }
        out_rows.append(item)
        neg, pos, nwin = _class_counts(test)
        print('[test-all] %s status=%s test_auc=%s recall=%s spec=%s n=%s non-cross=%s cross=%s' % (
            arm, status, test.get('roc_auc'), test.get('recall'), test.get('specificity'),
            nwin, neg, pos), flush=True)
    OUT.mkdir(exist_ok=True)
    (OUT / 'all_test.json').write_text(
        json.dumps(out_rows, indent=2, default=str), encoding='utf-8')
    lines = ['%-18s %6s %8s %8s %8s %8s %8s  %s' % (
        'arm', 'oracle', 'valAUC', 'testAUC', 'recall', 'spec', 'n', 'features')]
    for item in out_rows:
        t = item['test']
        _, _, nwin = _class_counts(t)
        lines.append('%-18s %6s %8.4f %8s %8s %8s %8s  %s' % (
            item['arm'],
            'YES' if item['oracle'] else 'no',
            float(item['val_roc_auc']),
            ('%.4f' % t['roc_auc']) if t.get('roc_auc') is not None else 'FAIL',
            ('%.4f' % t['recall']) if t.get('recall') is not None else '',
            ('%.4f' % t['specificity']) if t.get('specificity') is not None else '',
            '' if nwin is None else str(nwin),
            ','.join(item['feats']) or 'bbox only'))
    text = '\n'.join(lines)
    (OUT / 'all_test.txt').write_text(text + '\n', encoding='utf-8')
    print(text)
    print('[test-all] wrote %s' % (OUT / 'all_test.txt'))
    print('[test-all] do not pick the paper model from the testAUC column.')
    return 0 if all(item['status'] == 'ok' for item in out_rows) else 1


def driver(ids):
    OUT.mkdir(exist_ok=True)
    sys.path.insert(0, str(HERE))
    _require_clipcross_patches()
    print('[sweep] protocol=%s  %d arms -> %s' % (PROTOCOL, len(ids), OUT))
    import subprocess
    env = dict(os.environ)
    env['PYTHONIOENCODING'] = 'utf-8'
    env['PYTHONUNBUFFERED'] = '1'
    env['PIE_PATH'] = PIE_PATH
    for n, spec_id in enumerate(ids, 1):
        if (OUT / spec_id / 'done.json').is_file():
            print('[sweep] %d/%d skip %s (done.json)' % (n, len(ids), spec_id))
            continue
        print('[sweep] %d/%d start %s' % (n, len(ids), spec_id), flush=True)
        proc = subprocess.Popen(
            [sys.executable, '-u', str(Path(__file__).resolve()), '--one', spec_id,
             '--protocol', PROTOCOL],
            cwd=str(HERE), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace', env=env)
        for line in proc.stdout:
            print(line, end='')
        print('[sweep] %d/%d end %s rc=%s' % (n, len(ids), spec_id, proc.wait()), flush=True)
    rank()
    print('[sweep] training finished. Scoring TEST for every finished arm.')
    print('[sweep] selection stays on val. Do not pick the paper model from the test column.')
    test_all()


DECODER_MENU_STAR = """
[grouping] ON (scene_star). A pack is ONE row and ONE LSTM branch.
[decoder_features] decoder input = bbox (always) + optional extras:
  [8] +pose_dyn (16 numbers per frame)
  [11] +scene_critical (16 numbers per frame)
  [20] +scene_star (14 numbers per frame) -- PACK of 2
        - tl_node (9)
        - cw_node (5)
  [21] +velocity (4 numbers per frame)
[decoder_features] extra indices, comma-separated (e.g. 1,3) [default: 0]:
"""

DECODER_MENU_SEPARATE = """
[grouping] OFF
[decoder_features] decoder input = bbox (always) + optional extras:
  [8] +pose_dyn (16 numbers per frame)
  [11] +scene_critical (16 numbers per frame)
  [18] +cw_node (5 numbers per frame)
  [19] +tl_node (9 numbers per frame)
[decoder_features] extra indices, comma-separated (e.g. 1,3) [default: 0]:
"""


def menu_check():
    star = ARM_BY_ID['star_pose']
    plain = ARM_BY_ID['cwtl_pose_scrit']
    checks = [
        ('[offline_features]: ', '0,1', star),
        ('Select [1-9] (default pie_convlstm): \n--- Architecture ---', '5', star),
        ('--- Branch fusion ---\nSelect [1-4] (default 1): ', '4', star),
        ('[grouping] 0 or a list such as 1,2 [default: 0]: ', '0', star),
        ('[scene_star] y/n [default: n]: ', 'y', star),
        ('[scene_star] y/n [default: n]: ', 'n', plain),
        ('[branch] replace the visual temporal block? [y/N]: ', 'n', star),
        ('[branch] replace the per-branch LSTM? [y/N]: ', 'n', star),
        ('[loss_function] enter a number from the list above [default: 0]: ', '4', star),
        ('  [bce_plus_focal] gamma [default: 2.0]: ', '', star),
        ('  [bce_plus_focal] focal_weight [default: 1.0]: ', '', star),
        ('    choice [0/1] [default: 0]: ', '1', star),
        ('    custom pos_weight [default: 1.0]: ', '0.6', star),
        ('[final_eval] 0, 1, 2 or 3 [default: 0]: ', '3', star),
        ('[scene_star] [default: keep pack]: ', '', star),
        ('  [scene_star] 0..7 [default: 0]: ', '1', star),
        ('aux_loss_weight (default 0.0): ', '0.25', star),
        (DECODER_MENU_STAR, '20,8', star),
        (DECODER_MENU_SEPARATE, '18,19,8,11', plain),
        ('[decoder_features] extra indices [default: 0]: ', '0', ARM_BY_ID['bbox']),
        ('[sampling_protocol] 0/1/2/3 [default 0]: ', '1' if PROTOCOL == 'clipcross' else '0', star),
    ]
    checks[1] = (
        '--- Architecture ---\n  5. branchattn_temporal\nSelect [1-9] (default pie_convlstm): ',
        '5', star)
    for text, expect, arm in checks:
        got = decide(text, arm)
        if got != expect:
            raise SystemExit('menu-check failed for %s: got %r expected %r\n%s' % (
                arm['id'], got, expect, text[:300]))
    try:
        decide('[final_eval] 0, 1 or 2 [default: 0]: \n  ! enter 0, 1 or 2.', star)
    except RuntimeError as exc:
        if 'val-only' not in str(exc):
            raise
    else:
        raise SystemExit('menu-check: rejected final_eval did not raise')
    print('[menu-check] %d prompts resolved' % len(checks))
    return 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--one', default=None)
    parser.add_argument('--arms', nargs='*', default=None)
    parser.add_argument('--menu-check', action='store_true')
    parser.add_argument('--rank', action='store_true')
    parser.add_argument('--test-winner', action='store_true')
    parser.add_argument('--test-all', action='store_true')
    parser.add_argument('--test-arms', nargs='*', default=None)
    parser.add_argument('--protocol', choices=['own', 'clipcross'], default='own')
    args = parser.parse_args()
    global PROTOCOL, OUT
    PROTOCOL = args.protocol
    if PROTOCOL == 'clipcross':
        OUT = HERE / 'branch_sweep_runs_clipcross'
        print('[sweep] ClipCross folder: %s' % OUT)
        print('[sweep] sequences are 60 frames with overlap 0.3. The network reads 15 frames.')
        print('[sweep] the old branch_sweep_runs folder is not reused.')
    if args.menu_check:
        return menu_check()
    if args.rank:
        rank()
        return 0
    if args.test_all:
        return test_all()
    if args.test_arms:
        return test_all(args.test_arms)
    if args.test_winner:
        rows = [r for r in _rows().values() if r.get('status') == 'ok' and _auc(r) is not None]
        if not rows:
            return 1
        rows.sort(key=lambda r: -float(_auc(r)))
        print('[test-winner] scoring only %s. Prefer --test-all. Test is not a selection metric.' % rows[0]['arm'])
        return test_all([rows[0]['arm']])
    if args.one:
        return child(args.one)
    ids = args.arms or [arm['id'] for arm in ARMS]
    driver(ids)
    return 0


if __name__ == '__main__':
    sys.exit(main() or 0)
