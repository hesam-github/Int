"""
train_helpers.py

Helper utilities extracted from train_pie_intent_tensorflow_gpu.py, to keep
the main training script focused on the actual training flow.

Contains:
  - format_lr_tag: formats a learning rate as a short folder-name tag.
  - Interactive prompt helpers: interactive_pick_architecture,
    interactive_pick_new_run_name, interactive_pick_balance_mode,
    interactive_pick_monitor_metric,
    interactive_pick_data_split (plus their small private helpers
    _is_valid_name / _list_existing_run_dirs / _carve_validation_split).
  - build_split_sequences: wraps generate_data_trajectory_sequence() for
    all three splits, including the manual val-carve needed for kfold.
  - Tee: duplicates stdout/stderr writes to both the console and a log file.
  - compute_full_metrics: computes the full metrics dict (accuracy,
    precision, recall, f1, roc_auc, pr_auc, nll, ece, brier_score,
    confusion_matrix, etc.) at a given decision threshold.
  - print_full_history_table: pretty-prints the per-epoch history table
    from history.pkl.

NOTE: No logic was changed while moving these out of the main script --
only the location changed.

`focal_loss` / `weighted_binary_crossentropy` imports needed by
interactive_pick_loss_function are imported here directly from
focal_loss.py.
"""
import re
import os
import glob
import json
import numpy as np

from focal_loss import binary_focal_loss, weighted_binary_crossentropy, composite_intent_loss
from log_mode import set_log_mode, phase

from augmentation import AUGMENTATION_CFG, _describe_aug_cfg
from focal_loss import (binary_focal_loss, weighted_binary_crossentropy,
                        composite_intent_loss, bce_plus_focal_loss)

def find_kfold_run_dirs(experiments_root, framework, architecture):
    """
    Scans experiments_root/framework/architecture/ for run folders whose
    name contains a kfold tag ('kfold<N>_f<K>', produced by
    build_data_split_tag for data_split_type='kfold'), sorted by fold.

    :return: list of dicts: {'path', 'folder_name', 'num_folds', 'fold'}
    """
    architecture_dir = os.path.join(experiments_root, framework, architecture)
    if not os.path.isdir(architecture_dir):
        return []

    # BUGFIX: the previous pattern ended in \b, which never matches here --
    # '_' counts as a \w character in Python regex, so there is no word
    # boundary between the fold digit and the '_' that always follows it
    # in real run names (build_run_hyperparam_tag always appends more
    # tag segments right after split_tag). \d+ is already greedy, so
    # dropping \b does not risk misreading e.g. 'f10' as 'f1'.
    pattern = re.compile(r'kfold(\d+)_f(\d+)')
    matches = []
    for name in sorted(os.listdir(architecture_dir)):
        full_path = os.path.join(architecture_dir, name)
        if not os.path.isdir(full_path):
            continue
        m = pattern.search(name)
        if m is None:
            continue
        matches.append({
            'path': full_path, 'folder_name': name,
            'num_folds': int(m.group(1)), 'fold': int(m.group(2)),
        })

    matches.sort(key=lambda d: (d['fold'], d['path']))
    return matches


def find_all_kfold_run_dirs(experiments_root):
    """
    Discovers every kfold-tagged run folder anywhere under experiments_root,
    across ALL frameworks and ALL architecture folders -- nothing about
    which architecture to look in is hardcoded or passed in, since
    different kfold runs may legitimately live under different
    architecture folders (different hyperparameters -> different
    DEFAULT_ARCHITECTURE tag, or a manually-typed architecture name).

    Reuses find_kfold_run_dirs() per (framework, architecture) pair
    instead of re-implementing the matching logic separately.

    :return: list of dicts, each a find_kfold_run_dirs() entry plus
             'framework' and 'architecture' keys.
    """
    all_matches = []
    if not os.path.isdir(experiments_root):
        return all_matches

    for framework in sorted(os.listdir(experiments_root)):
        framework_dir = os.path.join(experiments_root, framework)
        if not os.path.isdir(framework_dir):
            continue
        for architecture in sorted(os.listdir(framework_dir)):
            architecture_dir = os.path.join(framework_dir, architecture)
            if not os.path.isdir(architecture_dir):
                continue
            runs = find_kfold_run_dirs(experiments_root, framework, architecture)
            for r in runs:
                r['framework'] = framework
                r['architecture'] = architecture
            all_matches.extend(runs)

    all_matches.sort(key=lambda d: (d['framework'], d['architecture'], d['fold'], d['path']))
    return all_matches

def interactive_pick_ensemble_folds(architecture_dir, name_filter=None):
    """
    Lists existing run folders under architecture_dir (optionally only
    those whose name contains name_filter, e.g. 'kfold') with a numeric
    index, and lets you pick MULTIPLE folds to ensemble -- instead of
    hardcoding fold_dirs by hand every time. Same numbered-list pattern
    as interactive_pick_balance_mode() / interactive_pick_clip_mode().

    Enter comma-separated indices ('0,1,2,3,4'), a range ('0-4'), or
    press Enter / type 'all' to select every listed folder (default).

    :return: list of full run_dir paths, in listed (oldest-first) order
    """
    existing = _list_existing_run_dirs(architecture_dir)
    if name_filter:
        existing = [d for d in existing if name_filter in os.path.basename(d)]
    if not existing:
        raise FileNotFoundError(
            f"No run folders found under {architecture_dir}"
            + (f" matching name_filter={name_filter!r}" if name_filter else ""))

    print(f"\n[ensemble] existing run folders under {architecture_dir}"
          + (f" (filtered: {name_filter!r} in name)" if name_filter else "") + ":")
    for i, d in enumerate(existing):
        print(f"  [{i}] {os.path.basename(d)}")

    while True:
        raw = input(
            "[ensemble] enter indices to include (comma-separated, e.g. "
            "'0,1,2,3,4'; a range like '0-4'; or 'all') [default: all]: "
        ).strip()

        if raw == '' or raw.lower() == 'all':
            selected = list(range(len(existing)))
        elif '-' in raw and ',' not in raw:
            try:
                lo, hi = raw.split('-')
                selected = list(range(int(lo), int(hi) + 1))
            except Exception:
                print("  ! invalid range, try again (e.g. '0-4').")
                continue
        else:
            try:
                selected = [int(x.strip()) for x in raw.split(',') if x.strip() != '']
            except ValueError:
                print("  ! invalid input -- enter numbers separated by commas, a range, or 'all'.")
                continue

        if not selected:
            print("  ! select at least one fold.")
            continue
        if any(i < 0 or i >= len(existing) for i in selected):
            print(f"  ! all indices must be in 0-{len(existing) - 1}.")
            continue

        chosen = [existing[i] for i in selected]
        print(f"[ensemble] selected {len(chosen)} run(s):")
        for d in chosen:
            print(f"    {os.path.basename(d)}")
        return chosen


def interactive_pick_kfold_aggregate(experiments_root):
    """
    Post-training (or standalone) interactive aggregator. Discovers EVERY
    kfold-tagged run folder anywhere under experiments_root -- no
    framework/architecture is passed in or hardcoded, see
    find_all_kfold_run_dirs() -- groups them by (framework, architecture),
    lets you pick which GROUP to aggregate, then within that group which
    specific fold run(s) to combine. Prints mean +/- std across
    train/val/test at both threshold=0.5 and the calibrated threshold.

    Reads only already-saved metrics_*.json files -- no retraining, no
    re-inference.

    Callable two ways:
      1. Right after a kfold run finishes (main script):
             if DATA_SPLIT_TYPE == 'kfold':
                 interactive_pick_kfold_aggregate(EXPERIMENTS_ROOT)
      2. Standalone, in a fresh notebook/session, once several folds
         (possibly under different architecture folders) already exist --
         only experiments_root is needed.
    """
    answer = input("\n[kfold-aggregate] Aggregate kfold runs (mean +/- std "
                    "across folds)? [y/N] ").strip().lower()
    if answer != 'y':
        return None

    print(f"[kfold-aggregate] scanning under {experiments_root} for "
          f"kfold-tagged run folders...")
    all_runs = find_all_kfold_run_dirs(experiments_root)
    if not all_runs:
        print(f"[kfold-aggregate] No kfold-tagged run folders found anywhere "
              f"under {experiments_root}.")
        return None

    groups = []
    for r in all_runs:
        key = (r['framework'], r['architecture'])
        if not groups or groups[-1][0] != key:
            groups.append((key, []))
        groups[-1][1].append(r)

    print(f"\n[kfold-aggregate] found {len(groups)} architecture group(s) "
          f"with kfold-tagged runs:")
    for i, ((framework, architecture), runs) in enumerate(groups):
        folds = sorted(r['fold'] for r in runs)
        print(f"  [{i}] {framework}/{architecture}  "
              f"({len(runs)} fold-run(s) found: {folds})")

    while True:
        raw = input(f"[kfold-aggregate] pick a group index [0-{len(groups)-1}]: ").strip()
        if raw.isdigit() and 0 <= int(raw) < len(groups):
            group_idx = int(raw)
            break
        print(f"  ! please enter a number 0-{len(groups)-1}.")

    (framework, architecture), runs = groups[group_idx]

    print(f"\n[kfold-aggregate] runs in {framework}/{architecture}:")
    for i, r in enumerate(runs):
        print(f"  [{i}] fold={r['fold']}/{r['num_folds']}  {r['folder_name']}")

    sel_raw = input("  Pick indices to combine, comma-separated "
                     "(e.g. 0,1,2,3,4) [default: all]: ").strip()
    indices = ([int(x.strip()) for x in sel_raw.split(',') if x.strip()]
               if sel_raw else list(range(len(runs))))

    bad = [i for i in indices if i < 0 or i >= len(runs)]
    assert not bad, f"index out of range: {bad} (valid range: 0..{len(runs)-1})"

    selected = [runs[i] for i in indices]
    selected_paths = [r['path'] for r in selected]
    fold_numbers = sorted(r['fold'] for r in selected)
    print(f"\n[kfold-aggregate] Combining {len(selected)} run(s) from "
          f"{framework}/{architecture}, folds={fold_numbers}")
    if len(set(fold_numbers)) != len(fold_numbers):
        print("[warning] the same fold number appears more than once in your "
              "selection -- make sure that's intentional (e.g. comparing two "
              "hyperparameter choices on the same fold), not an accidental duplicate.")

    results = {}
    for split in ('train', 'val', 'test'):
        for calibrated in (False, True):
            summary, n_used = aggregate_kfold_metrics(selected_paths, split, calibrated)
            print_kfold_summary_table(
                f"KFOLD AGGREGATE ({len(selected)} folds requested)",
                summary, n_used, len(selected), split, calibrated)
            results[(split, calibrated)] = summary
    return results

def _load_metrics_json(run_dir, split, calibrated=False):
    """Loads metrics_<split>[_calibrated].json. Returns None (with a
    warning) instead of raising, so one incomplete run doesn't crash the
    whole aggregation."""
    suffix = '_calibrated' if calibrated else ''
    path = os.path.join(run_dir, f'metrics_{split}{suffix}.json')
    if not os.path.isfile(path):
        print(f"[kfold-aggregate] WARNING: missing {path} -- skipped.")
        return None
    with open(path, 'r', encoding='utf-8') as fid:
        return json.load(fid)


_AGGREGATE_METRIC_KEYS = [
    'accuracy', 'majority_acc', 'precision', 'recall',
    'specificity', 'balanced_acc', 'f1',
    'roc_auc', 'pr_auc', 'nll', 'ece', 'brier_score',
]


def aggregate_kfold_metrics(run_dirs, split='test', calibrated=False):
    """
    Loads metrics_<split>[_calibrated].json from each run_dir, computes
    mean +/- sample std (ddof=1) across runs for every scalar metric.
    Runs with a missing file are skipped (not counted).

    :return: (summary_dict {metric: (mean, std)}, n_used)
    """
    per_run = [m for m in (_load_metrics_json(rd, split, calibrated) for rd in run_dirs)
               if m is not None]
    n_used = len(per_run)

    summary = {}
    for key in _AGGREGATE_METRIC_KEYS:
        values = [m[key] for m in per_run
                  if key in m and m[key] is not None
                  and not (isinstance(m[key], float) and np.isnan(m[key]))]
        if not values:
            summary[key] = (float('nan'), float('nan'))
            continue
        values = np.asarray(values, dtype=float)
        mean = float(values.mean())
        std = float(values.std(ddof=1)) if len(values) > 1 else 0.0
        summary[key] = (mean, std)
    return summary, n_used


def print_kfold_summary_table(title, summary, n_used, n_requested, split, calibrated):
    """Prints a mean +/- std table, always showing how many runs actually
    contributed vs. how many were requested (never hides a partial result)."""
    tag = f"{split}{' (calibrated)' if calibrated else ' (threshold=0.5)'}"
    print("\n" + "=" * 70)
    print(f"{title} -- {tag}")
    print(f"[note] aggregated over {n_used}/{n_requested} requested runs "
          f"(mean +/- sample std, ddof=1).")
    if n_used < n_requested:
        print(f"[warning] {n_requested - n_used} run(s) skipped (missing "
              f"metrics file) -- this is NOT a complete k-fold result.")
    print("=" * 70)
    print(f"{'metric':>16} {'mean':>10} {'std':>10}")
    for key, (mean, std) in summary.items():
        print(f"{key:>16} {mean:>10.4f} {std:>10.4f}")
    print("=" * 70)

def interactive_pick_log_mode():
    LOG_MODE_OPTIONS = [
        ('clean', 'phase explanations + meaningful metrics only (recommended)'),
        ('full',  'everything, including raw config dumps (original behavior)'),
    ]
    default_idx = 0
    print("\n[log_mode] choose console verbosity for this run:", flush=True)
    for i, (value, desc) in enumerate(LOG_MODE_OPTIONS):
        marker = "  <-- default" if i == default_idx else ""
        print(f"  [{i}] {value}  ({desc}){marker}", flush=True)
    while True:
        raw = input(
            f"[log_mode] enter a number from the list above "
            f"[default: {default_idx} -> '{LOG_MODE_OPTIONS[default_idx][0]}']: "
        ).strip()
        if raw == "":
            mode = LOG_MODE_OPTIONS[default_idx][0]
        elif raw.isdigit() and 0 <= int(raw) < len(LOG_MODE_OPTIONS):
            mode = LOG_MODE_OPTIONS[int(raw)][0]
        else:
            print(f"  ! please enter a number 0-{len(LOG_MODE_OPTIONS) - 1}.", flush=True)
            continue
        set_log_mode(mode)
        return mode

def interactive_pick_pose_min_height(default_idx=0):
    """Ask whether pose of small pedestrians (bbox height below a threshold) is zeroed out.

    :return: int min bbox height in pixels (0 = keep pose for every frame).
    """
    print("\n[pose_min_height] pose of small pedestrians:", flush=True)
    print("  Reason: below about 40 px the person is a few dozen pixels tall. YOLO then either finds", flush=True)
    print("  nobody (all-zero vector) or guesses a default upright skeleton, sometimes with high", flush=True)
    print("  confidence. Both cases carry almost no body-motion information, and the frame is", flush=True)
    print("  strongly tied to distance from the camera, which bbox already encodes.", flush=True)
    options = [
        ('keep pose for ALL frames (current behaviour, comparable with earlier runs)', 0),
        ('zero pose when bbox height < 40 px', 40),
        ('custom threshold', 'custom'),
    ]
    for i, (text, _) in enumerate(options):
        mark = "  <-- default" if i == default_idx else ""
        print(f"  [{i}] {text}{mark}", flush=True)
    while True:
        raw = input(f"[pose_min_height] 0/1/2 [default: {default_idx}]: ").strip()
        idx = default_idx if raw == '' else (int(raw) if raw.isdigit() else -1)
        if not (0 <= idx < len(options)):
            print("  ! enter 0, 1 or 2.", flush=True)
            continue
        value = options[idx][1]
        if value == 'custom':
            n_raw = input("  [pose_min_height] threshold in px (positive integer): ").strip()
            if not n_raw.isdigit() or int(n_raw) < 1:
                print("  ! must be a positive integer.", flush=True)
                continue
            value = int(n_raw)
        return value
# ------------------------------------------------------------------
# Phase narration messages -- one named constant per pipeline stage.
# Edit the wording HERE only; the training script just references the
# constant name, so it stays short and reviewable.
# ------------------------------------------------------------------
PHASE_BUILD_SEQUENCES = (
    "Building train/val/test sequences",
    "Loads or builds the (train, val, test) pedestrian tracks according "
    "to data_split_type -- cached to disk by content hash, so repeated "
    "runs with identical settings are instant."
)

PHASE_BALANCING = (
    "Applying balance strategy",
    "Controls whether the RAW class imbalance in train/val is kept "
    "as-is (relying on the loss function to compensate), fixed by "
    "discarding majority-class samples (undersampling), or fixed by "
    "generating synthetic minority-class copies (augmentation)."
)

PHASE_LOSS_FINALIZE = (
    "Finalizing the loss function",
    "For weighted_bce, pos_weight is computed HERE from the TRAIN "
    "split's real, final class counts (after any balancing above) -- "
    "never from val/test, and never a hardcoded guess."
)

PHASE_TRAINING = (
    "Training",
    "Runs model.fit() with early stopping and checkpointing on the "
    "chosen monitor metric. Per-epoch train/val/test metrics printed "
    "below use the SAME overlap as the training windows -- these "
    "differ from the final evaluation numbers below, which use "
    "overlap=1 unless an overlap=0.5 pass is requested."
)

PHASE_FULL_EVAL = (
    "Full per-split evaluation (train, val, test)",
    "Re-runs the BEST checkpoint over each split at overlap=1, saving "
    "predictions + full metrics to disk. This is the authoritative "
    "number for the run, not the per-epoch numbers printed during "
    "training."
)

PHASE_CALIBRATION = (
    "Threshold calibration",
    "Sweeps decision thresholds 0.05-0.95 and picks the one that "
    "maximizes F1 -- using VAL labels ONLY, never test -- since "
    "picking a threshold on test would leak test information into "
    "the reported numbers."
)

PHASE_RECOMPUTE_CALIBRATED = (
    "Recomputing all splits at the calibrated threshold",
    "Applies the val-selected threshold to predictions already saved "
    "above -- no re-inference, just re-thresholding the same "
    "probabilities, so this step is fast."
)


def print_phase(phase_tuple):
    """Call with one of the PHASE_* constants above, e.g. print_phase(PHASE_TRAINING)."""
    title, explanation = phase_tuple
    phase(title, explanation)



def format_lr_tag(lr):
    """Formats a learning rate as a short tag for folder names.
    1e-4 -> '1e-4', 1e-5 -> '1e-5', 5e-4 -> '5e-4'."""
    import math
    exponent = int(math.floor(math.log10(abs(lr))))
    mantissa = lr / (10 ** exponent)
    mantissa = int(round(mantissa)) if abs(mantissa - round(mantissa)) < 1e-9 else round(mantissa, 2)
    return f"{mantissa}e{exponent}"


# ------------------------------------------------------------------
# Small private helpers (run naming / dir listing)
# ------------------------------------------------------------------
def _is_valid_name(name):
    """Rejects empty names and names containing filesystem path separators
    or other characters that are invalid in a folder name on Windows."""
    return bool(name) and not any(c in name for c in r'\/:*?"<>|')


def _list_existing_run_dirs(architecture_dir):
    """Returns existing run folders under architecture_dir, oldest first.
    Empty list if the architecture folder doesn't exist yet (first run)."""
    if not os.path.isdir(architecture_dir):
        return []
    candidates = [d for d in glob.glob(os.path.join(architecture_dir, '*'))
                 if os.path.isdir(d)]
    return sorted(candidates, key=os.path.getctime)


# ------------------------------------------------------------------
# Data split selection (interactive) -- verified against
# aras62/PIE/utilities/pie_data.py, see interactive_pick_data_split()
# docstring for details on each option.
# ------------------------------------------------------------------
def interactive_pick_data_split():
    """
    Chooses data_opts['data_split_type'] (+ its sub-params) interactively,
    same numbered-list pattern as interactive_pick_balance_mode() /
    interactive_pick_monitor_metric(). Verified directly against
    aras62/PIE/utilities/pie_data.py -- nothing invented here.

    Three options pie_data.py actually supports:

      'default' -- PIE._get_image_set_ids(): FIXED split by video SET
          (hardcoded in pie_data.py, cannot be changed via params):
              train = ['set01', 'set02', 'set04']
              val   = ['set05', 'set06']
              test  = ['set03']
          This is what aras62/PIEPredict/train_test.py uses. It is NOT
          the split described in the ICCV 2019 paper text (which reports
          a random 50/40/10 pedestrian-level split on ~1842 samples) --
          it's the split the released CODE uses instead.

      'random' -- PIE._get_random_pedestrian_ids(): pools all 6 sets,
          splits by PEDESTRIAN ID via sklearn.train_test_split. This is
          the protocol matching the PAPER TEXT's stated 50/40/10 split.
          Default ratios [0.5, 0.4, 0.1] = train/test/val (NOTE: PIE's
          own ratio list order is [train, test, val], not [train, val,
          test] -- easy to misread, so this function labels it clearly
          when prompting). Cached to
          <PIE_PATH>/data_cache/random_samples.pkl on first run and
          REUSED on every later run with the same ratios unless you pass
          regen_data=True -- so once you generate it, the identical split
          is reproducible run to run (good for a fair before/after
          comparison across experiments).

      'kfold' -- PIE._get_kfold_pedestrian_ids(): sklearn KFold on
          pedestrian ids. PIE ONLY SUPPORTS 'train'/'test' for this mode
          (see the assert in _get_kfold_pedestrian_ids) -- calling it with
          image_set='val' raises immediately. This function returns a
          flag ('needs_manual_val': True) so the caller knows to carve a
          val split OUT of the train fold itself, rather than asking PIE
          for a 'val' split under kfold (which would crash).

    :return: (data_split_type: str, split_opts: dict, needs_manual_val: bool)
        split_opts is meant to be merged straight into data_opts, e.g.:
            data_opts.update(split_opts)
            data_opts['data_split_type'] = data_split_type
    """
    SPLIT_OPTIONS = [
        ('default',
         "fixed video-SET split: train=[set01,02,04] val=[set05,06] test=[set03] "
         "-- matches aras62/PIEPredict/train_test.py CODE (not the paper's stated "
         "random 50/40/10 text)"),
        ('random',
         "random PEDESTRIAN-id split, ratios you choose -- matches the paper "
         "TEXT's described 50/40/10 protocol"),
        ('kfold',
         "k-fold pedestrian-id split -- PIE only gives train/test per fold, "
         "val must be carved out of train manually (handled automatically below)"),
    ]
    default_idx = 0

    print("\n[data_split_type] existing split strategies (verified against pie_data.py):", flush=True)
    for i, (value, desc) in enumerate(SPLIT_OPTIONS):
        marker = "  <-- default" if i == default_idx else ""
        print(f"  [{i}] {value}  ({desc}){marker}", flush=True)

    while True:
        raw = input(
            f"[data_split_type] enter a number from the list above "
            f"[default: {default_idx} -> '{SPLIT_OPTIONS[default_idx][0]}']: "
        ).strip()
        if raw == "":
            idx = default_idx
        elif raw.isdigit() and 0 <= int(raw) < len(SPLIT_OPTIONS):
            idx = int(raw)
        else:
            print(f"  ! please enter a number 0-{len(SPLIT_OPTIONS) - 1}.", flush=True)
            continue
        break

    split_type = SPLIT_OPTIONS[idx][0]

    if split_type == 'default':
        return 'default', {}, False

    if split_type == 'random':
        print("\n[random_params] PIE's internal ratio ORDER is "
              "[train, test, val] -- not [train, val, test]. "
              "Paper text default: train=0.5 test=0.4 val=0.1.", flush=True)
        raw_ratios = input(
            "  enter three ratios as 'train,test,val' summing to 1.0 "
            "[default: 0.5,0.4,0.1]: "
        ).strip()
        if raw_ratios == "":
            ratios = [0.5, 0.4, 0.1]
        else:
            try:
                ratios = [float(x) for x in raw_ratios.split(',')]
                assert len(ratios) == 3
                assert abs(sum(ratios) - 1.0) < 1e-6
            except Exception:
                print("  ! invalid input, falling back to default 0.5,0.4,0.1")
                ratios = [0.5, 0.4, 0.1]

        regen_raw = input(
            "  regenerate the random split even if a cached one exists at "
            "data_cache/random_samples.pkl? [y/N]: "
        ).strip().lower()
        regen_data = regen_raw == 'y'

        split_opts = {
            'random_params': {
                'ratios': ratios,
                'val_data': True,
                'regen_data': regen_data,
            }
        }
        print(f"[data_split_type] random split -> ratios(train,test,val)={ratios} "
              f"regen_data={regen_data}", flush=True)
        return 'random', split_opts, False

    # kfold
    nf_raw = input("  [kfold] num_folds [default: 5]: ").strip()
    num_folds = int(nf_raw) if nf_raw else 5
    f_raw = input(f"  [kfold] which fold to use, 1..{num_folds} [default: 1]: ").strip()
    fold = int(f_raw) if f_raw else 1
    assert 1 <= fold <= num_folds, f"fold must be in 1..{num_folds}"

    val_frac_raw = input(
        "  [kfold] fraction of the TRAIN fold to carve off as val "
        "(PIE gives no val for kfold, so this is done manually) "
        "[default: 0.15]: "
    ).strip()
    val_fraction = float(val_frac_raw) if val_frac_raw else 0.15

    split_opts = {
        'kfold_params': {'num_folds': num_folds, 'fold': fold},
        '_manual_val_fraction': val_fraction,  # consumed by build_split_sequences(), not by PIE itself
    }
    print(f"[data_split_type] kfold split -> num_folds={num_folds} fold={fold} "
          f"manual_val_fraction={val_fraction}", flush=True)
    return 'kfold', split_opts, True


def build_split_sequences(imdb, data_opts, carve_seed=42):
    split_type = data_opts['data_split_type']

    if split_type != 'kfold':
        print("Building train/val sequences...")
        beh_seq_train = imdb.generate_data_trajectory_sequence('train', **data_opts)
        beh_seq_val   = imdb.generate_data_trajectory_sequence('val',   **data_opts)
        print("Building test sequence...")
        beh_seq_test  = imdb.generate_data_trajectory_sequence('test',  **data_opts)
        return beh_seq_train, beh_seq_val, beh_seq_test

    val_fraction = data_opts.pop('_manual_val_fraction', 0.15)
    print("Building train sequence (kfold)...")
    beh_seq_train_full = imdb.generate_data_trajectory_sequence('train', **data_opts)
    print("Building test sequence (kfold)...")
    beh_seq_test        = imdb.generate_data_trajectory_sequence('test',  **data_opts)

    beh_seq_train, beh_seq_val = _carve_validation_split(
        beh_seq_train_full, val_fraction=val_fraction, seed=carve_seed)
    return beh_seq_train, beh_seq_val, beh_seq_test

def _ask_seed(label, default):
    while True:
        raw = input(f"[seed] {label} (non-negative int) [default: {default}]: ").strip()
        if raw == "":
            return int(default)
        if raw.isdigit():
            return int(raw)
        print("  ! enter a non-negative integer.")


def interactive_pick_seeds(split_type, balance_mode, train_default,
                           data_default=42, split_default=42):
    print("\n[seed] independent seeds:", flush=True)
    print("  train  : weight init, dropout masks", flush=True)
    print("  shuffle: epoch order of training windows (Enter = same as train seed)", flush=True)
    print("  data   : undersampling / augmentation draws", flush=True)
    if balance_mode == 'none':
        print("           balance_mode=none has no random draw: data seed has no effect", flush=True)
    train_seed = _ask_seed("train seed", train_default)
    shuffle_seed = _ask_seed("shuffle seed", train_seed)
    data_seed = _ask_seed("data seed", data_default)
    split_seed = split_default
    if split_type in ('random', 'kfold'):
        print("  split  : random/kfold split file, kfold val carve", flush=True)
        split_seed = _ask_seed("split seed", split_default)
    else:
        print("  split  : not used (default split is fixed by video sets)", flush=True)
    return train_seed, shuffle_seed, data_seed, split_seed


def ensure_split_seed(imdb, split_type, data_opts, split_seed):
    """random/kfold split files are cached without a seed in their name.
    If the cached file was made with another split seed it is deleted AND rebuilt
    immediately, so the sequence cache (keyed by the file hash) can never see a
    missing file. A file without a tag is assumed to be seed 42."""
    imdb._RANDOM_SEED = split_seed
    if split_type == 'random':
        split_file = os.path.join(imdb.cache_path, 'random_samples.pkl')
    elif split_type == 'kfold':
        n = data_opts['kfold_params']['num_folds']
        split_file = os.path.join(imdb.cache_path, f'{n}_fold_samples.pkl')
    else:
        return
    tag_file = split_file + '.seed.json'
    stored = 42
    if os.path.isfile(tag_file):
        with open(tag_file, encoding='utf-8') as fid:
            stored = json.load(fid)['split_seed']
    if os.path.isfile(split_file) and stored != split_seed:
        print(f"[split] cached {split_type} split has split_seed={stored}; "
              f"rebuilding with split_seed={split_seed}")
        os.remove(split_file)
    if not os.path.isfile(split_file):
        if split_type == 'random':
            imdb._get_random_pedestrian_ids('train', **data_opts['random_params'])
        else:
            imdb._get_kfold_pedestrian_ids('train', **data_opts['kfold_params'])
    with open(tag_file, 'w', encoding='utf-8') as fid:
        json.dump({'split_seed': split_seed}, fid)

def _carve_validation_split(beh_seq, val_fraction=0.15, seed=42):
    """
    Index-splits every list-valued key in beh_seq (each key is a list
    aligned by TRACK index -- one entry per pedestrian track, since
    generate_data_trajectory_sequence() returns whole tracks, not yet
    windowed) into a (1 - val_fraction) train part and val_fraction val
    part. Used only for the kfold path, where PIE provides no val split
    of its own.
    """
    n = len(beh_seq['image'])
    rng = np.random.RandomState(seed)
    idx = rng.permutation(n)
    n_val = max(1, int(round(n * val_fraction)))
    val_idx = set(idx[:n_val].tolist())

    train_seq, val_seq = {}, {}
    for k, v in beh_seq.items():
        if isinstance(v, list) and len(v) == n:
            train_seq[k] = [v[i] for i in range(n) if i not in val_idx]
            val_seq[k]   = [v[i] for i in range(n) if i in val_idx]
        else:
            train_seq[k] = v
            val_seq[k] = v
    print(f"[kfold->manual val] carved {len(val_seq['image'])} / {n} tracks "
          f"into val (train left with {len(train_seq['image'])}).")
    return train_seq, val_seq


# ------------------------------------------------------------------
# Interactive run naming helpers
# ------------------------------------------------------------------
def interactive_pick_architecture(experiments_root, framework, default_architecture):
    """
    Lists existing architecture folders under experiments_root/framework
    with a numeric index next to each one, so you can pick by number
    instead of typing the full name. Pressing Enter keeps
    default_architecture (derived from the hyperparameters above, not a
    hardcoded literal). Typing a name not in the list creates/uses that
    new architecture name (unchanged old behavior, still supported).
    """
    framework_dir = os.path.join(experiments_root, framework)
    existing = []
    if os.path.isdir(framework_dir):
        existing = sorted(
            d for d in os.listdir(framework_dir)
            if os.path.isdir(os.path.join(framework_dir, d))
        )

    print(f"\n[architecture] existing architecture folders under {framework_dir}:")
    if existing:
        for i, a in enumerate(existing):
            marker = "  <-- default (matches current hyperparameters)" if a == default_architecture else ""
            print(f"  [{i}] {a}{marker}")
    else:
        print("  (none yet)")

    while True:
        raw = input(
            f"[architecture] enter a number from the list above, "
            f"or type a new architecture name "
            f"[default: '{default_architecture}']: "
        ).strip()

        if raw == "":
            return default_architecture

        # Numeric input -> pick from the existing list by index.
        if raw.isdigit():
            idx = int(raw)
            if 0 <= idx < len(existing):
                return existing[idx]
            print(f"  ! out of range, pick 0-{len(existing) - 1} or type a new name.")
            continue

        # Otherwise treat it as a literal (possibly new) architecture name.
        if _is_valid_name(raw):
            return raw
        print("  ! invalid characters in name, try again.")


def interactive_pick_new_run_name(architecture_dir, hyperparam_tag):
    """
    Lists existing run folders under architecture_dir purely for visibility.
    The final run name is ALWAYS built around hyperparam_tag (derived from
    the actual hyperparameters used in this run), so the folder name can
    never silently disagree with the model that was actually trained.

    - Enter (no input)  -> run name == hyperparam_tag
    - typed prefix 'foo' -> run name == f"{foo}_{hyperparam_tag}"
      (the prefix is PREPENDED, never a replacement, so the hyperparameter
      tag is never lost).
    """
    existing = _list_existing_run_dirs(architecture_dir)
    print(f"\n[run_name] existing run folders under:\n  {architecture_dir}")
    if existing:
        for i, d in enumerate(existing):
            print(f"  [{i}] {os.path.basename(d)}")
    else:
        print("  (none yet)")

    while True:
        raw = input(
            f"[run_name] enter an OPTIONAL prefix for this NEW run "
            f"(prepended to the auto hyperparameter tag "
            f"'{hyperparam_tag}') "
            f"[default: no prefix -> '{hyperparam_tag}']: "
        ).strip()

        name = hyperparam_tag if raw == "" else f"{raw}_{hyperparam_tag}"

        if _is_valid_name(name):
            return name
        print("  ! invalid characters in name, try again.")


def interactive_pick_balance_mode():
    """
    Lists balancing strategies with a numeric index, same interaction
    pattern as interactive_pick_architecture()/interactive_pick_new_run_name()
    -- a list of (value, label) pairs enumerated for display, so
    adding another strategy later only means appending to
    BALANCE_MODE_OPTIONS, not editing branching logic.

    'none' skips both undersampling and augmentation entirely -- train/val
    keep the raw, naturally imbalanced class distribution. This is the
    right choice when the loss function itself already compensates for
    imbalance (weighted_bce, focal_loss), since stacking data-level
    balancing on TOP of loss-level weighting double-compensates and can
    distort the effective class ratio the model actually trains against.
    """
    BALANCE_MODE_OPTIONS = [
                            ('augmentation',
                            'custom method -- geometric + photometric + temporal (shift/speed/occlusion) + micro-jitter'),
                            ('undersample_base_article',
                            'PIEPredict-style undersampling (not verified identical to the reference code)'),
                            ('none',
                            'no balancing -- raw imbalanced train/val (use with weighted_bce/focal_loss)'),
                            ]
    default_idx = 0  # index into BALANCE_MODE_OPTIONS used when Enter is pressed

    print("\n[balance_mode] existing balancing strategies:", flush=True)
    for i, (value, desc) in enumerate(BALANCE_MODE_OPTIONS):
        marker = "  <-- default" if i == default_idx else ""
        print(f"  [{i}] {value}  ({desc}){marker}", flush=True)

    while True:
        raw = input(
            f"[balance_mode] enter a number from the list above "
            f"[default: {default_idx} -> '{BALANCE_MODE_OPTIONS[default_idx][0]}']: "
        ).strip()

        if raw == "":
            return BALANCE_MODE_OPTIONS[default_idx][0]

        if raw.isdigit():
            idx = int(raw)
            if 0 <= idx < len(BALANCE_MODE_OPTIONS):
                return BALANCE_MODE_OPTIONS[idx][0]
            print(f"  ! out of range, pick 0-{len(BALANCE_MODE_OPTIONS) - 1}.", flush=True)
            continue

        print("  ! please enter a number (not text) from the list above.", flush=True)

def interactive_pick_val_augment_mode():
    """
    Only asked when BALANCE_MODE == 'augmentation'. Controls how val gets
    balanced in that mode:
      - 'augment_val': old behavior -- val also gets synthetic
        geometric + photometric + temporal (shift/speed/occlusion) + micro-jitter'.
      - 'undersample_val': val is balanced via real-sample undersampling
        only (matches the reference paper's train_test.py) -- no
        synthetic data ever enters val.
    """
    VAL_AUGMENT_MODE_OPTIONS = [
                                ('undersample_val',
                                'train augmented, val undersampled (real samples only) -- matches reference paper'),
                                ('augment_val',
                                'train AND val both get synthetic augmented copies (old behavior)'),
                                ('natural_val',
                                'val left completely untouched (raw, natural imbalance) -- matches test distribution'),
                            ]
    default_idx = 0

    print("\n[val_augment_mode] when BALANCE_MODE='augmentation', how should val be balanced?", flush=True)
    for i, (value, desc) in enumerate(VAL_AUGMENT_MODE_OPTIONS):
        marker = "  <-- default" if i == default_idx else ""
        print(f"  [{i}] {value}  ({desc}){marker}", flush=True)

    while True:
        raw = input(
            f"[val_augment_mode] enter a number from the list above "
            f"[default: {default_idx} -> '{VAL_AUGMENT_MODE_OPTIONS[default_idx][0]}']: "
        ).strip()

        if raw == "":
            return VAL_AUGMENT_MODE_OPTIONS[default_idx][0]

        if raw.isdigit():
            idx = int(raw)
            if 0 <= idx < len(VAL_AUGMENT_MODE_OPTIONS):
                return VAL_AUGMENT_MODE_OPTIONS[idx][0]
            print(f"  ! out of range, pick 0-{len(VAL_AUGMENT_MODE_OPTIONS) - 1}.", flush=True)
            continue

        print("  ! please enter a number (not text) from the list above.", flush=True)


def interactive_pick_monitor_metric():
    """
    Chooses what EarlyStopping/ModelCheckpoint/ReduceLROnPlateau monitor
    during training. 'val_auc' is computed via sklearn's roc_auc_score
    inside EpochMetricsTable.on_epoch_end() (pie_intent.py) and injected
    into Keras' logs dict every epoch, so it is always available
    regardless of which option is chosen here. Same numbered-list
    interaction pattern as interactive_pick_balance_mode().
    """
    
    MONITOR_OPTIONS = [
        ('val_nll',  'min', 'validation NLL, data term only (no L2)'),
        ('val_auc',  'max', 'validation ROC-AUC'),
        ('val_loss', 'min', 'validation loss incl. L2 (not a generalization metric)'),
    ]
    default_idx = 0

    print("\n[monitor_metric] choose what EarlyStopping/Checkpoint/Plateau monitor:", flush=True)
    for i, (metric, mode, desc) in enumerate(MONITOR_OPTIONS):
        marker = "  <-- default" if i == default_idx else ""
        print(f"  [{i}] {metric} ({mode})  -- {desc}{marker}", flush=True)

    while True:
        raw = input(
            f"[monitor_metric] enter a number from the list above "
            f"[default: {default_idx} -> '{MONITOR_OPTIONS[default_idx][0]}']: "
        ).strip()

        if raw == "":
            metric, mode, _ = MONITOR_OPTIONS[default_idx]
            return metric, mode

        if raw.isdigit():
            idx = int(raw)
            if 0 <= idx < len(MONITOR_OPTIONS):
                metric, mode, _ = MONITOR_OPTIONS[idx]
                return metric, mode
            print(f"  ! out of range, pick 0-{len(MONITOR_OPTIONS) - 1}.", flush=True)
            continue

        print("  ! please enter a number (not text) from the list above.", flush=True)

def interactive_pick_early_stop_patience():
    """
    Chooses how many epochs without improvement EarlyStopping tolerates.
    With lr=2e-6 and a noisy val metric (only ~62 negative val tracks),
    a short patience stops on noise; a long one is safer because
    ModelCheckpoint(save_best_only=True) still keeps the best epoch.
    Same numbered-list pattern as interactive_pick_balance_mode().
    """
    PATIENCE_OPTIONS = [
        (30, 'long patience (recommended: val metric is noisy)'),
        (50, 'very long patience (slow, safest against early noise)'),
        (10, 'short patience (old default, may stop on noise)'),
    ]
    default_idx = 0

    print("\n[early_stop_patience] choose how many epochs without improvement to wait:", flush=True)
    for i, (p, desc) in enumerate(PATIENCE_OPTIONS):
        marker = "  <-- default" if i == default_idx else ""
        print(f"  [{i}] patience={p}  -- {desc}{marker}", flush=True)

    while True:
        raw = input(
            f"[early_stop_patience] enter a number from the list above "
            f"[default: {default_idx} -> {PATIENCE_OPTIONS[default_idx][0]}]: "
        ).strip()

        if raw == "":
            return PATIENCE_OPTIONS[default_idx][0]

        if raw.isdigit():
            idx = int(raw)
            if 0 <= idx < len(PATIENCE_OPTIONS):
                return PATIENCE_OPTIONS[idx][0]
            print(f"  ! out of range, pick 0-{len(PATIENCE_OPTIONS) - 1}.", flush=True)
            continue

        print("  ! please enter a number (not text) from the list above.", flush=True)

def _ask_float(prompt, default, lo=0.0, hi=None):
    while True:
        raw = input(f"{prompt} [default: {default}]: ").strip()
        if raw == "":
            return float(default)
        try:
            value = float(raw)
        except ValueError:
            print("  ! enter a number.", flush=True)
            continue
        if value < lo or (hi is not None and value > hi):
            print(f"  ! must be in [{lo}, {hi if hi is not None else 'inf'}].", flush=True)
            continue
        return value


def _describe_term(name, what, target, suggested, risk):
    print(f"\n  --- {name} ---", flush=True)
    print(f"  what it does : {what}", flush=True)
    print(f"  targets      : {target}", flush=True)
    print(f"  suggested    : {suggested}", flush=True)
    print(f"  risk         : {risk}", flush=True)


def interactive_pick_composite_loss(balance_mode=None):
    print("\n[composite_loss] loss = CE-term + lam_rank * rank-term + beta_conf * confidence-term", flush=True)
    print("  All terms off (gamma=0, eps=0, pw=1, lam=0, beta=0) equals plain BCE.", flush=True)
    print("  Change ONE term at a time and select by val_auc, never by val_loss.", flush=True)

    _describe_term(
        "gamma (focal focusing)",
        "multiplies each sample's loss by (1 - p_t)^gamma.",
        "easy samples dominating the gradient.",
        "0 (off) first. If used, 0.5 to 1.0.",
        "large values slow learning.")
    gamma = _ask_float("  gamma", 0.0, lo=0.0, hi=5.0)

    if balance_mode in ('augmentation', 'undersample_base_article'):
        pw_hint = "1.0. Train is already ~50/50 after balancing."
    else:
        pw_hint = "1.0 if balanced, else about neg_count/pos_count."
    _describe_term(
        "pos_weight (class weight)",
        "multiplies the loss of label-1 samples.",
        "class imbalance inside the loss.",
        pw_hint,
        "shifts the threshold, rarely improves AUC.")
    pos_weight = _ask_float("  pos_weight", 1.0, lo=0.01, hi=50.0)

    _describe_term(
        "eps_smooth (label smoothing)",
        "replaces targets 0/1 by eps/2 and 1-eps/2.",
        "over-confidence and noisy labels.",
        "0.05 to 0.1.",
        "above ~0.2 distorts NLL/ECE.")
    eps_smooth = _ask_float("  eps_smooth", 0.0, lo=0.0, hi=0.5)

    _describe_term(
        "beta_conf (confidence penalty)",
        "adds beta * (-entropy of the prediction).",
        "memorizing train.",
        "0.05 to 0.1.",
        "too large pulls outputs toward 0.5.")
    beta_conf = _ask_float("  beta_conf", 0.0, lo=0.0, hi=1.0)

    _describe_term(
        "lam_rank (pairwise ranking)",
        "for every (positive, negative) pair adds softplus(-(z_pos - z_neg)).",
        "AUC directly.",
        "0.1 to 0.3.",
        "alone speeds up memorizing; above ~0.5 ruins calibration.")
    lam_rank = _ask_float("  lam_rank", 0.0, lo=0.0, hi=5.0)

    rank_delta = 0.5
    if lam_rank > 0:
        _describe_term(
            "rank_delta",
            "a pair counts only if label_i - label_j > rank_delta.",
            "which pairs are compared.",
            "0.5 for binary labels.",
            "only matters with soft targets.")
        rank_delta = _ask_float("  rank_delta", 0.5, lo=0.0, hi=0.99)

    fn = composite_intent_loss(gamma=gamma, pos_weight=pos_weight, lam_rank=lam_rank,
                               rank_delta=rank_delta, beta_conf=beta_conf, eps_smooth=eps_smooth)
    print(f"[composite_loss] built: {fn.__name__}", flush=True)
    return fn.__name__, fn

def interactive_pick_loss_choice(balance_mode=None):
    """
    Chooses the loss FAMILY. For 'weighted_bce', pos_weight is NOT asked
    here -- it is impossible to know the correct value at this point in
    the script, since it depends on the TRAIN split's actual class counts
    AFTER balancing/augmentation (if any) has been applied. Asking for it
    here risks a stale/guessed value and possible double-compensation
    with data-level balancing. The caller must resolve it later via
    train_helpers.compute_pos_weight_from_train(beh_seq_train) once
    beh_seq_train is final, then build the actual loss closure with
    weighted_binary_crossentropy(pos_weight=...).

    Returns one of:
      ('binary_crossentropy', 'binary_crossentropy')          -- ready to use
      (name, closure)                                          -- focal_loss, ready to use
      ('weighted_bce', None)                                   -- resolve later
    """
    print("\n[loss_function] choose the training loss function:", flush=True)
    print("  [0] binary_crossentropy  (standard BCE loss)  <-- default", flush=True)
    print("  [1] focal_loss           (focal loss for class imbalance)", flush=True)
    print("  [2] weighted_bce         (pos_weight computed AUTOMATICALLY "
          "from the train split's real class counts, after balancing/"
          "augmentation is applied)", flush=True)
    print("  [3] composite            (CE + optional focal / smoothing / confidence / ranking)", flush=True)

    print("  [4] weighted_bce + focal  (weighted BCE + focal; pos_weight automatic or custom)", flush=True)

    while True:
        raw = input("[loss_function] enter a number from the list above [default: 0]: ").strip()

        if raw == "" or raw == "0":
            return "binary_crossentropy", "binary_crossentropy"

        if raw == "1":
            gamma_raw = input("  [focal_loss] gamma (focusing param) [default: 1.0]: ").strip()
            alpha_raw = input("  [focal_loss] alpha (positive-class weight) [default: 0.25]: ").strip()
            gamma = float(gamma_raw) if gamma_raw else 1.0
            alpha = float(alpha_raw) if alpha_raw else 0.25
            name = f"focal_loss_g{gamma}_a{alpha}"
            return name, binary_focal_loss(gamma=gamma, alpha=alpha)

        if raw == "2":
            return "weighted_bce", None  # resolved later, once train data is final
        if raw == "3":
            return interactive_pick_composite_loss(balance_mode=balance_mode)
       
        if raw == "4":
            g_raw = input("  [bce_plus_focal] gamma [default: 2.0]: ").strip()
            w_raw = input("  [bce_plus_focal] focal_weight [default: 1.0]: ").strip()
            gamma = float(g_raw) if g_raw else 2.0
            weight = float(w_raw) if w_raw else 1.0

            print("  [bce_plus_focal] positive-class weight (pos_weight):")
            print("    [0] automatic  (same as weighted_bce: neg/pos on final train split)  <-- default")
            print("    [1] custom     (enter a number; use 1.0 for already-balanced data)")
            pw_choice = input("    choice [0/1] [default: 0]: ").strip()

            if pw_choice in ("", "0"):
                # resolve later, like weighted_bce
                name = f"wbce_focal_g{gamma}_w{weight}_auto"
                # return a special marker so the pipeline can inject pos_weight later
                return name, ("wbce_focal_auto", gamma, weight)
            else:
                pw_raw = input("    custom pos_weight [default: 1.0]: ").strip()
                pos_weight = float(pw_raw) if pw_raw else 1.0
                fn = bce_plus_focal_loss(gamma=gamma, focal_weight=weight, pos_weight=pos_weight)
                return fn.__name__, fn




def compute_pos_weight_from_train(beh_seq_train):
    """
    Computes pos_weight = neg_count / pos_count from the TRAIN split's
    actual class counts, AFTER any balancing/augmentation has already
    been applied to beh_seq_train (so this reflects exactly what the
    model will actually be trained on -- never val/test, and never the
    pre-balancing raw counts).

    pos_weight=1.0 (the previous hardcoded default) is mathematically a
    no-op in weighted_binary_crossentropy -- it does not compensate for
    any imbalance at all. This function exists so that never happens by
    accident again.
    """
    pos = sum(1 for lbl in beh_seq_train['intention_binary'] if lbl[0][0] == 1)
    neg = len(beh_seq_train['intention_binary']) - pos
    if pos == 0:
        raise ValueError("compute_pos_weight_from_train: train split has zero "
                          "positive samples -- cannot compute pos_weight.")
    pos_weight = neg / pos
    print(f"[loss] pos_weight computed from TRAIN split ONLY: "
          f"pos={pos} neg={neg} -> pos_weight={pos_weight:.4f}")
    return pos_weight

def undo_pos_weight(p, pos_weight):
    """Maps probabilities of a model trained with weighted BCE (positive term multiplied
    by pos_weight) back to the natural class prior. The map is monotonic, so AUC is unchanged."""
    p = np.asarray(p, dtype=float)
    return p / (p + pos_weight * (1.0 - p))


def recompute_split_metrics_prior_corrected(saved_files_path, paths, split_name, pos_weight):
    """Same saved predictions, probabilities mapped back to the natural prior, threshold 0.5.
    No re-inference. Saved as metrics_<split>_priorcorrected.json."""
    y_prob, y_true = load_ped_intents_pkl(saved_files_path, split_name)
    corrected = undo_pos_weight(y_prob, pos_weight)
    out_path = paths['metrics_path'].replace('.json', f'_{split_name}_priorcorrected.json')
    metrics = compute_full_metrics(y_true, corrected, save_path=out_path, threshold=0.5)
    print(f"[{split_name}] PRIOR-CORRECTED metrics (pos_weight={pos_weight:.4f}) saved to: {out_path}")
    for k, v in metrics.items():
        print(f"  {k}: {v}")
    return metrics

def recompute_split_metrics_custom(saved_files_path, paths, split_name,
                                   threshold, space, pos_weight, tag):
    """Re-thresholds saved predictions (no re-inference).
    space='raw'       : threshold on the model output.
    space='corrected' : undo the pos_weight mapping first (requires pos_weight)."""
    y_prob, y_true = load_ped_intents_pkl(saved_files_path, split_name)
    y_prob = np.asarray(y_prob, dtype=float)
    if space == 'corrected':
        if pos_weight is None:
            raise ValueError("threshold_space='corrected' requires loss=weighted_bce")
        y_prob = undo_pos_weight(y_prob, pos_weight)
    elif space != 'raw':
        raise ValueError(f"unknown threshold_space: {space!r}")
    out_path = paths['metrics_path'].replace('.json', f'_{split_name}_{tag}.json')
    metrics = compute_full_metrics(y_true, y_prob, save_path=out_path, threshold=threshold)
    print(f"[{split_name}] CUSTOM metrics (space={space}, threshold={threshold}) -> {out_path}")
    return metrics

# ------------------------------------------------------------------
# Console logging helper
# ------------------------------------------------------------------
class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for s in self.streams:
            s.write(data)

    def flush(self):
        for s in self.streams:
            s.flush()


# ------------------------------------------------------------------
# Metrics helpers
# ------------------------------------------------------------------
def compute_full_metrics(y_true, y_prob, save_path=None, threshold=0.5):
    """
    :param threshold: decision threshold used to convert raw probabilities
        into binary labels. Defaults to 0.5 (original behavior, unchanged).
        Whenever a calibrated threshold is available (e.g. loaded from
        calibration.json), pass it here so all metrics are computed at
        that threshold instead of the fixed 0.5 default.
    """
    from sklearn.metrics import (
        accuracy_score, precision_score, recall_score, f1_score,
        roc_auc_score, average_precision_score, log_loss, confusion_matrix,
    )

    y_true = np.asarray(y_true).astype(int).ravel()
    y_prob = np.asarray(y_prob).astype(float).ravel()

    y_pred = (y_prob >= threshold).astype(int)

    n = len(y_true)
    positive_rate_gt = float(y_true.mean())
    majority_acc = max(positive_rate_gt, 1 - positive_rate_gt)

    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)

    if len(np.unique(y_true)) > 1:
        roc_auc = roc_auc_score(y_true, y_prob)
        pr_auc = average_precision_score(y_true, y_prob)
    else:
        roc_auc = float('nan')
        pr_auc = float('nan')

    eps = 1e-7
    y_prob_clipped = np.clip(y_prob, eps, 1 - eps)
    nll = log_loss(y_true, y_prob_clipped, labels=[0, 1])

    def expected_calibration_error(y_true, y_prob, n_bins=15):
        bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
        ece = 0.0
        for i in range(n_bins):
            lo, hi = bin_edges[i], bin_edges[i + 1]
            mask = (y_prob >= lo) & (y_prob <= hi) if i == n_bins - 1 else (y_prob >= lo) & (y_prob < hi)
            if mask.sum() == 0:
                continue
            bin_conf = y_prob[mask].mean()
            bin_acc = y_true[mask].mean()
            ece += (mask.sum() / len(y_prob)) * abs(bin_conf - bin_acc)
        return float(ece)

    ece = expected_calibration_error(y_true, y_prob)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    specificity = float(tn / (tn + fp)) if (tn + fp) else 0.0
    balanced_acc = 0.5 * (float(recall) + specificity)
    precision_0 = float(tn / (tn + fn)) if (tn + fn) else 0.0
    f1_0 = (2.0 * precision_0 * specificity / (precision_0 + specificity)
            if (precision_0 + specificity) else 0.0)
    bf1 = 0.5 * (f1_0 + float(f1))
    mcc_den = float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = float((tp * tn - fp * fn) / np.sqrt(mcc_den)) if mcc_den else 0.0
    brier_score = float(np.mean((y_prob - y_true) ** 2))
    
    metrics = {
        'accuracy': float(accuracy), 'majority_acc': float(majority_acc),
        'precision': float(precision), 'recall': float(recall),
        'specificity': specificity, 'balanced_acc': balanced_acc,
        'f1': float(f1), 'f1_0': float(f1_0), 'bf1': float(bf1), 'mcc': float(mcc),
        'roc_auc': float(roc_auc), 'pr_auc': float(pr_auc),
        'nll': float(nll), 'ece': float(ece), 'brier_score': brier_score,
        'confusion_matrix': cm.tolist(), 'n_test_samples': int(n),
        'positive_rate_gt': positive_rate_gt,
        'threshold_used': float(threshold),
    }
    if save_path is not None:
        with open(save_path, 'w', encoding='utf-8') as fid:
            json.dump(metrics, fid, indent=2)
    return metrics

def print_full_epoch_metrics_table(epoch_metrics_path):
    if not os.path.exists(epoch_metrics_path):
        print(f"[warning] epoch metrics file not found at {epoch_metrics_path} -- nothing to print.")
        return
    with open(epoch_metrics_path, 'r', encoding='utf-8') as fid:
        records = json.load(fid)
    if not records:
        print("[warning] epoch_metrics.json is empty -- nothing to print.")
        return

    METRIC_NAMES = ['loss', 'accuracy', 'majority_acc', 'precision', 'recall',
                    'specificity', 'balanced_acc',
                    'f1', 'f1_0', 'bf1', 'mcc',
                    'roc_auc', 'pr_auc', 'nll', 'ece', 'brier_score']
    splits = ['train', 'val', 'test']

    print("\n" + "=" * 80)
    print("FULL PER-EPOCH METRICS -- TRAIN / VAL / TEST (from epoch_metrics.json)")
    print("=" * 80)

    for rec in records:
        print(f"\nepoch {rec['epoch']:>4}")
        for split in splits:
            print(f"  {split:5}:", end="")
            for m in METRIC_NAMES:
                key = f'{split}_{m}'
                v = rec.get(key)
                if isinstance(v, (int, float)):
                    print(f" {m}={v:.4f}", end="")
                else:
                    print(f" {m}=--", end="")
            print()
    print("=" * 80)


def print_full_history_table(history_dict):
    if not history_dict or "loss" not in history_dict:
        print("[warning] history dict is empty -- nothing to print.")
        return
    n = len(history_dict["loss"])
    keys = list(history_dict.keys())
    loss_keys = [k for k in keys if "loss" in k]
    other_keys = [k for k in keys if k not in loss_keys]

    def dump(title, selected):
        if not selected:
            return
        name_w = max(len(k) for k in selected)
        print("\n" + title)
        for start in range(0, n, 8):
            cols = list(range(start, min(n, start + 8)))
            print(f"  epochs {cols[0] + 1}-{cols[-1] + 1}")
            print(" " * name_w + "".join(f"{e + 1:>10d}" for e in cols))
            for k in selected:
                line = f"{k:<{name_w}}"
                for e in cols:
                    v = history_dict[k][e]
                    line += f"{float(v):10.4f}" if isinstance(v, (int, float)) else f"{'--':>10}"
                print(line)
            print()

    dump("LOSSES (Keras history.pkl). Each row is one head. Columns are epochs.", loss_keys)
    dump("OTHER history.pkl columns.", other_keys)

# ------------------------------------------------------------------
# Balance-mode preset resolution
# ------------------------------------------------------------------
BALANCE_MODE_DISPLAY = {
    'none': 'noBalance',
    'undersample_base_article': 'undersample',
    'augmentation': 'augmentation',
}

def resolve_balance_mode_preset(balance_mode, base_clip_type, base_clip_amount, base_lr,
                                batch_size=128, normalize_decoder_bbox=False):
    """Returns (clip_type, clip_amount, batch_size, normalize_decoder_bbox)."""
    if balance_mode == "undersample_base_article":
        clip_type, clip_amount = 'none', None
    else:
        clip_type, clip_amount = base_clip_type, base_clip_amount

    print(f"[config] preset={balance_mode}: lr={base_lr} clip_type={clip_type} "
          f"clip_amount={clip_amount} batch_size={batch_size} "
          f"normalize_decoder_bbox={normalize_decoder_bbox}")
    return clip_type, clip_amount, batch_size, normalize_decoder_bbox


# ------------------------------------------------------------------
# Balancing strategy application
# ------------------------------------------------------------------
def _print_class_counts(beh_seq, split_name, balance_mode_tag):
    pos = sum(1 for lbl in beh_seq['intention_binary'] if lbl[0][0] == 1)
    neg = len(beh_seq['intention_binary']) - pos
    print(f"[{balance_mode_tag}] {split_name} class counts: "
          f"positive={pos} negative={neg} (positive_rate={pos / (pos + neg):.4f})")
    return pos, neg




def apply_balancing_strategy(imdb, beh_seq_train, beh_seq_val, balance_mode,
                             augment_fn, val_augment_mode='undersample_val',
                             data_seed=42):
    """data_seed drives every random draw here. Val augmentation uses data_seed + 1
    (with data_seed=42 this reproduces the old 42/43 pair)."""
    if balance_mode == "undersample_base_article":
        print(f"Balancing train/val via UNDERSAMPLING (data_seed={data_seed})...")
        beh_seq_train = imdb.balance_samples_count(
            beh_seq_train, label_type='intention_binary', random_seed=data_seed)
        beh_seq_val = imdb.balance_samples_count(
            beh_seq_val, label_type='intention_binary', random_seed=data_seed)

    elif balance_mode == "none":
        print("Skipping balancing entirely -- train/val kept at raw, "
              "naturally imbalanced class distribution.")
        _print_class_counts(beh_seq_train, 'train', 'balance_mode=none')
        _print_class_counts(beh_seq_val,   'val',   'balance_mode=none')

    else:  # augmentation
        print(f"Balancing train/val via AUGMENTATION (data_seed={data_seed})...")
        pos, neg = _print_class_counts(beh_seq_train, 'train', 'balance_mode=augmentation')
        minority_label = 0 if neg < pos else 1
        num_augments = max(1, -(-(max(pos, neg) - min(pos, neg)) // max(min(pos, neg), 1)))
        print(f"[augmentation] train: minority_label={minority_label} "
              f"(pos={pos} neg={neg}) num_augments={num_augments} -- "
              f"{_describe_aug_cfg(AUGMENTATION_CFG)} seed={data_seed}")
        beh_seq_train = augment_fn(beh_seq_train, num_augments=num_augments,
                                   augment_only_label=minority_label, seed=data_seed,
                                   **AUGMENTATION_CFG)
        beh_seq_train = imdb.balance_samples_count(
            beh_seq_train, label_type='intention_binary', random_seed=data_seed)

        if val_augment_mode == 'augment_val':
            val_pos, val_neg = _print_class_counts(beh_seq_val, 'val', 'balance_mode=augmentation')
            val_minority_label = 0 if val_neg < val_pos else 1
            val_num_augments = max(1, -(-(max(val_pos, val_neg) - min(val_pos, val_neg)) // max(min(val_pos, val_neg), 1)))
            print(f"[augmentation] val: minority_label={val_minority_label} "
                  f"(pos={val_pos} neg={val_neg}) num_augments={val_num_augments} -- "
                  f"{_describe_aug_cfg(AUGMENTATION_CFG)} seed={data_seed + 1}")
            beh_seq_val = augment_fn(beh_seq_val, num_augments=val_num_augments,
                                     augment_only_label=val_minority_label,
                                     seed=data_seed + 1, **AUGMENTATION_CFG)
            beh_seq_val = imdb.balance_samples_count(
                beh_seq_val, label_type='intention_binary', random_seed=data_seed)

        elif val_augment_mode == 'natural_val':
            _print_class_counts(beh_seq_val, 'val',
                'balance_mode=augmentation (val left natural/raw -- matches test distribution)')

        else:  # 'undersample_val'
            print("[augmentation] val: balancing via UNDERSAMPLING (real samples only "
                  "-- matches reference paper's train_test.py)")
            beh_seq_val = imdb.balance_samples_count(
                beh_seq_val, label_type='intention_binary', random_seed=data_seed)

    return beh_seq_train, beh_seq_val

# ------------------------------------------------------------------
# Run hyperparameter tag
# ------------------------------------------------------------------
def build_feature_tag(decoder_features):
    """Names of everything the model is trained on: decoder numeric inputs + the VGG image context.
    ['bbox','look'] -> 'bbox_context_look'; ['bbox'] -> 'bbox_context'; [] (image only) -> 'context'."""
    feats = list(decoder_features) if decoder_features else []
    tokens = (['bbox'] if 'bbox' in feats else []) + ['context'] + [f for f in feats if f != 'bbox']
    return '_'.join(tokens)


def build_arch_tag(fusion, feature_target, decoder_features):
    """Short architecture label for the run name. Kept short because of the Windows path limit.
    PIE1_Dec     pie, extras (if any) go to the decoder LSTM
    PIE1_Enc     pie, extras tiled onto the VGG map
    Attn3_Dec    old 'pcpa': visual + bbox + ONE shared extras branch
    BAttn4       branchattn: visual + one branch per decoder feature (bbox, pose, velocity)
    BAttnT4      same, with temporal attention inside every branch"""
    extras = [f for f in (decoder_features or []) if f != 'bbox']
    if fusion in ('branchattn', 'branchattn_temporal'):
        n_branch = 1 + len(decoder_features or [])      # visual + every decoder feature (bbox included)
        return f"BAttn{'T' if fusion == 'branchattn_temporal' else ''}{n_branch}"
    target = feature_target if extras else 'decoder'    # build_intention_model forces this
    place = {'decoder': 'Dec', 'encoder': 'Enc', 'both': 'EncDec'}[target]
    if fusion == 'pcpa':
        n_branch = 2 + (1 if extras and target != 'encoder' else 0)
        return f"Attn{n_branch}_{place}"
    return f"PIE1_{place}"


def build_run_hyperparam_tag(REGULARIZER_VAL, clip_type, clip_amount, balance_mode, lr, lstm_dropout,
                              lstm_recurrent_dropout, loss_function_name, monitor_metric,
                              split_tag, weight_decay=0.0,
                              early_stop_min_delta=0.0005, early_stop_patience=10,
                              seed=None, rec_activation='sigmoid',
                              normalize_decoder_bbox=False, use_plateau=True,
                              decoder_features=None, feature_target='decoder',
                              fusion='pie', extra_norm='none', pose_scale='bbox_relative',
                              eval_every='unset', val_augment_mode=None,
                              pose_min_height=0):

    """Builds the RUN_HYPERPARAM_TAG string used for the folder name (starts with the architecture tag)."""
    balance_mode_tag = BALANCE_MODE_DISPLAY.get(balance_mode, balance_mode)
    clip_tag = (f"{clip_type}{clip_amount}"
                if clip_type != 'none' and clip_amount is not None else "noClip")
    wd_tag = f"_wd{weight_decay}" if weight_decay else ""
    seed_tag = f"_seed{seed}" if seed is not None else ""
    extra_tag = (("_recHS" if rec_activation == 'hard_sigmoid' else "")
                 + ("" if normalize_decoder_bbox else "_noNorm")
                 + ("" if use_plateau else "_noPlateau"))
    feat_tag = build_feature_tag(decoder_features)
    # fusion and feature_target are now in arch_tag. pose_scale / extra_norm only matter
    # when the matching extra features exist, and only non-default values are written.
    extras = [f for f in (decoder_features or []) if f != 'bbox']
    route_code = ""
    if 'pose' in extras and pose_scale != 'bbox_relative':
        route_code += f"_p{pose_scale[:3]}"
    if 'pose' in extras and pose_min_height:
        route_code += f"_pmh{pose_min_height}"
    arch_tag = build_arch_tag(fusion, feature_target, decoder_features)
    ev_tag = ("" if eval_every == 'unset'
              else ("_evnever" if eval_every is None else f"_ev{eval_every}"))
    va_tag = f"_va-{val_augment_mode}" if val_augment_mode else ""
    return (
        f"{arch_tag}_{feat_tag}_{split_tag}_{clip_tag}_{balance_mode_tag}_Reg{REGULARIZER_VAL}_LR{format_lr_tag(lr)}"
        f"_lsdr{lstm_dropout}_lsre{lstm_recurrent_dropout}"
        f"{wd_tag}"
        f"_esmd{early_stop_min_delta}_esp{early_stop_patience}"
        f"_{loss_function_name}_{monitor_metric}"
        f"{seed_tag}{extra_tag}{route_code}{ev_tag}{va_tag}"
    )

def build_short_run_tag(fusion, feature_target, decoder_features, split_type, split_tag,
                        temporal_encoder=None, task='binary'):
    """Folder name: architecture, optional temporal block, task, split.

    Feature names are NOT included. Windows rejects long path components,
    and the feature list belongs in run_summary.txt / choices.json.
    decoder_features is still an argument so the caller does not change,
    and so build_arch_tag can count branches. The names themselves are not written.
    kfold keeps its full split_tag because find_kfold_run_dirs() parses 'kfold<N>_f<K>'.
    """
    arch_tag = build_arch_tag(fusion, feature_target, decoder_features)
    enc_tag = f"_{temporal_encoder}" if temporal_encoder else ""
    task_tag = '3c' if task == '3class' else 'bin'
    short_split = 'randomSplit' if split_type == 'random' else split_tag
    return f"{arch_tag}{enc_tag}_{task_tag}_{short_split}"


def write_run_summary(run_dir, full_tag, sections):
    """Writes <run_dir>/run_summary.txt: the full hyperparameter tag plus every choice as aligned tables."""
    out = ["RUN SUMMARY", "=" * 70, "full hyperparameter tag:", full_tag, ""]
    for title, items in sections:
        out.append(f"--- {title} ---")
        width = max((len(str(k)) for k, _ in items), default=0)
        for key, value in items:
            out.append(f"{str(key):<{width}}  {value}")
        out.append("")
    path = os.path.join(run_dir, 'run_summary.txt')
    with open(path, 'w', encoding='utf-8') as fid:
        fid.write("\n".join(out) + "\n")
    print(f"[summary] written to {path}")
    return path


def append_model_summary(run_dir, keras_model):
    """Appends the Keras layer table of the model that was ACTUALLY built (not the menu choice)."""
    lines = []
    keras_model.summary(line_length=140, print_fn=lines.append)
    with open(os.path.join(run_dir, 'run_summary.txt'), 'a', encoding='utf-8') as fid:
        fid.write("\n--- model (Keras layer table of the trained model) ---\n")
        fid.write("\n".join(lines) + "\n")

def build_data_split_tag(data_split_type, data_split_opts):
    """
    Builds a short, filesystem-safe tag summarizing the interactively-chosen
    data_split_type (+ its sub-params), for inclusion in the run folder name.
    Every branch of interactive_pick_data_split() must be representable here.

      'default' -> 'defaultSplit'
      'random'  -> 'randomSplit_r0.5-0.4-0.1' (ratios joined with '-', no
                    spaces/commas -- both are invalid in Windows folder names)
      'kfold'   -> 'kfold5_f1' (num_folds=5, fold=1)
    """
    if data_split_type == 'default':
        return 'defaultSplit'

    if data_split_type == 'random':
        ratios = data_split_opts.get('random_params', {}).get('ratios', [0.5, 0.4, 0.1])
        ratios_tag = '-'.join(str(r) for r in ratios)
        return f'randomSplit_r{ratios_tag}'

    if data_split_type == 'kfold':
        kfold_params = data_split_opts.get('kfold_params', {})
        num_folds = kfold_params.get('num_folds', 5)
        fold = kfold_params.get('fold', 1)
        return f'kfold{num_folds}_f{fold}'

    return data_split_type 
# ------------------------------------------------------------------
# Weight decay (interactive)
# ------------------------------------------------------------------
def interactive_pick_weight_decay(default_amount=0.0):
    """
    Chooses the weight_decay value forwarded to pie_intent.py's
    optimizer_params, which passes it to RMSprop ONLY when non-zero
    (pie_intent.py, ~lines 590-594).

    IMPORTANT (this project's actual environment: TF 2.10.1 / Keras
    2.10.0 -- NOT Keras 3): tf.keras.optimizers.RMSprop in Keras 2.10.0
    only accepts {lr, decay, clipnorm, clipvalue, global_clipnorm} --
    there is no 'weight_decay' argument at all. Any non-zero value
    crashes at optimizer construction. Verified empirically on this
    system (set_HP diagnostic: "RMSprop(weight_decay=...) supported:
    False"). This function previously suggested a range (1e-5 - 1e-4)
    and referenced "Keras 3" in its docstring -- both were wrong for
    this environment and are fixed here.

    Real L2 regularization in this project comes from REGULARIZER_VAL
    on the model's kernel/recurrent/bias regularizers -- a separate,
    working mechanism, unaffected by this optimizer kwarg.

    :return: weight_decay: float -- always 0.0 in this environment.
    """
    print("\n[weight_decay] RMSprop weight_decay in TF 2.10.1 / Keras 2.10.0:", flush=True)
    print("  NOT SUPPORTED. Keras 2.10.0's RMSprop has no 'weight_decay' "
          "argument -- any non-zero value crashes at optimizer construction.", flush=True)
    print("  L2 regularization in this project comes from REGULARIZER_VAL "
          "(kernel/recurrent/bias regularizers), which is unaffected by this.", flush=True)

    raw = input(
        f"[weight_decay] enter a value [default: {default_amount}] "
        f"(non-zero will be rejected in this environment): "
    ).strip()
    weight_decay = float(raw) if raw else default_amount

    if weight_decay != 0.0:
        print(f"[weight_decay] REJECTED: {weight_decay} is non-zero and would crash "
              f"RMSprop in Keras 2.10.0 (no weight_decay support). Forcing 0.0.")
        weight_decay = 0.0

    print(f"[weight_decay] weight_decay = {weight_decay}")
    return weight_decay

# ------------------------------------------------------------------
# Pickle loading + threshold calibration + summary printing
# ------------------------------------------------------------------
def load_ped_intents_pkl(saved_files_path, split_name):
    """Loads ped_intents_{split_name}.pkl and returns (y_prob, y_true) as
    flat lists -- the same extraction repeated in evaluate_split_full_metrics,
    the calibration block, and recompute_with_calibrated_threshold."""
    import pickle as _pickle
    path = os.path.join(saved_files_path, f'ped_intents_{split_name}.pkl')
    with open(path, 'rb') as fid:
        ped_intents = _pickle.load(fid)
    rows = [np.asarray(r, dtype=float).ravel() for r in ped_intents['results']]
    if rows and rows[0].size > 1:
        y_prob = np.stack(rows, axis=0)
    else:
        y_prob = [float(r[0]) for r in rows]
    y_true = ped_intents['gt']
    return y_prob, y_true


def find_best_threshold_by_f1(val_prob, val_true, lo=0.05, hi=0.96, step=0.01):
    """
    Sweeps decision thresholds [lo, hi) and returns (best_threshold,
    best_f1) that maximizes F1 on the given (val_prob, val_true) --
    ALWAYS pass val-split predictions/labels here, never test, since
    picking a threshold on test would leak test information into the
    reported numbers.
    """
    from sklearn.metrics import f1_score
    val_prob = np.asarray(val_prob)
    val_true = np.asarray(val_true).astype(int).ravel()
    best_thresh, best_f1 = None, -1.0
    for thresh in np.arange(lo, hi, step):
        y_pred = (val_prob >= thresh).astype(int)
        score = f1_score(val_true, y_pred, zero_division=0)
        if score > best_f1:
            best_f1, best_thresh = score, thresh
    return float(best_thresh), float(best_f1)

def evaluate_split_full_metrics(model, data_split, data_opts, saved_files_path,
                                 paths, split_name, threshold=0.5):
    """
    Reloads the BEST checkpoint and runs model.test_chunk() once over the
    given split. Protocol 'own' keeps overlap=1. A named paper protocol
    uses data_opts['seq_overlap_rate'] for this evaluation too.
    Then computes the full metrics dict at `threshold`.
    """
    protocol = data_opts.get('sampling_protocol', 'own')
    if protocol == 'own':
        overlap_override = None
        overlap_note = 'overlap=1 (own protocol)'
    elif protocol == 'scene_stgcn':
        if split_name == 'train':
            overlap_override = float(data_opts.get('seq_overlap_rate', 0.5))
        elif split_name == 'val':
            overlap_override = float(data_opts.get('val_overlap_rate', 0.0))
        else:
            overlap_override = float(data_opts.get('test_overlap_rate', 0.0))
        overlap_note = 'overlap=%s (scene_stgcn %s)' % (overlap_override, split_name)
    else:
        overlap_override = float(data_opts['seq_overlap_rate'])
        overlap_note = 'overlap=%s (protocol=%s)' % (overlap_override, protocol)
    acc, f1 = model.test_chunk(
        data_split, data_opts, saved_files_path, visualize=False,
        results_suffix=f'_{split_name}', vis_num_correct=30, vis_num_incorrect=30,
        overlap_override=overlap_override,
    )
    print("[note] '%s' uses %s." % (split_name, overlap_note))
    print(f"[{split_name}] metrics at threshold=0.5 -- accuracy: {acc:.4f}  F1: {f1:.4f}")

    y_prob, y_true = load_ped_intents_pkl(saved_files_path, split_name)
    split_metrics_path = paths['metrics_path'].replace('.json', f'_{split_name}.json')
    metrics = compute_full_metrics(y_true, y_prob, save_path=split_metrics_path, threshold=threshold)
    print(f"[{split_name}] full metrics (threshold={threshold:.2f}) saved to: {split_metrics_path}")
    for k, v in metrics.items():
        print(f"  {k}: {v}")
    return metrics

def evaluate_split_multiclass(model, data_split, data_opts, saved_files_path,
                              paths, split_name):
    """Best checkpoint, argmax over the 3-class softmax.

    Overlap is the training overlap. Table II needs 0.3 and 6472 test windows.
    """
    from pie_intent_helpers import compute_multiclass_metrics
    overlap = float(data_opts['seq_overlap_rate'])
    acc, f1 = model.test_chunk(
        data_split, data_opts, saved_files_path, visualize=False,
        results_suffix=f'_{split_name}', vis_num_correct=30, vis_num_incorrect=30,
        overlap_override=overlap,
    )
    print(f"[note] '{split_name}' uses overlap={overlap}.")
    print(f"[{split_name}] argmax accuracy={acc:.4f}  macro_f1={f1:.4f}")
    y_prob, y_true = load_ped_intents_pkl(saved_files_path, split_name)
    split_metrics_path = paths['metrics_path'].replace('.json', f'_{split_name}.json')
    metrics = compute_multiclass_metrics(y_true, y_prob, save_path=split_metrics_path)
    print(f"[{split_name}] 3-class metrics saved to: {split_metrics_path}")
    print(f"  accuracy={metrics['accuracy']:.4f} | majority_acc={metrics['majority_acc']:.4f} | "
          f"balanced_acc={metrics['balanced_acc']:.4f} | auc={metrics['roc_auc']:.4f} | "
          f"f1={metrics['f1']:.4f} | nll={metrics['nll']:.4f} | ece={metrics['ece']:.4f}")
    for name, title in (('nci', 'no-crossing'), ('ui', 'unsure'), ('ci', 'crossing')):
        if f'recall_{name}' not in metrics:
            continue
        print(f"  {title}: support={metrics[f'support_{name}']:.0f} | "
              f"precision={metrics[f'precision_{name}']:.4f} | "
              f"recall={metrics[f'recall_{name}']:.4f} | "
              f"specificity={metrics[f'specificity_{name}']:.4f} | "
              f"f1={metrics[f'f1_{name}']:.4f} | "
              f"auc={metrics[f'auc_{name}']:.4f} | "
              f"ap={metrics[f'ap_{name}']:.4f}")
    print(f"  confusion_matrix={metrics['confusion_matrix']}")
    n = int(metrics['n_test_samples'])
    protocol = data_opts.get('sampling_protocol', 'own')
    class_target = {
        'train': (1922, 1009, 5282),
        'val': (449, 312, 1538),
        'test': (756, 835, 4881),
    }
    if protocol == 'diving_deeper' and split_name in class_target:
        got = (int(metrics.get('support_nci', -1)),
               int(metrics.get('support_ui', -1)),
               int(metrics.get('support_ci', -1)))
        want = class_target[split_name]
        print('[protocol] %s NCI/UI/CI this=%s Table I=%s total=%d' % (split_name, got, want, n))
        if got == want and n == sum(want):
            print('[protocol] %s matches Table I. Compare your metrics. Your features stay.' % split_name)
        else:
            print('[protocol] %s n=%d is not Table I yet, so this run is not on their row.' % (split_name, n))
    else:
        print('[protocol] %s n=%d overlap=%s.' % (split_name, n, overlap))
    return metrics

def recompute_split_metrics_at_threshold(saved_files_path, paths, split_name, threshold):
    """Re-thresholds already-saved predictions (no re-inference) at the
    given calibrated threshold and saves/returns the resulting metrics."""
    y_prob, y_true = load_ped_intents_pkl(saved_files_path, split_name)
    calibrated_path = paths['metrics_path'].replace('.json', f'_{split_name}_calibrated.json')
    metrics = compute_full_metrics(y_true, y_prob, save_path=calibrated_path, threshold=threshold)
    print(f"[{split_name}] CALIBRATED metrics (threshold={threshold:.2f}) saved to: {calibrated_path}")
    for k, v in metrics.items():
        print(f"  {k}: {v}")
    return metrics


def print_summary_table(title, note, train_metrics, val_metrics, test_metrics):
    """Prints the two-line title/note header + aligned train/val/test
    table, shared between the threshold=0.5 SUMMARY and the calibrated
    SUMMARY blocks."""
    print("\n" + "=" * 70)
    print(title)
    if note:
        print(note)
    print("=" * 70)
    header = f"{'metric':>18s}  {'train':>10s}  {'val':>10s}  {'test':>10s}"
    print(header)
    for k in test_metrics:
        if isinstance(test_metrics[k], float):
            print(f"{k:>18s}  {train_metrics[k]:>10.4f}  {val_metrics[k]:>10.4f}  {test_metrics[k]:>10.4f}")

# ------------------------------------------------------------------
# Gradient clipping mode (interactive)
# ------------------------------------------------------------------
def interactive_pick_clip_mode(default_amount=0.5):
    """
    Chooses the gradient-clipping strategy passed to RMSprop.

      'clipvalue'      -- element-wise clipping (Keras' clipvalue). Each
          gradient COMPONENT is independently clamped to
          [-amount, +amount], regardless of the other components. Cheap,
          but can distort the gradient's DIRECTION (only the components
          that exceed the threshold are touched).

      'clipnorm'       -- per-VARIABLE norm clipping (Keras' clipnorm).
          For EACH weight tensor separately, if its L2 norm exceeds
          `amount`, the WHOLE tensor is rescaled by a single factor so
          its norm becomes exactly `amount`. Direction is preserved
          within each tensor, but there is no single norm computed
          across the whole model.

      'global_clipnorm' -- GLOBAL norm clipping (Keras' global_clipnorm),
          the direct equivalent of PyTorch's torch.nn.utils.
          clip_grad_norm_(). ONE L2 norm is computed across ALL
          trainable variables together; if it exceeds `amount`, every
          gradient tensor is rescaled by the SAME shared factor.
          Direction of the full gradient vector is preserved exactly.

      'none'           -- no gradient clipping at all.

    :return: (clip_type: str, clip_amount: float or None)
        clip_amount is None when clip_type == 'none'.
    """
    CLIP_OPTIONS = [
        ('clipvalue',
         "element-wise clipping -- each gradient component clamped "
         "independently (can distort gradient direction, cheapest)"),
        ('clipnorm',
         "per-variable norm clipping -- each weight tensor's OWN norm "
         "clamped separately (direction preserved per-tensor)"),
        ('global_clipnorm',
         "global norm clipping -- ONE norm across ALL trainable "
         "variables, same as torch.nn.utils.clip_grad_norm_ "
         "(direction of the full gradient preserved)"),
        ('none',
         "no gradient clipping"),
    ]
    default_idx = 0

    print("\n[clip_mode] choose the gradient-clipping strategy:", flush=True)
    for i, (value, desc) in enumerate(CLIP_OPTIONS):
        marker = "  <-- default" if i == default_idx else ""
        print(f"  [{i}] {value}  ({desc}){marker}", flush=True)

    while True:
        raw = input(
            f"[clip_mode] enter a number from the list above "
            f"[default: {default_idx} -> '{CLIP_OPTIONS[default_idx][0]}']: "
        ).strip()
        if raw == "":
            idx = default_idx
        elif raw.isdigit() and 0 <= int(raw) < len(CLIP_OPTIONS):
            idx = int(raw)
        else:
            print(f"  ! please enter a number 0-{len(CLIP_OPTIONS) - 1}.", flush=True)
            continue
        break

    clip_type = CLIP_OPTIONS[idx][0]
    if clip_type == 'none':
        print("[clip_mode] gradient clipping disabled.")
        return 'none', None

    amt_raw = input(
        f"  [{clip_type}] clip amount (threshold/max_norm) "
        f"[default: {default_amount}]: "
    ).strip()
    clip_amount = float(amt_raw) if amt_raw else default_amount

    print(f"[clip_mode] {clip_type} = {clip_amount}")
    return clip_type, clip_amount

def build_calibration_dict(threshold, metric, val_true, val_prob, pos_weight_used=None):
    """
    Builds the calibration.json payload with ONE canonical schema, shared by
    BOTH producers of this file:
      - train_pie_intent_tensorflow_gpu.py (inline, right after training)
      - select_calibration_threshold.py (standalone, re-run on a finished run)
    Previously each built its own dict with different key names
    (val_f1_at_threshold vs val_score_at_threshold, presence/absence of
    val_metrics_at_threshold / pos_weight_used) -- any downstream reader
    of calibration.json had to guess which schema it would get.
    """
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

    val_true = np.asarray(val_true).astype(int).ravel()
    val_prob = np.asarray(val_prob).astype(float).ravel()

    def _metrics_at(thresh):
        y_pred = (val_prob >= thresh).astype(int)
        return {
            'threshold': float(thresh),
            'accuracy': float(accuracy_score(val_true, y_pred)),
            'f1': float(f1_score(val_true, y_pred, zero_division=0)),
            'precision': float(precision_score(val_true, y_pred, zero_division=0)),
            'recall': float(recall_score(val_true, y_pred, zero_division=0)),
        }

    metrics_at_thresh = _metrics_at(threshold)
    val_score = metrics_at_thresh.get(metric, metrics_at_thresh['f1'])

    return {
        'threshold': float(threshold),
        'selected_on': 'val',
        'metric_optimized': metric,
        'val_score_at_threshold': val_score,
        'val_metrics_at_threshold': metrics_at_thresh,
        'val_metrics_at_default_0.5': _metrics_at(0.5),
        'pos_weight_used': pos_weight_used,
        'note': 'chosen using val labels only; safe to apply as-is to test',
    }

# Maps the MONITOR_METRIC value used by train()/interactive_pick_monitor_metric()
# to the actual key name stored in epoch_metrics.json by EpochMetricsTable.
_MONITOR_METRIC_TO_JSON_KEY = {
    'val_auc': 'val_roc_auc',
    'val_nll': 'val_nll',
    'val_loss': 'val_loss',
}

# ------------------------------------------------------------------
# Ensemble / k-fold-CV reporting
# ------------------------------------------------------------------
def _flatten_pid(p):
    """Fully unwraps PIE's nested ped_id structure ([[pid], [pid], ...])
    down to a plain scalar id."""
    while isinstance(p, (list, tuple, np.ndarray)):
        p = p[0]
    return p


def load_ped_intents_full(run_dir, split_name='test'):
    """Like load_ped_intents_pkl, but also returns ped_id (flattened) --
    needed to detect whether several runs share the same test set."""
    import pickle as _pickle
    path = os.path.join(run_dir, f'ped_intents_{split_name}.pkl')
    with open(path, 'rb') as fid:
        ped_intents = _pickle.load(fid)
    y_prob = [np.asarray(r).ravel()[0] for r in ped_intents['results']]
    y_true = ped_intents['gt']
    ped_id = [_flatten_pid(p) for p in ped_intents['ped_id']]
    return y_prob, y_true, ped_id


ENSEMBLE_METRIC_ORDER = ['accuracy', 'majority_acc', 'precision', 'recall',
                          'specificity', 'balanced_acc', 'f1', 'f1_0', 'bf1', 'mcc',
                          'roc_auc', 'pr_auc', 'nll', 'ece', 'brier_score']

def print_metrics_table(rows, metric_order=ENSEMBLE_METRIC_ORDER, label_width=42, col_width=11):
    """rows: list of (label, metrics_dict) -- metrics_dict has the same
    keys compute_full_metrics() returns."""
    header = "".ljust(label_width) + "".join(k[:col_width].rjust(col_width) for k in metric_order)
    print(header)
    print("-" * len(header))
    for label, metrics in rows:
        row = label[:label_width - 1].ljust(label_width)
        row += "".join(
            f"{metrics[k]:>{col_width}.4f}" if isinstance(metrics.get(k), (int, float))
            else f"{'--':>{col_width}}"
            for k in metric_order)
        print(row)


def evaluate_runs_ensemble_or_cv(fold_dirs, split_name='test'):
    """
    Loads test-set predictions for every run in fold_dirs and either:
    - averages them into a genuine ensemble and reports full metrics
      for each single run, the ensemble, and the delta vs. the best
      single run -- IF every run shares the same test pedestrians
      (true for data_split_type='default', and for 'random' as long as
      random_samples.pkl was never regenerated between the selected
      runs); or
    - reports the standard k-fold cross-validation summary (per-fold
      metrics + mean/std) instead -- IF the runs do NOT share a test
      set (true for data_split_type='kfold', where PIE rotates test
      pedestrians per fold by construction, or for 'random' if
      regen_data=True was used partway through).

    Runs missing ped_intents_{split_name}.pkl (e.g. training crashed
    before PHASE_FULL_EVAL) are skipped with a warning, not fatal.

    :return: dict with 'same_test_set', 'fold_dirs' (the ones actually
        used), and either 'single_metrics'/'ensemble_metrics' or
        'fold_metrics'/'mean_metrics'/'std_metrics'.
    """
    probs, trues, ped_ids, valid_fold_dirs = [], [], [], []
    for run_dir in fold_dirs:
        pkl_path = os.path.join(run_dir, f'ped_intents_{split_name}.pkl')
        if not os.path.exists(pkl_path):
            print(f"[skip] {os.path.basename(run_dir)}: no ped_intents_{split_name}.pkl -- "
                  f"this run likely never reached PHASE_FULL_EVAL. Check history.pkl / "
                  f"epoch_metrics.json in that folder to confirm.")
            continue
        p, t, pid = load_ped_intents_full(run_dir, split_name)
        probs.append(p)
        trues.append(t)
        ped_ids.append(set(pid))
        valid_fold_dirs.append(run_dir)

    if len(valid_fold_dirs) < 2:
        raise RuntimeError(
            f"Only {len(valid_fold_dirs)} run(s) have usable predictions -- "
            "need at least 2 to compare/ensemble. See [skip] warnings above.")

    fold_dirs = valid_fold_dirs
    same_test_set = all(ped_ids[0] == s for s in ped_ids[1:])

    print(f"\n[check] {len(fold_dirs)} runs, test-set sizes: {[len(p) for p in probs]}")
    print(f"[check] all runs share identical test pedestrians: {same_test_set}")
    if not same_test_set:
        overlap_01 = len(ped_ids[0] & ped_ids[1]) if len(ped_ids) > 1 else None
        print(f"[check] overlap between run 0 and run 1's test ped_ids: {overlap_01} "
              f"(near 0 confirms disjoint k-fold test folds, not a shared holdout)")
    print()

    result = {'same_test_set': same_test_set, 'fold_dirs': fold_dirs}

    if same_test_set:
        test_true = trues[0]
        ensemble_prob = np.mean(probs, axis=0)
        single_metrics = [compute_full_metrics(test_true, p, threshold=0.5) for p in probs]
        ensemble_metrics = compute_full_metrics(test_true, ensemble_prob, threshold=0.5)

        print("Runs share a common test set -- full metrics per run, then the ensemble:\n")
        rows = list(zip([os.path.basename(d) for d in fold_dirs], single_metrics))
        rows.append((f"ENSEMBLE ({len(fold_dirs)} runs)", ensemble_metrics))
        print_metrics_table(rows)

        best_idx = max(range(len(single_metrics)), key=lambda i: single_metrics[i]['roc_auc'])
        best_single = single_metrics[best_idx]
        print(f"\nChange vs. best single run (by roc_auc: {os.path.basename(fold_dirs[best_idx])}):\n")
        for k in ENSEMBLE_METRIC_ORDER:
            delta = ensemble_metrics[k] - best_single[k]
            sign = '+' if delta >= 0 else ''
            print(f"  {k:<14} best_single={best_single[k]:>8.4f}   ensemble={ensemble_metrics[k]:>8.4f}   delta={sign}{delta:.4f}")

        result['single_metrics'] = single_metrics
        result['ensemble_metrics'] = ensemble_metrics

    else:
        print("Runs do NOT share a common test set -- averaging probabilities across")
        print("them is not meaningful. Reporting full per-fold metrics instead.\n")

        fold_metrics = [compute_full_metrics(t, p, threshold=0.5) for t, p in zip(trues, probs)]
        rows = list(zip([os.path.basename(d) for d in fold_dirs], fold_metrics))
        print_metrics_table(rows)

        mean_row = {k: float(np.mean([m[k] for m in fold_metrics])) for k in ENSEMBLE_METRIC_ORDER}
        std_row = {k: float(np.std([m[k] for m in fold_metrics], ddof=1)) if len(fold_metrics) > 1
           else 0.0 for k in ENSEMBLE_METRIC_ORDER}
        print()
        print_metrics_table([("MEAN across folds", mean_row), ("STD across folds", std_row)])

        print("\nFor a genuine prediction-averaging ensemble, use data_split_type='default'")
        print("(or 'random' without regenerating the split) for every member, varying")
        print("seed/hyperparameters instead.")

        result['fold_metrics'] = fold_metrics
        result['mean_metrics'] = mean_row
        result['std_metrics'] = std_row

    return result

def print_best_epoch_summary(epoch_metrics_path, monitor_metric, monitor_mode, top_n=5):
    """Prints the single epoch that maximizes/minimizes monitor_metric
    (whichever MONITOR_METRIC/MONITOR_MODE were actually used for this
    run's EarlyStopping/ModelCheckpoint), plus the top_n epochs for
    context -- so you don't need to scroll through hundreds of
    per-epoch rows to find the run that matters.

    monitor_metric: the value passed to model.train(monitor_metric=...),
                     e.g. 'val_auc' or 'val_loss'.
    monitor_mode:   the matching mode, 'max' for val_auc, 'min' for val_loss.
    """
    monitor_key = _MONITOR_METRIC_TO_JSON_KEY.get(monitor_metric, monitor_metric)
    if monitor_mode not in ('max', 'min'):
        raise ValueError(f"monitor_mode must be 'max' or 'min', got {monitor_mode!r}")

    with open(epoch_metrics_path, 'r', encoding='utf-8') as f:
        epoch_hist = json.load(f)

    if not epoch_hist:
        print(f"[best epoch] {epoch_metrics_path} is empty.")
        return

    scored = [r for r in epoch_hist if r.get(monitor_key) is not None]
    if not scored:
        available = sorted(k for k in epoch_hist[0].keys() if k.startswith('val_'))
        print(f"[best epoch] no epoch has a value for '{monitor_key}'. "
              f"Available val_* keys: {available}")
        return

    reverse = (monitor_mode == 'max')
    ranked = sorted(scored, key=lambda r: r[monitor_key], reverse=reverse)
    best = ranked[0]

    def _fmt_row(r):
        parts = [f"epoch={r['epoch']}", f"{monitor_key}={r[monitor_key]:.4f}"]
        for split in ('train', 'val', 'test'):
            acc = r.get(f'{split}_accuracy')
            auc = r.get(f'{split}_roc_auc')
            f1 = r.get(f'{split}_f1')
            if acc is not None:
                parts.append(f"{split}[acc={acc:.4f} auc={auc:.4f} f1={f1:.4f}]")
        return "  ".join(parts)

    print(f"\n[best epoch] ranked by '{monitor_key}' (mode={monitor_mode}) -- this IS "
          f"the epoch whose weights were saved to model.h5 by ModelCheckpoint:")
    print("  " + _fmt_row(best))

    print(f"\n[best epoch] top {min(top_n, len(ranked))} epochs by '{monitor_key}':")
    for r in ranked[:top_n]:
        print("  " + _fmt_row(r))

    # Best val_accuracy can land on a DIFFERENT epoch than the monitored
    # metric -- shown for context only; the checkpoint on disk is
    # selected by monitor_key, not accuracy.
    acc_scored = [r for r in epoch_hist if r.get('val_accuracy') is not None]
    if acc_scored:
        best_acc_epoch = max(acc_scored, key=lambda r: r['val_accuracy'])
        if best_acc_epoch['epoch'] != best['epoch']:
            print(f"\n[best epoch] NOTE: best val_accuracy occurred at a DIFFERENT "
                  f"epoch than the saved checkpoint (checkpoint is selected by "
                  f"'{monitor_key}', mode={monitor_mode}, not accuracy):")
            print("  " + _fmt_row(best_acc_epoch))


def interactive_pick_lstm_recurrent_activation(default='sigmoid'):
    """Asks which recurrent_activation the decoder LSTM should use.
    'hard_sigmoid' matches the official model.h5 (verified via get_config)."""
    options = {'1': 'sigmoid', '2': 'hard_sigmoid'}
    print("\n[lstm_recurrent_activation]")
    print("  1) sigmoid       (current code default)")
    print("  2) hard_sigmoid  (official model.h5)")
    while True:
        raw = input(f"Choose [1/2] (Enter = {default}): ").strip()
        if raw == '':
            return default
        if raw in options:
            return options[raw]
        print(f"  invalid choice: {raw!r}")

def interactive_pick_yes_no(question, default=True):
    """Asks a y/n question; Enter returns default."""
    hint = 'Y/n' if default else 'y/N'
    while True:
        raw = input(f"{question} [{hint}]: ").strip().lower()
        if raw == '':
            return default
        if raw in ('y', 'yes'):
            return True
        if raw in ('n', 'no'):
            return False
        print("  ! please answer y or n.")
def interactive_pick_feature_target():
    """Where extra numeric features are wired. Image context always enters ConvLSTM."""
    options = [
        ('decoder', 'extras -> decoder LSTM only (PIE paper). ConvLSTM sees VGG only.'),
        ('encoder', 'extras tiled onto the 7x7 VGG map, then ConvLSTM. Decoder LSTM sees bbox only.'),
        ('both', 'extras go to ConvLSTM and to the decoder LSTM.'),
    ]
    print("\n[feature_target] ConvLSTM is the encoder. It does not take a vector;", flush=True)
    print("  a vector can only enter it as extra channels, constant across the 7x7 map.", flush=True)
    for i, (name, text) in enumerate(options):
        mark = "  <-- default" if i == 0 else ""
        print(f"  [{i}] {name}: {text}{mark}", flush=True)
    while True:
        raw = input("[feature_target] 0/1/2 [default: 0]: ").strip()
        if raw == '':
            return 'decoder'
        if raw in ('0', '1', '2'):
            return options[int(raw)][0]
        print("  ! enter 0, 1, or 2.", flush=True)


def interactive_pick_fusion():
    """pie = one decoder LSTM. pcpa = bbox LSTM + one shared extras LSTM + attention.
    branchattn = one LSTM branch per decoder feature + visual, attention over the branches."""
    options = [
        ('pie', 'one ConvLSTM + one decoder LSTM (this codebase, PIE paper).'),
        ('pcpa', 'visual, bbox, and ONE shared branch for all extras; attention mixes them.'),
        ('branchattn', 'one LSTM branch per selected feature (bbox, pose, velocity, ...) + visual; '
                       'attention over the branches.'),
        ('branchattn_temporal', 'same as branchattn, plus additive temporal attention inside each branch.'),
    ]
    print("\n[fusion] architecture:", flush=True)
    for i, (name, text) in enumerate(options):
        mark = "  <-- default" if i == 0 else ""
        print(f"  [{i}] {name}: {text}{mark}", flush=True)
    while True:
        raw = input("[fusion] 0/1/2/3 [default: 0]: ").strip()
        if raw == '':
            return 'pie'
        if raw in ('0', '1', '2', '3'):
            return options[int(raw)][0]
        print("  ! enter 0, 1, 2 or 3.", flush=True)


def interactive_pick_pose_scale():
    """How attach_pose writes x,y. Confidence is always left in [0, 1]."""
    options = [
        ('bbox_relative', 'x,y inside the current bbox (about 0..1). Raw bbox then dominates the LSTM.'),
        ('absolute', 'x,y in image pixels, same units as raw bbox. Standing location is inside these numbers.'),
    ]
    print("\n[pose_scale] bbox stays raw pixels either way.", flush=True)
    print("  A raw feature with a larger range moves the weights more than a 0..1 feature.", flush=True)
    for i, (name, text) in enumerate(options):
        mark = "  <-- default" if i == 0 else ""
        print(f"  [{i}] {name}: {text}{mark}", flush=True)
    while True:
        raw = input("[pose_scale] 0/1 [default: 0]: ").strip()
        if raw == '':
            return 'bbox_relative'
        if raw in ('0', '1'):
            return options[int(raw)][0]
        print("  ! enter 0 or 1.", flush=True)


def interactive_pick_extra_norm():
    """Scale of every column after the 4 bbox numbers. Bbox itself is not scaled."""
    options = [
        ('none', 'leave extras as attach_* wrote them.'),
        ('zscore', 'train mean/std on extra columns only, applied to val and test. '
                   'Bbox is still raw, so bbox can still dominate.'),
    ]
    print("\n[extra_norm] scaling of pose/occlusion/scene columns (not bbox):", flush=True)
    for i, (name, text) in enumerate(options):
        mark = "  <-- default" if i == 0 else ""
        print(f"  [{i}] {name}: {text}{mark}", flush=True)
    while True:
        raw = input("[extra_norm] 0/1 [default: 0]: ").strip()
        if raw == '':
            return 'none'
        if raw in ('0', '1'):
            return options[int(raw)][0]
        print("  ! enter 0 or 1.", flush=True)

BBOX_BRANCH = 'bbox_branch'
# binary / one-hot / presence-style blocks: z-score inflates rare columns, so the default is 'none'
NO_ZSCORE_KEYS = {'age_node', 'gender_node', 'intersection_node', 'designated_node',
                  'signalized_node', 'traffic_direction_node', 'motion_direction_node',
                  'cw_node', 'tl_node', 'pd_node', 'vh_node', 'st_node', 'sg_node',
                  'light_color', 'static_attrs'}

STATIC_PACK_KEYS = (
    'age_node', 'gender_node', 'intersection_node', 'designated_node',
    'signalized_node', 'traffic_direction_node', 'num_lanes_node',
    'group_size_node', 'motion_direction_node',
)

FEATURE_EFFECT = {
    'velocity': 'motion. Possible recall cue if direction is used. Class gap in the last log was ~0.',
    'pose_dyn': 'body motion. Mild cue for recall, not a scene prior.',
    'pose': 'body shape. Weak compared with pose_dyn. Distance is already in bbox.',
    'pose_critical': 'body ratios. Easy to overfit. Not a crossing action.',
    'flow_ped': 'motion inside the person. More relevant to recall than flow of the whole crop.',
    'flow_critical': 'leg-vs-torso flow. Recall cue only if the aux AUC stays above the fused model.',
    'flow_res': 'flow summary. In the last run its aux AUC stayed near 0.53.',
    'scene_critical': 'segformer relations. Last run aux AUC ~0.71, and fusion did not beat that branch.',
    'sidewalk_rel': 'local unsigned sidewalk distance plus ankle-step cosine. Dim 2 is 0. Not a class one-hot.',
    'scene_critical_sw': 'copy of scene_critical plus sidewalk_rel. Do not also select scene_critical.',
    'cw_node': 'ORACLE crosswalk. Last train gap on presence ~0.52. Strong positive correlate and a shortcut.',
    'tl_node': 'ORACLE traffic light. Presence gap ~0.47. Do not also select light_color.',
    'agent_rel': ('ORACLE relations to the closest other pedestrian, vehicle, crosswalk, '
                  'light, sign and bus stop, plus ego speed. Not Scene-STGCN. '
                  'Their all-class model did not beat light + crosswalk.'),
    'age_node': 'static. Last gap ~0.03. Unlikely to move recall or specificity.',
    'gender_node': 'static demographic. Weak. Do not expect crossing recall.',
    'intersection_node': 'static scene type. Can raise recall at crossing-like intersections and cut specificity there.',
    'signalized_node': 'static. Largest static gap in the last log (~0.57). Specificity risk, not motion.',
    'traffic_direction_node': 'static road prior. Moderate gap. Specificity risk.',
    'num_lanes_node': 'static. Moderate gap. Specificity risk.',
    'designated_node': 'static designated-crossing flag. Scene prior, not body motion.',
    'group_size_node': 'static group size. Weak social prior.',
    'motion_direction_node': 'whole-track label. May describe frames after this window. Do not use in a headline run.',
}


def pack_static_attrs(train, val, test, member_keys):
    """Concatenate constant attribute nodes into static_attrs on every split."""
    for split in (train, val, test):
        missing = [key for key in member_keys if key not in split]
        if missing:
            raise KeyError('static pack missing %s' % missing)
        packed = []
        for i in range(len(split['bbox'])):
            cols = [np.asarray(split[key][i], dtype=np.float32) for key in member_keys]
            packed.append(np.concatenate(cols, axis=1))
        split['static_attrs'] = packed
        split['_static_pack_names'] = list(member_keys)
    width = int(np.asarray(train['static_attrs'][0]).shape[-1])
    print('[static_pack] %s -> static_attrs width=%d on train/val/test' % (
        list(member_keys), width))
    print('[static_pack] one gated Dense, not one LSTM per attribute.')
    print('[static_pack] effect: track-constant scene/demographic prior. '
          'May change specificity at a given intersection. Not a within-track recall cue.')

GROUP_SCENE_KEYS = ('cw_node', 'tl_node', 'pd_node', 'vh_node', 'st_node', 'sg_node')
_LEGACY_GROUP_MODES = {
    'separate': set(), 'flow': {'flow'}, 'pose': {'pose'}, 'scene': {'scene'},
    'flow_pose': {'flow', 'pose'}, 'flow_pose_scene': {'flow', 'pose', 'scene'},
}


def parse_branch_groups(group_mode):
    """'separate' -> set(); 'flow,pose' -> {'flow', 'pose'}. Same parsing as feature_routing (gated_add)."""
    if group_mode in _LEGACY_GROUP_MODES:
        return set(_LEGACY_GROUP_MODES[group_mode])
    return {part.strip() for part in str(group_mode).split(',') if part.strip()}


def menu_group_spec(opts):
    """What the decoder menu must pack. Grouping exists only for branch_mode == 'gated_add'."""
    mode = opts.get('branch_mode')
    group_mode = opts.get('branch_group_mode') or 'separate'
    groups = parse_branch_groups(group_mode)
    star = bool(opts.get('use_scene_graph'))
    active = mode == 'gated_add' and bool(groups or star)
    return {'active': active, 'branch_mode': mode, 'group_mode': group_mode,
            'groups': sorted(groups) if active else [], 'star': star and active}


def menu_group_of(key, spec):
    """Pack name of a decoder feature, or None.
    Copy of the classification loop in feature_routing.build_intention_model (gated_add),
    same precedence: static -> scene_star -> flow -> pose -> scene. Change both together."""
    if not spec or not spec.get('active'):
        return None
    if key in STATIC_PACK_KEYS or key == 'static_attrs':
        return None
    if spec['star'] and key in GROUP_SCENE_KEYS:
        return 'scene_star'
    groups = spec['groups']
    if 'flow' in groups and key.startswith('flow_') and key != 'flow_dense':
        return 'flow_group'
    if 'pose' in groups and key.startswith('pose'):
        return 'pose_group'
    if 'scene' in groups and not spec['star'] and key in GROUP_SCENE_KEYS:
        return 'scene_group'
    return None


def _pick_pack_members(pack, members):
    """members: [(key, width)]. Enter keeps the pack. 't' opens the old trim list."""
    names = ','.join(key for key, _width in members)
    print('\n[%s] ONE branch. Inside: %s' % (pack, names), flush=True)
    print('  Enter keeps the whole pack. Type t only if you want to drop a member.', flush=True)
    raw = input('[%s] [default: keep pack]: ' % pack).strip().lower()
    if raw not in ('t', 'trim'):
        print('[%s] kept as one branch: %s' % (pack, names), flush=True)
        return [key for key, _width in members]
    print('[%s] trim. These numbers are members of the same branch, not new branches.' % pack, flush=True)
    for j, (key, width) in enumerate(members, start=1):
        print('  [%d] %s (%d numbers)' % (j, key, width), flush=True)
    while True:
        raw = input('[%s] members to keep, comma-separated: ' % pack).strip()
        try:
            idxs = [int(x.strip()) for x in raw.split(',') if x.strip() != '']
        except ValueError:
            print(' ! enter numbers separated by commas.', flush=True)
            continue
        if not idxs or any(j < 1 or j > len(members) for j in idxs):
            print(' ! each index must be 1..%d.' % len(members), flush=True)
            continue
        kept = [members[j - 1][0] for j in sorted(set(idxs))]
        print('[%s] kept %s' % (pack, kept), flush=True)
        return kept


def interactive_pick_sidewalk_rel():
    """Append-only sidewalk relation. Default n leaves every existing vector unchanged."""
    print('\n[sidewalk_rel] relation_to_sidewalk is not Scene-STGCN.', flush=True)
    print('  Scene-STGCN concatenates a class one-hot onto each object node, then runs an ST-Graph.', flush=True)
    print('  Here the class is already the column index of scene_critical (sidewalk / light / sign).', flush=True)
    print('  A constant class vector on the whole summary would add no information.', flush=True)
    print('  This question only appends 4 numbers. scene (24) and scene_critical (16) are not edited.', flush=True)
    print('  Dim 0 overlaps scene_critical dim 12 (that one is a full-map distance; this one is local and unsigned).', flush=True)
    print('  The new number is dim 1: cosine of the ankle step with the direction away from the nearest sidewalk pixel.', flush=True)
    print('  [n] add nothing  <-- default. Leave this on n inside branch_sweep.', flush=True)
    print('  [s] new key sidewalk_rel (4). Pick it as its own branch so aux AUC is visible.', flush=True)
    print('  [p] same as s, plus scene_critical_sw = concat copy, width 20. Original 16-d key stays.', flush=True)
    while True:
        raw = input('[sidewalk_rel] n/s/p [default: n]: ').strip().lower()
        if raw in ('', 'n', 'no'):
            print('[sidewalk_rel] off. No new key.', flush=True)
            return 'n'
        if raw in ('s', 'p'):
            print('[sidewalk_rel] mode=%s. Do not compare this run with the 12-arm sweep as if the menu indices were the same.' % raw, flush=True)
            return raw
        print('  ! enter n, s or p.', flush=True)

def interactive_pick_decoder_features(beh_seq, use_visual=True):
    feature_stds = print_feature_diagnostics(beh_seq)
    skip = {
        'image', 'images', 'ped_id', 'pid', 'bbox', BBOX_BRANCH,
        'intention_binary', 'intention_prob', 'intention_3class',
    }
    leaky = {'obd_speed', 'gps_speed',
             'intention_prob_node', 'crossing_node',
             'crossing_point_node', 'critical_point_node', 'exp_start_point_node'}
    human_labels = {'look', 'action', 'gesture', 'cross'}
    redundant = {'center'}
    hints = {
        'sidewalk_rel': ' -- 4-d append-only. Does not replace scene_critical. Dim 0 is unsigned and local',
        'scene_critical_sw': ' -- 20-d copy. scene_critical still exists. Do not select both',
        'pose_critical': ' -- 16 body ratios from COCO joints; not a sitting/phone label',
        'flow_critical': ' -- 8 leg-vs-torso flow relations; not an action label',
        'scene_critical': ' -- 16 relations to sidewalk / light / sign',
        'age_node': ' -- age group one-hot (child/young/adult/senior); static, human annotation',
        'gender_node': ' -- gender one-hot (n/a/female/male); static, human annotation',
        'intersection_node': ' -- intersection type one-hot; static, human annotation',
        'designated_node': ' -- designated crossing flag; static, human annotation',
        'signalized_node': ' -- signalized type one-hot; static, human annotation',
        'traffic_direction_node': ' -- one-way / two-way; static, human annotation',
        'num_lanes_node': ' -- number of lanes; static, human annotation',
        'group_size_node': ' -- group size; static, human annotation',
        'motion_direction_node': ' -- whole-track annotation, may describe frames after the window',
        'cw_node': ' -- ORACLE: closest annotated crosswalk, current frame',
        'tl_node': ' -- ORACLE: closest annotated traffic light + lamp state; not with light_color',
        'agent_rel': (' -- ORACLE 24-d relations. Own branch. Does not replace cw_node or tl_node. '
                      'Ego speed is same-frame OBD, not a future label'),
        'motion_rel': (' -- ORACLE-derived (uses cw_node/tl_node): velocity and flow_res projected onto '
                       'cw/tl direction. Not Scene-STGCN. Zero if cw_node and tl_node were not selected'),
        'tte': ' -- *** LEAKAGE *** frames until the critical point (future). Ablation only',
    }
    spec = beh_seq.get('_menu_groups') or {}

    def row_note(key):
        if key == BBOX_BRANCH:
            note = " -- separate copy of the raw bbox, its own parallel branch (scaling asked next)"
        elif key == 'static_attrs':
            note = (" -- ONE static vector. scene-prior, not motion. "
                    "specificity risk at crossing-like intersections; little recall from age/gender")
        elif key in leaky:
            note = " -- *** LEAKAGE *** (ego speed, label or future timing): do not use for the paper comparison"
        elif key in human_labels:
            note = " -- human annotation, NOT available at deployment, NOT comparable to the paper"
        elif key in redundant:
            note = " -- derived from bbox, redundant"
        elif key in hints:
            note = hints[key]
        else:
            note = ""
        effect = FEATURE_EFFECT.get(key)
        if effect:
            note = note + " | effect: " + effect
        return note

    options = []
    static_rows = []
    for key, value in beh_seq.items():
        if key in skip or str(key).startswith('_'):
            continue
        if not isinstance(value, (list, tuple)) or len(value) == 0:
            continue
        arr = np.asarray(value[0])
        if arr.size == 0 or not np.issubdtype(arr.dtype, np.number):
            continue
        width = int(arr.shape[-1]) if arr.ndim >= 2 else 1
        if key in STATIC_PACK_KEYS:
            static_rows.append((key, width))
        else:
            options.append((key, width))

    pack_static = False
    if len(static_rows) >= 1:
        member_label = ','.join(key[:-5] if key.endswith('_node') else key
                                for key, _width in static_rows)
        print('\n[static_pack] constant attributes attached: %s' % member_label, flush=True)
        print('    These do not change inside a track.', flush=True)
        print('    Likely effect: specificity of non-crossers at the same intersection can fall.', flush=True)
        print('    Unlikely effect: recall from body motion. Age is weak. signalized/intersection are scene priors.', flush=True)
        print('    [y] one decoder row static(%s)' % member_label, flush=True)
        print('    [n] one row per attribute  <-- default', flush=True)
        pack_raw = input('[static_pack] y/n [default: n]: ').strip().lower()
        pack_static = pack_raw in ('y', 'yes')
        if pack_static:
            beh_seq['_static_pack_names'] = [key for key, _width in static_rows]
            total = sum(width for _key, width in static_rows)
            label = 'static(%s)' % ','.join(
                key[:-5] if key.endswith('_node') else key for key, _width in static_rows)
            options.append(('static_attrs', total, label))
            print('[static_pack] decoder menu will offer one row: %s width=%d' % (label, total), flush=True)
        else:
            options.extend(static_rows)
            beh_seq.pop('_static_pack_names', None)

    # Always last, so the numbers of the existing features never move.
    options.append((BBOX_BRANCH, 4))

    # One menu row per option, except that gated_add packs become ONE row each.
    rows, packs = [], {}
    for row in options:
        key, width = row[0], row[1]
        shown = row[2] if len(row) == 3 else key
        pack = menu_group_of(key, spec)
        if pack is None:
            rows.append({'keys': [key], 'width': width, 'shown': shown, 'members': None})
        elif pack in packs:
            packs[pack]['keys'].append(key)
            packs[pack]['width'] += width
            packs[pack]['members'].append((key, width))
        else:
            packs[pack] = {'keys': [key], 'width': width, 'shown': pack, 'members': [(key, width)]}
            rows.append(packs[pack])
    for pack_row in packs.values():
        if len(pack_row['members']) == 1:
            pack_row['members'] = None
            pack_row['shown'] = pack_row['keys'][0]

    if use_visual:
        header = "[decoder_features] decoder input = bbox (always) + optional extras:"
        bbox_label = "bbox only (raw bbox, 4 numbers; plus VGG16 context)"
    else:
        header = "[decoder_features] NO-VGG mode: bbox (always) + optional extras (none need VGG16):"
        bbox_label = "bbox only (raw bbox, 4 numbers; NO VGG16)"
    if 'intention_3class' in beh_seq:
        print('[warning] intention_3class is the 3-class LABEL, a one-hot of intention_prob.', flush=True)
        print('          It is not offered as a decoder feature. Feeding it to the LSTM is label leakage.', flush=True)
        print('          The large class gap is the answer itself, not a useful cue.', flush=True)
    print('\n[effect] notes are mechanisms, not promised gains.', flush=True)
    print('    motion: may help recall if the body or flow actually changes.', flush=True)
    print('    scene-prior: constant on the track; can hurt specificity at that place.', flush=True)
    print('    oracle: ground-truth box of this frame. Strong correlate, not a deployed sensor.', flush=True)
    print(f"\n{header}", flush=True)

    if spec:
        names = ', '.join(spec['groups'] + (['scene_star'] if spec['star'] else []))
        if not spec['active']:
            print("[grouping] OFF (branch_mode=%s, branch_group_mode=%s): one row and one branch per feature."
                  % (spec['branch_mode'], spec['group_mode']), flush=True)
        elif any(r['members'] for r in rows):
            print("[grouping] ON (%s). A pack is ONE row and ONE LSTM branch. Picking it selects all "
                  "members; you can trim the member list right after." % names, flush=True)
        else:
            print("[grouping] ON (%s) but no group has two or more features on the tracks "
                  "(is that offline family loaded?). Nothing to pack." % names, flush=True)

    print(f"  [0] {bbox_label} <-- default", flush=True)
    for i, row in enumerate(rows, start=1):
        if row['members']:
            print(f"  [{i}] +{row['shown']} ({row['width']} numbers per frame) "
                  f"-- PACK of {len(row['members'])}: ONE LSTM branch '{row['shown']}'", flush=True)
            for key, width in row['members']:
                print(f"        - {key} ({width}){row_note(key)}", flush=True)
        else:
            key = row['keys'][0]
            print(f"  [{i}] +{row['shown']} ({row['width']} numbers per frame){row_note(key)}", flush=True)

    while True:
        raw = input("[decoder_features] extra indices, comma-separated (e.g. 1,3) [default: 0]: ").strip()
        if raw == '' or raw == '0':
            picked = []
            break
        try:
            idxs = [int(x.strip()) for x in raw.split(',') if x.strip() != '']
        except ValueError:
            print(" ! enter numbers separated by commas, or 0.", flush=True)
            continue
        if not idxs or any(i < 0 or i > len(rows) for i in idxs):
            print(f" ! each index must be 0..{len(rows)}.", flush=True)
            continue
        if 0 in idxs and len(idxs) > 1:
            print(" ! 0 means 'no extras'. Pick it alone, or pick extras without 0.", flush=True)
            continue
        picked = list(dict.fromkeys(idxs))
        break

    extras = []
    for i in picked:
        row = rows[i - 1]
        if row['members']:
            extras.extend(_pick_pack_members(row['shown'], row['members']))
        else:
            extras.extend(row['keys'])

    chosen = ['bbox'] + extras
    print(f"[config] decoder_input_type = {chosen}")
    if spec.get('active'):
        for pack in ('flow_group', 'pose_group', 'scene_group', 'scene_star'):
            members = [k for k in extras if menu_group_of(k, spec) == pack]
            if pack == 'scene_star' and members:
                print(f"[config] scene_star: one star branch over {members}")
            elif len(members) >= 2:
                print(f"[config] {pack}: ONE LSTM over {members}")
            elif len(members) == 1:
                print(f"[config] {pack}: only {members[0]} selected -> ordinary branch '{members[0]}'")
        singles = [k for k in extras if menu_group_of(k, spec) is None
                   and k not in STATIC_PACK_KEYS and k != 'static_attrs']
        if singles:
            print(f"[config] own branch each (the model never groups these): {singles}")
    return chosen, feature_stds
    
def interactive_pick_feature_norms(decoder_features, global_default='none', feature_stds=None,
                                   menu_spec=None):
    """One scaling question per branch.

    A gated_add pack is one question. The chosen scale is copied onto every
    member column, because those columns are concatenated before one LSTM.
    """
    extras = [f for f in decoder_features if f != 'bbox']
    norms = {}
    if not extras:
        return norms
    feature_stds = feature_stds or {}
    spec = menu_spec or {}
    units = []
    used = set()
    for key in extras:
        if key in used:
            continue
        pack = menu_group_of(key, spec)
        if pack:
            members = [k for k in extras if menu_group_of(k, spec) == pack]
        else:
            members = [key]
        for member in members:
            used.add(member)
        units.append((pack or key, members))

    print('\n[feature_norm] one scale per branch. A pack is not asked once per column.', flush=True)
    for label, members in units:
        stds = [feature_stds[m] for m in members if m in feature_stds]
        std_txt = '' if not stds else '  [member std %.4f..%.4f]' % (min(stds), max(stds))
        if members == ['bbox_branch']:
            choices = [
                ('none', 'raw pixels, no transform'),
                ('bbox_style', 'same log-ratio transform as the main bbox'),
                ('zscore', 'z-score with train statistics'),
                ('custom', 'multiply by a number you type'),
            ]
            default_idx = 0
        else:
            choices = [
                ('none', 'leave values as they are'),
                ('zscore', 'z-score with train statistics'),
                ('x5', 'multiply by 5'),
                ('x10', 'multiply by 10'),
                ('x20', 'multiply by 20'),
                ('x50', 'multiply by 50'),
                ('x100', 'multiply by 100'),
                ('custom', 'multiply by a number you type'),
            ]
            blocked = any(m in NO_ZSCORE_KEYS for m in members)
            default_idx = 0 if blocked or global_default != 'zscore' else 1
        shown = label if len(members) == 1 else '%s (%s)' % (label, ','.join(members))
        print('  %s%s' % (shown, std_txt), flush=True)
        if len(members) > 1:
            print('    this scale is copied onto every member of the one LSTM.', flush=True)
        for i, (name, desc) in enumerate(choices):
            mark = '  <-- default' if i == default_idx else ''
            print('    [%d] %s: %s%s' % (i, name, desc, mark), flush=True)
        while True:
            raw = input('  [%s] 0..%d [default: %d]: ' % (label, len(choices) - 1, default_idx)).strip()
            if raw == '':
                idx = default_idx
                break
            if raw.isdigit() and int(raw) < len(choices):
                idx = int(raw)
                break
            print('  ! enter 0..%d.' % (len(choices) - 1), flush=True)
        chosen = choices[idx][0]
        if chosen == 'custom':
            while True:
                num_raw = input('    multiplier for %s: ' % label).strip()
                try:
                    factor = float(num_raw)
                except ValueError:
                    print('    ! enter a number.', flush=True)
                    continue
                if factor == 0:
                    print('    ! zero is not allowed.', flush=True)
                    continue
                chosen = 'x%s' % factor
                break
        for member in members:
            norms[member] = chosen
        print('[feature_norm] %s -> %s on %s' % (label, chosen, members), flush=True)
    print('[config] feature_norm = %s' % norms, flush=True)
    return norms

    
def interactive_pick_use_visual():
    print("\n[use_visual] does the model need image context?", flush=True)
    print("  [n] no  -- no extractor. Decoder only (bbox, velocity, annotations, offline pose/scene/flow).", flush=True)
    print("  [y] yes -- a frozen extractor feeds the ConvLSTM. The next question picks which one.  <-- default", flush=True)
    while True:
        raw = input("[use_visual] y/n [default: y]: ").strip().lower()
        if raw in ('', 'y', 'yes'):
            return True
        if raw in ('n', 'no'):
            return False
        print("  ! enter y or n.", flush=True)


def interactive_pick_backbone(default='vgg16'):
    """Asked only when use_visual is True. ConvLSTM still sees 7x7x512 after a 1x1 if needed."""
    options = [
        ('vgg16', 'cached map (7, 7, 512). Same cache as previous runs.'),
        ('resnet50', 'cached map (7, 7, 2048), then a trainable 1x1 to 512. New cache.'),
        ('vit_b16', 'ViT-B/16 tokens pooled to (7, 7, 768), then a trainable 1x1 to 512. Needs torch and torchvision.'),
    ]
    print("\n[backbone] frozen extractor:", flush=True)
    for i, (name, text) in enumerate(options):
        mark = "  <-- default" if name == default else ""
        print(f"  [{i}] {name}: {text}{mark}", flush=True)
    while True:
        raw = input("[backbone] 0/1/2 [default 0]: ").strip()
        if raw == '':
            return default
        if raw in ('0', '1', '2'):
            return options[int(raw)][0]
        print("  ! enter 0, 1 or 2.", flush=True)

def print_feature_diagnostics(beh_seq):
    """Print numeric health of every feature; class gap uses one label per track."""
    print("\n[feature check] numeric / empty / class gap:", flush=True)
    stds = {}
    y_all = []
    for t in beh_seq.get('intention_binary', []):
        t = np.asarray(t).ravel()
        y_all.append(int(t[0]) if t.size else -1)
    y_all = np.asarray(y_all, dtype=int)
    skip = {
        'image', 'images', 'ped_id', 'pid',
        'intention_binary', 'intention_prob', 'intention_3class',
    }

    ranked = []
    for name, tracks in beh_seq.items():
        if name in skip or not isinstance(tracks, (list, tuple)):
            continue
        rows, y_kept = [], []
        bad = empty = 0
        for i, tr in enumerate(tracks):
            arr = np.asarray(tr)
            if arr.dtype == object:
                bad += 1
                continue
            a = np.asarray(arr, dtype=float)
            if a.size == 0:
                empty += 1
                continue
            rows.append(a.reshape(a.shape[0], -1).mean(axis=0))
            if i < len(y_all):
                y_kept.append(y_all[i])
        if not rows:
            print(f"  {name}: NOT numeric or empty", flush=True)
            continue
        m = np.vstack(rows)
        y = np.asarray(y_kept, dtype=int)
        if len(y) == m.shape[0] and (y == 1).any() and (y == 0).any():
            gap = float(np.max(np.abs(m[y == 1].mean(0) - m[y == 0].mean(0))))
        else:
            gap = float('nan')
        feat_std = float(m.std())
        stds[name] = feat_std
        print(f"  {name}: dim={m.shape[1]} empty={empty} nonnumeric={bad} "
              f"nan={np.isnan(m).mean():.3f} "
              f"zero_rows={(np.abs(m).sum(1) == 0).mean():.3f} "
              f"std={feat_std:.4f} max|mean_pos-mean_neg|={gap:.4f}", flush=True)
        ranked.append((gap, name, float((np.abs(m).sum(1) == 0).mean())))
    ranked.sort(key=lambda item: -1.0 if item[0] != item[0] else -item[0])
    oracle = {'cw_node', 'tl_node', 'pd_node', 'vh_node', 'st_node', 'sg_node', 'motion_rel', 'agent_rel'}
    static_prior = {'age_node', 'gender_node', 'intersection_node', 'signalized_node',
                    'traffic_direction_node', 'num_lanes_node', 'static_attrs',
                    'designated_node', 'group_size_node'}
    print('\n[useful] rank by class gap on TRAIN tracks. Gap is not aux AUC and not test AUC.', flush=True)
    print('[useful] A lower decision threshold raises recall and cuts specificity. It is not a feature.', flush=True)
    print(f"{'feature':<22}{'gap':>8}  {'zero':>6}  reading", flush=True)
    for gap, name, zero_frac in ranked[:15]:
        if gap != gap:
            reading = 'no class split'
        elif name in oracle and gap >= 0.2:
            reading = 'oracle/presence. Agreement can rise; specificity at that place can fall'
        elif name in static_prior and gap >= 0.2:
            reading = 'constant scene prior. Specificity risk, not within-track recall'
        elif gap < 0.05:
            reading = 'class means almost equal. Not a recall feature'
        elif name.startswith('pose') or name.startswith('flow') or name == 'velocity':
            reading = 'motion. Keep only if its later val aux AUC is above 0.60'
        else:
            reading = 'separates track labels. Confirm with val aux AUC before keeping'
        gap_txt = '  nan' if gap != gap else '%8.4f' % gap
        print(f"{name:<22}{gap_txt}  {zero_frac:6.3f}  {reading}", flush=True)
    beh_seq['_class_gaps'] = {
        name: gap for gap, name, _zero in ranked if gap == gap}
    return stds
def interactive_pick_eval_every(default_idx=1):
    """Asks how often the FULL train/test metrics are computed during training.

    Returns an int N (compute at epoch 1 and every N-th epoch) or None (never).
    Val metrics are computed EVERY epoch regardless, because val_auc is needed
    by EarlyStopping / ModelCheckpoint / ReduceLROnPlateau.
    """
    OPTIONS = [
        ('every epoch', 1),
        ('every 5 epochs', 5),
        ('every 10 epochs', 10),
        ('custom N', 'custom'),
        ('never (train/test full metrics off; val still every epoch)', None),
    ]
    print("\n[eval_every] how often to compute full train/test metrics during training:", flush=True)
    for i, (label, _) in enumerate(OPTIONS):
        marker = "  <-- default" if i == default_idx else ""
        print(f"  [{i}] {label}{marker}", flush=True)

    while True:
        raw = input(f"[eval_every] enter a number from the list above [default: {default_idx}]: ").strip()
        idx = default_idx if raw == '' else (int(raw) if raw.isdigit() else -1)
        if not (0 <= idx < len(OPTIONS)):
            print(f"  ! please enter a number 0-{len(OPTIONS) - 1}.", flush=True)
            continue
        value = OPTIONS[idx][1]
        if value == 'custom':
            n_raw = input("  [eval_every] N (positive integer): ").strip()
            if not n_raw.isdigit() or int(n_raw) < 1:
                print("  ! N must be a positive integer.", flush=True)
                continue
            value = int(n_raw)
        return value

def interactive_pick_final_splits():
    """Which splits the best checkpoint is run on after training.

    Val metrics during training are unchanged. Default is test only.
    Choosing test only skips the val threshold sweep, because that sweep
    needs val labels. Choice 3 scores validation only, for model selection.
    That validation number must not be reported as the paper test number.
    """
    print('\n[final_eval] after training, run the best checkpoint on:', flush=True)
    print('  [0] test only  <-- default. No train pass, no val pass, no F1 sweep.', flush=True)
    print('  [1] val and test. Threshold is chosen on val, then applied to both.', flush=True)
    print('  [2] train, val and test. The old three tables.', flush=True)
    print('  [3] val only. For choosing a model. Do not report it as the test result.', flush=True)
    choices = {
        '': ('test',), '0': ('test',),
        '1': ('val', 'test'),
        '2': ('train', 'val', 'test'),
        '3': ('val',),
    }
    while True:
        raw = input('[final_eval] 0, 1, 2 or 3 [default: 0]: ').strip()
        if raw in choices:
            picked = choices[raw]
            break
        print('  ! enter 0, 1, 2 or 3.', flush=True)
    print('[config] FINAL_SPLITS = %s' % (list(picked),), flush=True)
    if picked == ('val',):
        print('[final_eval] val only. Use it to choose a model. '
              'Do not report this number as the paper test result.', flush=True)
    elif 'val' not in picked:
        print('[final_eval] F1 threshold will stay 0.5. A sweep on test would leak.', flush=True)
    return picked

def print_summary_selected(title, note, metrics_by_split, order=('train', 'val', 'test')):
    """Print only the splits that were actually evaluated."""
    present = [name for name in order if metrics_by_split.get(name)]
    print('\n' + '=' * 70)
    print(title)
    if note:
        print(note)
    print('=' * 70)
    if not present:
        print('(no split evaluated)')
        return
    print(f"{'metric':>18s}" + ''.join(f'  {name:>10s}' for name in present))
    keys = []
    for name in present:
        for key, value in metrics_by_split[name].items():
            if isinstance(value, float) and key not in keys:
                keys.append(key)
    for key in keys:
        cells = []
        for name in present:
            value = metrics_by_split[name].get(key)
            cells.append(f'{value:10.4f}' if isinstance(value, float) else f'{"":>10s}')
        print(f'{key:>18s}  ' + '  '.join(cells))

def print_branch_usefulness(saved, class_gaps=None):
    """Rank residual branches by how much they helped generalization.

    Reads epoch_metrics.json (aux AUC) and attention_log.json (gate open
    fraction) that training already writes. Does not change any existing print.
    class_gaps: optional dict {feature_name: gap} from print_feature_diagnostics.
    """
    import json
    import os
    metrics_path = os.path.join(saved, 'epoch_metrics.json')
    gates_path = os.path.join(saved, 'attention_log.json')
    if not os.path.isfile(metrics_path):
        print('[usefulness] epoch_metrics.json missing; skipped.')
        return
    with open(metrics_path, encoding='utf-8') as fid:
        rows = json.load(fid)
    if not rows:
        print('[usefulness] no epoch rows; skipped.')
        return
    best = max(rows, key=lambda r: r.get('val_roc_auc') or r.get('val_auc') or -1.0)
    epoch = best.get('epoch')
    print('\n[usefulness] best epoch %s  val_auc=%.4f' % (
        epoch, best.get('val_roc_auc') or best.get('val_auc') or float('nan')))
    print('[usefulness] aux AUC is the branch head alone. Gate open is the fraction '
          'of val windows with sigmoid > 0.5. Neither is the fused model AUC.')
    aux = {k[len('val_auc_'):]: v for k, v in best.items()
           if k.startswith('val_auc_') and isinstance(v, (int, float))}
    gates = {}
    if os.path.isfile(gates_path):
        with open(gates_path, encoding='utf-8') as fid:
            att = json.load(fid)
        for rec in att:
            if rec.get('epoch') == epoch and rec.get('kind') == 'gate':
                for name, open_share in zip(rec.get('names', []), rec.get('open_share', [])):
                    gates[name] = open_share
    class_gaps = class_gaps or {}
    def _bare(name):
        return name[4:] if name.startswith('aux_') else name

    def _open(name):
        bare = _bare(name)
        if name in gates:
            return gates[name]
        if bare in gates:
            return gates[bare]
        return None

    def _gap(name):
        bare = _bare(name)
        for key in (name, bare):
            if key in class_gaps and class_gaps[key] == class_gaps[key]:
                return class_gaps[key]
        if bare == 'core_bbox_visual' and 'bbox' in class_gaps:
            return class_gaps['bbox']
        if 'star' in bare:
            vals = [class_gaps[k] for k in ('cw_node', 'tl_node') if k in class_gaps]
            if vals:
                return max(vals)
        return None

    ranked = sorted(aux.items(), key=lambda kv: -kv[1])
    print(f"{'branch':<22}{'aux_auc':>9}{'gate_open':>11}{'gap':>8}  verdict")
    print('[usefulness] gap is max |mean_pos-mean_neg| on TRAIN before z-score. '
          'Units differ across features. It is not AUC.')
    for name, auc in ranked:
        bare = _bare(name)
        open_share = _open(name)
        gap = _gap(name)
        open_txt = '   n/a' if open_share is None else '%11.3f' % open_share
        gap_txt = '   n/a' if gap is None else '%8.3f' % gap
        if auc != auc:
            verdict = 'no score'
        elif bare == 'core_bbox_visual':
            verdict = 'CORE BASE (always added; aux head is not the fused model)'
        elif open_share is None:
            verdict = 'NO GATE LOG'
        elif auc < 0.55 and open_share < 0.2:
            verdict = 'IGNORED (near chance, gate closed)'
        elif auc < 0.55:
            verdict = 'NOISE (near chance, gate open)'
        elif open_share < 0.2:
            verdict = 'UNUSED (signal present, gate closed)'
        elif bare in ('scene_star', 'cw_node', 'tl_node') or 'star' in bare:
            verdict = 'USED (oracle presence; specificity risk)'
        else:
            verdict = 'USED'
        print(f"{name:<22}{auc:9.4f}{open_txt}{gap_txt}  {verdict}")
    print('[usefulness] IGNORED or NOISE branches can be dropped next run. '
          'UNUSED means the head saw the label but the gate did not pass it. '
          'NOISE still adds its residual. CORE BASE is the residual base, not a failed gate.')

def bootstrap_auc_by_group(y_true, y_prob, groups, n_boot=1000, seed=42):
    """
    Cluster bootstrap of ROC-AUC: resamples whole pedestrians (groups),
    not individual tracks, because tracks of the same ped_id are
    correlated and plain row-bootstrap gives over-optimistic intervals.

    y_true, y_prob, groups: 1-D arrays of equal length N
        (one entry per track; groups = ped_id string per track).
    Returns (auc_point, ci_low, ci_high) with a 95% percentile interval.
    """
    import numpy as np
    from sklearn.metrics import roc_auc_score

    y_true = np.asarray(y_true).ravel()
    y_prob = np.asarray(y_prob).ravel()
    groups = np.asarray(groups)
    uniq = np.unique(groups)
    idx_by_group = {g: np.where(groups == g)[0] for g in uniq}

    point = roc_auc_score(y_true, y_prob)
    rng = np.random.default_rng(seed)
    aucs = []
    for _ in range(n_boot):
        picked = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([idx_by_group[g] for g in picked])
        if len(np.unique(y_true[idx])) < 2:
            continue  # resample contained a single class, AUC undefined
        aucs.append(roc_auc_score(y_true[idx], y_prob[idx]))
    lo, hi = np.percentile(aucs, [2.5, 97.5])
    return float(point), float(lo), float(hi)


def print_per_set_auc(y_true, y_prob, ped_ids, set_ids, n_boot=1000):
    """
    Prints ROC-AUC (with 95% ped_id-cluster bootstrap CI) for the whole
    split and separately for each set (e.g. set05 vs set06).
    All four arguments are 1-D arrays aligned per track.
    """
    import numpy as np
    y_true = np.asarray(y_true); y_prob = np.asarray(y_prob)
    ped_ids = np.asarray(ped_ids); set_ids = np.asarray(set_ids)

    print(f"{'subset':<10}{'n_tracks':>10}{'n_pos':>8}{'n_neg':>8}{'AUC':>8}   95% CI")
    for name, mask in [('ALL', np.ones(len(y_true), bool))] + \
                      [(str(s), set_ids == s) for s in np.unique(set_ids)]:
        yt = y_true[mask]
        if len(np.unique(yt)) < 2:
            print(f"{name:<10}{mask.sum():>10}  only one class -> AUC undefined")
            continue
        auc, lo, hi = bootstrap_auc_by_group(yt, y_prob[mask], ped_ids[mask], n_boot=n_boot)
        print(f"{name:<10}{mask.sum():>10}{int((yt == 1).sum()):>8}{int((yt == 0).sum()):>8}"
              f"{auc:>8.3f}   [{lo:.3f}, {hi:.3f}]")
              
def save_choices_json(run_dir, choices):
    """Writes every interactive choice of this run to <run_dir>/choices.json."""
    path = os.path.join(run_dir, 'choices.json')
    with open(path, 'w', encoding='utf-8') as fid:
        json.dump(choices, fid, indent=2, default=str)
    print(f"[choices] saved to {path}")

def interactive_pick_normalize_bbox(default=True):
    """Chooses whether decoder bbox columns (0:4) are re-parametrised.
    See PIEIntent._normalize_decoder_bbox for the exact transform."""
    print("\n[normalize_bbox] decoder bbox representation:", flush=True)
    print("  [0] raw pixels (x1, y1, x2, y2). Same as earlier runs; large values saturate the gates", flush=True)
    print("  [1] centre-x/W, ground-y/H, log(h/H)/5, log(w/W)/5. Keeps size and ground-position cues", flush=True)
    default_idx = 1 if default else 0
    print(f"  (default: [{default_idx}])", flush=True)
    while True:
        raw = input(f"[normalize_bbox] 0/1 [default: {default_idx}]: ").strip()
        if raw == '':
            return default
        if raw in ('0', '1'):
            return raw == '1'
        print("  ! enter 0 or 1.", flush=True)

def interactive_pick_offline_features(default='all'):
    """Which offline-extracted feature families to load. Unselected ones are never read from disk.

    Returns a list drawn from ['pose', 'scene', 'flow'] ([] = none).
    Enter keeps the old behaviour (everything is loaded).
    """
    families = [
        ('pose',  'YOLO keypoints (extra/pose)'),
        ('scene', 'SegFormer label maps -> 24-d scene vector (extra/scene)'),
        ('flow',  'optical flow summaries (extra/flow)'),
    ]
    print("\n[offline_features] use the features you processed offline?", flush=True)
    print("  [n] none  -- no disk reads at all (fastest; bbox / velocity / annotation features only)", flush=True)
    print("  [a] all", flush=True)
    for i, (name, text) in enumerate(families):
        print(f"  [{i}] {name}: {text}", flush=True)
    print(f"  Enter comma-separated indices (e.g. 0,2), 'a' or 'n'. [default: {default}]", flush=True)
    while True:
        raw = input("[offline_features]: ").strip().lower() or default
        if raw in ('n', 'none'):
            return []
        if raw in ('a', 'all'):
            return [f for f, _ in families]
        try:
            idx = [int(x) for x in raw.split(',') if x.strip() != '']
        except ValueError:
            print("  ! enter indices, 'a' or 'n'.", flush=True)
            continue
        if not idx or any(i < 0 or i >= len(families) for i in idx):
            print(f"  ! indices must be 0..{len(families) - 1}.", flush=True)
            continue
        return [families[i][0] for i in dict.fromkeys(idx)]


def interactive_pick_flow_representation(architecture, branch_mode):
    """summary keeps the current 8-d path. dense uses crop_full maps."""
    allowed = architecture in ('branchattn', 'branchattn_temporal') and branch_mode in (
        'static_pool', 'core_plus_extras', 'gated_add')
    print('\n[flow_representation] how should optical flow enter the model?', flush=True)
    print('  [0] summary  -- current flow_* vectors, including the 8-d flow_critical  <-- default', flush=True)
    print('  [1] dense    -- resize saved crop_full maps to 32x32 and encode that field', flush=True)
    print('      The 8-d summary is not attached. Pose, scene, bbox and VGG stay as selected.', flush=True)
    print('      This is not Kinetics I3D and not the action-prediction AUC.', flush=True)
    print('      Read aux AUC of flow_dense. The main AUC is not a flow-only result.', flush=True)
    if not allowed:
        print('  dense needs branchattn or branchattn_temporal, and a per-branch fusion.', flush=True)
        print('  temporal_concat, pie_convlstm and decoder_only keep the summary.', flush=True)
        print('[config] FLOW_REPRESENTATION = summary', flush=True)
        return 'summary'
    while True:
        raw = input('[flow_representation] 0/1 [default: 0]: ').strip()
        if raw in ('', '0'):
            print('[config] FLOW_REPRESENTATION = summary', flush=True)
            return 'summary'
        if raw == '1':
            print('[config] FLOW_REPRESENTATION = dense', flush=True)
            return 'dense'
        print('  ! enter 0 or 1.', flush=True)

def interactive_pick_zero_decoder_bbox(use_visual=True):
    """Normal run, or visual-only diagnostic: decoder bbox columns (and bbox_branch) set to 0.
    Without VGG16 there is no input left, so zeroing is refused."""
    if not use_visual:
        print("\n[bbox_mode] use_visual=False: zeroing bbox would leave no input. Using normal bbox.", flush=True)
        return False
    print("\n[bbox_mode] decoder bbox columns:", flush=True)
    print("  [0] normal: bbox used as selected  <-- default", flush=True)
    print("  [1] zero: bbox columns = 0 (visual-only diagnostic; bbox_branch is zeroed too)", flush=True)
    print("      note: the VGG crop is still cut around the person, so it still encodes position and size", flush=True)
    while True:
        raw = input("[bbox_mode] 0/1 [default: 0]: ").strip()
        if raw in ('', '0'):
            return False
        if raw == '1':
            return True
        print("  ! enter 0 or 1.", flush=True)

def interactive_pick_visual_norm():
    """Asks whether the cached VGG16 conv5 maps are standardized per channel
    (train statistics) before they enter the ConvLSTM. Default: no."""
    print("\n[visual_norm] standardize VGG16 conv5 maps per channel before the ConvLSTM?", flush=True)
    print("  [n] no  -- raw VGG16 activations, as cached  <-- default", flush=True)
    print("  [y] yes -- (x - mean_train) / std_train per channel; statistics from TRAIN only", flush=True)
    while True:
        raw = input("[visual_norm] y/n [default: n]: ").strip().lower()
        if raw in ('', 'n', 'no'):
            return False
        if raw in ('y', 'yes'):
            return True
        print("  ! enter y or n.", flush=True)