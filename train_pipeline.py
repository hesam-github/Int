"""
train_pipeline.py

The body of train_pie_intent_tensorflow_gpu.py, moved out of the notebook.
The notebook keeps only HP and DATA_OPTS, then calls run_training_pipeline.

Nothing in the training order was changed, except:
  - stdout/stderr are restored after the run, and a second cell execution
    does not wrap Tee inside Tee
  - DATA_OPTS is copied, so the notebook dict is not mutated
  - batch_size is an explicit HP key
  - the overlap 0.5 pass passes feature_subset=<split name> to test_chunk
  - velocity is always attached; pose/scene/flow only if selected in the offline menu
  - use_visual=False skips VGG16 entirely (decoder-only model)
"""

import copy
import json
import os
import pickle
import sys
import time
import hashlib
import numpy as np

from focal_loss import weighted_binary_crossentropy
from log_mode import configure_tf_logging, is_full
from capacity_budget import interactive_pick_capacity, capacity_tag
from train_helpers import (
    ensure_split_seed,
    interactive_pick_seeds,
    Tee,
    PHASE_BALANCING,
    PHASE_BUILD_SEQUENCES,
    PHASE_CALIBRATION,
    PHASE_FULL_EVAL,
    PHASE_LOSS_FINALIZE,
    PHASE_RECOMPUTE_CALIBRATED,
    PHASE_TRAINING,
    apply_balancing_strategy,
    build_calibration_dict,
    build_data_split_tag,
    build_run_hyperparam_tag,
    build_short_run_tag,
    write_run_summary,
    interactive_pick_normalize_bbox,
    append_model_summary,
    build_split_sequences,
    compute_pos_weight_from_train,
    evaluate_split_full_metrics,
    evaluate_split_multiclass,
    find_best_threshold_by_f1,
    interactive_pick_pose_min_height,
    interactive_pick_use_visual,
    interactive_pick_use_visual,
    interactive_pick_backbone,
    interactive_pick_offline_features,
    interactive_pick_flow_representation,
    interactive_pick_balance_mode,
    interactive_pick_clip_mode,
    interactive_pick_data_split,
    interactive_pick_decoder_features,
    interactive_pick_eval_every,
    interactive_pick_final_splits,
    print_summary_selected,
    interactive_pick_feature_norms,
    save_choices_json,
    interactive_pick_log_mode,
    interactive_pick_loss_choice,
    interactive_pick_lstm_recurrent_activation,
    interactive_pick_monitor_metric,
    interactive_pick_new_run_name,
    interactive_pick_pose_scale,
    interactive_pick_extra_norm,
    interactive_pick_visual_norm,
    interactive_pick_feature_target,
    interactive_pick_fusion,
    interactive_pick_zero_decoder_bbox,
    interactive_pick_val_augment_mode,
    interactive_pick_weight_decay,
    interactive_pick_yes_no,
    load_ped_intents_pkl,
    recompute_split_metrics_at_threshold,
    print_best_epoch_summary,
    print_full_history_table,
    print_phase,
    print_summary_table,
    recompute_split_metrics_prior_corrected,
    recompute_split_metrics_custom,
    resolve_balance_mode_preset,
    menu_group_spec,
)
from visual_norm import confirm_visual_pipeline, visual_experiment_code
_CONSOLE = {}


def start_console_log(log_path):
    """Copy stdout/stderr into log_path. A previous redirect is undone first."""
    stop_console_log()
    fid = open(log_path, 'w', encoding='utf-8')
    _CONSOLE.update(stdout=sys.stdout, stderr=sys.stderr, file=fid)
    sys.stdout = Tee(sys.stdout, fid)
    sys.stderr = Tee(sys.stderr, fid)


def stop_console_log():
    if not _CONSOLE:
        return
    sys.stdout, sys.stderr = _CONSOLE['stdout'], _CONSOLE['stderr']
    _CONSOLE['file'].close()
    _CONSOLE.clear()


def pick_run_options(hp):
    """Menus that do not need the tracks. Same order as the old script."""
    opts = {}
    opts['offline'] = interactive_pick_offline_features()
    print(f"[config] OFFLINE_FEATURES = {opts['offline']}")

    opts['use_visual'] = interactive_pick_use_visual()
    print(f"[config] USE_VISUAL = {opts['use_visual']}")
    if opts['use_visual']:
        opts['backbone'] = interactive_pick_backbone()
    else:
        opts['backbone'] = None
    print(f"[config] BACKBONE = {opts['backbone']}")

    from architecture_registry import (
        interactive_pick_architecture, get_architecture_config,
        interactive_pick_branch_mode, interactive_pick_branch_grouping,
    )
    if opts['use_visual']:
        opts['architecture'] = interactive_pick_architecture()
    else:
        opts['architecture'] = 'decoder_only'
        print("[config] use_visual=False -> architecture=decoder_only. "
              "No ConvLSTM menu. Folder is not pie_convlstm.")
    arch_cfg = get_architecture_config(opts['architecture'])
    print(f"[config] ARCHITECTURE = {opts['architecture']}")

    opts['branch_mode'] = None
    opts.update(branch_visual_encoder=None, branch_visual_hp={},
                branch_temporal_kind=None, branch_temporal_hp={}, branch_tag=None)
    opts['branch_group_mode'] = 'separate'
    opts['use_scene_graph'] = False
    if opts['architecture'] in ('branchattn', 'branchattn_temporal'):
        opts['branch_mode'] = interactive_pick_branch_mode()
        print(f"[config] BRANCH_MODE = {opts['branch_mode']}")
        if opts['branch_mode'] == 'gated_add':
            from architecture_registry import interactive_pick_branch_grouping
            opts['branch_group_mode'], opts['use_scene_graph'] = (
                interactive_pick_branch_grouping())
        from temporal_encoders import choose_branch_temporal_for_menu
        choose_branch_temporal_for_menu(opts, batch_size=hp['batch_size'])

    opts['temporal_encoder'] = None
    opts['temporal_hp'] = {}
    opts['temporal_fusion'] = 'pie_concat'
    if arch_cfg.get('use_temporal_menu', False):
        from temporal_encoders import choose_temporal_for_menu
        choose_temporal_for_menu(opts)

    opts['zero_decoder_bbox'] = interactive_pick_zero_decoder_bbox(opts['use_visual'])
    print(f"[config] ZERO_DECODER_BBOX = {opts['zero_decoder_bbox']}")

    temporal = opts['architecture'] == 'temporal_encoders'
    while True:
        opts['visual_norm'] = interactive_pick_visual_norm() if opts['use_visual'] else False
        print(f"[config] VISUAL_NORM = {opts['visual_norm']}")
        if opts['use_visual']:
            raw = input("[visual_percentile] use positive-percentile scaling (q=99, no center/clip)? [y/N]: ").strip().lower()
            opts['use_percentile'] = raw in ('y', 'yes')
        else:
            opts['use_percentile'] = False
        print(f"[config] USE_PERCENTILE = {opts['use_percentile']}")
        opts['capacity'] = (interactive_pick_capacity(ask_return_sequences=not temporal)
                            if opts['use_visual'] else None)
        print(f"[config] CAPACITY = {opts['capacity']}")
        if opts['use_visual'] and opts['architecture'] not in ('pie_convlstm', 'temporal_encoders'):
            print(f"[capacity] this budget is the PIE graph (ConvLSTM + one decoder LSTM). "
                  f"Architecture '{opts['architecture']}' has a different decoder; "
                  f"use the model summary for its parameter count.")
        if temporal and opts.get('capacity'):
            print("[capacity] the numeric budget assumes feature_routing padding=valid. "
                  "Option 8 keeps padding=same. Do not quote that total as the option-8 parameter count.")
            if opts['capacity'].get('encoder_reduce'):
                print("[capacity] encoder_reduce is applied only when option 8 still has a 7x7 map "
                      "(convlstm2d or convfact_*). SpatialStem encoders skip it and print that.")

        if not opts['use_visual'] or confirm_visual_pipeline(opts['visual_norm'], opts['capacity']):
            break
        print("[visual_pipeline] re-asking visual_norm and capacity.")

    opts['log_mode'] = interactive_pick_log_mode()
    opts['balance_mode'] = interactive_pick_balance_mode()
    opts['flow_representation'] = 'summary'
    if 'flow' in opts['offline'] and opts['balance_mode'] != 'augmentation':
        opts['flow_representation'] = interactive_pick_flow_representation(
            opts['architecture'], opts.get('branch_mode'))
    elif 'flow' in opts['offline']:
        print('[flow] augmentation mode cannot use dense flow. Representation stays summary, and summaries are still skipped.')
    print(f"[config] BALANCE_MODE = {opts['balance_mode']}")
    print(f"[config] FLOW_REPRESENTATION = {opts['flow_representation']}")

    opts['val_augment_mode'] = (interactive_pick_val_augment_mode()
                                if opts['balance_mode'] == 'augmentation' else None)
    if opts['val_augment_mode']:
        print(f"[config] VAL_AUGMENT_MODE = {opts['val_augment_mode']}")

    opts['monitor_metric'], opts['monitor_mode'] = interactive_pick_monitor_metric()
    print(f"[config] MONITOR_METRIC = {opts['monitor_metric']} (mode={opts['monitor_mode']})")

    print('\n--- label task ---')
    print('  [0] binary   intention_prob > 0.5                         <-- default')
    print('  [1] 3-class  same human probability, three equal bins')
    print('      0 if p<1/3 (no cross), 1 if p<2/3 (unsure), 2 otherwise (cross).')
    print('      Bins are Diving Deeper: p<1/3 no-cross, p<2/3 unsure, else cross.')
    print('      The next menu sets the window. Binary papers are not offered.')
    print('      The binary loss menu is not asked.')
    task_raw = input('Select [0/1] (default 0): ').strip()
    opts['task'] = '3class' if task_raw == '1' else 'binary'
    print(f"[config] TASK = {opts['task']}")
    if opts['task'] == '3class':
        print('--- 3-class loss ---')
        print('  [0] categorical_crossentropy (no class weights, no focal)')
        print('  [1] weighted CE + focal. Weights = inverse train-track frequency, mean 1.  <-- suggested')
        print('  [2] same as [1], then multiply the UI weight by a factor you choose and re-normalize mean to 1.')
        loss_raw = input('Select [0/1/2] (default 1): ').strip()
        if loss_raw == '0':
            opts['loss_name'] = 'categorical_crossentropy'
            opts['loss_fn'] = 'categorical_crossentropy'
            opts['c3_gamma'] = None
            opts['c3_focal_weight'] = None
            opts['c3_ui_push'] = 1.0
        else:
            opts['loss_name'] = 'c3_weighted_focal'
            opts['loss_fn'] = None
            print('\n[c3] gamma (focusing strength).')
            print('  0.0 = no focusing (weighted CE only)')
            print('  1.0 = mild   <-- suggested')
            print('  2.0 = strong')
            g_raw = input('gamma [default 1.0]: ').strip()
            try:
                opts['c3_gamma'] = float(g_raw) if g_raw else 1.0
            except ValueError:
                opts['c3_gamma'] = 1.0
                print('  ! invalid, using 1.0')
            print('\n[c3] focal_weight (multiplier on the focal term).')
            print('  0.0 = pure weighted CE')
            print('  1.0 = equal mix   <-- suggested')
            fw_raw = input('focal_weight [default 1.0]: ').strip()
            try:
                opts['c3_focal_weight'] = float(fw_raw) if fw_raw else 1.0
            except ValueError:
                opts['c3_focal_weight'] = 1.0
                print('  ! invalid, using 1.0')
            if loss_raw == '2':
                print('\n[c3] UI push factor. After inverse-frequency weights, multiply UI by this, then re-normalize mean to 1.')
                print('  1.0 = no extra push')
                print('  3.0 = stronger push toward the middle class (accuracy may drop)')
                ui_raw = input('UI push factor [default 3.0]: ').strip()
                try:
                    opts['c3_ui_push'] = float(ui_raw) if ui_raw else 3.0
                except ValueError:
                    opts['c3_ui_push'] = 3.0
                    print('  ! invalid, using 3.0')
            else:
                opts['c3_ui_push'] = 1.0
        print(f"[config] LOSS_FUNCTION (family) = {opts['loss_name']}")
        if opts['loss_name'] == 'c3_weighted_focal':
            print(f"[config] c3_gamma={opts['c3_gamma']}  c3_focal_weight={opts['c3_focal_weight']}  c3_ui_push={opts['c3_ui_push']}")
        print('[warning] val_auc for this task is macro one-vs-rest, not binary ROC-AUC.')
    else:
        opts['loss_name'], opts['loss_fn'] = interactive_pick_loss_choice(
            balance_mode=opts['balance_mode'])
        print(f"[config] LOSS_FUNCTION (family) = {opts['loss_name']}")

    opts['sampling_protocol'] = interactive_pick_sampling_protocol(opts['task'])
    opts['paper_protocol'] = opts['sampling_protocol'] != 'own'
    print('[config] SAMPLING_PROTOCOL = %s' % opts['sampling_protocol'])

    if opts['balance_mode'] == 'undersample_base_article':
        clip_type, clip_amount = 'clipvalue', hp['clipvalue']
    else:
        clip_type, clip_amount = interactive_pick_clip_mode(default_amount=hp['clipvalue'])
        if clip_type != 'none' and clip_amount is None:
            print("[clip] no clip amount given -> gradient clipping DISABLED")
            clip_type = 'none'

    opts['weight_decay'] = interactive_pick_weight_decay(default_amount=0.0)
    print(f"[config] WEIGHT_DECAY = {opts['weight_decay']}")

    opts['rec_act'] = interactive_pick_lstm_recurrent_activation(default='sigmoid')
    normalize_bbox = interactive_pick_normalize_bbox(default=True)
    print(f"[config] normalize_decoder_bbox = {normalize_bbox}")
    opts['use_plateau'] = interactive_pick_yes_no(
        "[plateau] use ReduceLROnPlateau?", default=True)
    print(f"[config] LSTM_REC_ACT={opts['rec_act']} NORM_BBOX={normalize_bbox} "
          f"USE_PLATEAU={opts['use_plateau']}")

    opts['eval_every'] = interactive_pick_eval_every()
    print(f"[config] EVAL_EVERY = {opts['eval_every'] if opts['eval_every'] is not None else 'never'}")
    opts['final_splits'] = interactive_pick_final_splits()
    hp['final_splits'] = opts['final_splits']

    opts['pose_scale'] = (interactive_pick_pose_scale()
                          if 'pose' in opts['offline'] else 'bbox_relative')
    opts['pose_min_height'] = (interactive_pick_pose_min_height()
                               if 'pose' in opts['offline'] else 0)
    print(f"[config] POSE_SCALE = {opts['pose_scale']}  POSE_MIN_HEIGHT = {opts['pose_min_height']}")
    opts['use_tte'] = interactive_pick_yes_no(
        "[tte] attach time-to-event? (annotation-derived future information: ablation only)",
        default=False)
    print(f"[config] USE_TTE = {opts['use_tte']}")

    (opts['clip_type'], opts['clip_amount'], opts['batch_size'],
     opts['normalize_bbox']) = resolve_balance_mode_preset(
        opts['balance_mode'], clip_type, clip_amount, hp['lr'],
        batch_size=hp['batch_size'],
        normalize_decoder_bbox=normalize_bbox)
    if opts.get('flow_representation') == 'dense' and int(opts['batch_size']) > 32:
        print(f"[flow dense] batch {opts['batch_size']} does not fit beside the VGG ConvLSTM.")
        print("[flow dense] training batch is 32. Gradient noise changes. The samples do not.")
        opts['batch_size'] = 32
    # Printed AFTER the resolve: these are the values training will actually use.
    print(f"[config] CLIP_TYPE = {opts['clip_type']}  CLIP_AMOUNT = {opts['clip_amount']}")
    print(f"[config] BATCH_SIZE = {opts['batch_size']}  (hp requested {hp['batch_size']})")
    
    opts['split_type'], opts['split_opts'], _ = interactive_pick_data_split()
    print(f"[config] data_split_type = {opts['split_type']}")

    (opts['train_seed'], opts['shuffle_seed'],
     opts['data_seed'], opts['split_seed']) = interactive_pick_seeds(
        opts['split_type'], opts['balance_mode'], hp['seed'],
        hp.get('data_seed', 42), hp.get('split_seed', 42))
    print(f"[config] TRAIN_SEED={opts['train_seed']} SHUFFLE_SEED={opts['shuffle_seed']} "
          f"DATA_SEED={opts['data_seed']} SPLIT_SEED={opts['split_seed']}")
    return opts

def _require_dir(path, family):
    """A family chosen in the menu must exist: attach_pose/attach_scene would silently write zeros."""
    if not os.path.isdir(path):
        raise FileNotFoundError(
            f"[offline] '{family}' was selected but this folder does not exist: {path}\n"
            f"Run its extractor, or answer the offline-features question without '{family}'.")

OFFLINE_CACHE_VERSION = 'v2'   # bump when the logic in extra_features.py changes


def _sequence_fingerprint(split):
    h = hashlib.md5()
    for pid, paths, boxes in zip(split['ped_id'], split['image'], split['bbox']):
        h.update(str(pid[0][0]).encode())
        h.update(str(len(paths)).encode())
        h.update(str(paths[0]).encode())
        h.update(str(paths[-1]).encode())
        h.update(np.asarray(boxes, np.float32).tobytes())
    return h.hexdigest()


def attach_with_cache(family, splits, path, attach_fn):
    """splits: {'train': .., 'val': .., 'test': ..}, fresh and un-balanced.
    attach_fn(split, verbose) attaches features in place. Only the NEW keys are cached,
    together with a fingerprint of the tracks they were computed for."""
    fp = {n: _sequence_fingerprint(s) for n, s in splits.items()}
    if os.path.isfile(path):
        try:
            with open(path, 'rb') as f:
                cached = pickle.load(f)
            if cached['fingerprint'] == fp:
                for n, s in splits.items():
                    s.update(cached['features'][n])
                print(f"[offline] {family}: cache hit ({os.path.basename(path)})")
                return
            print(f"[offline] {family}: cache stale (tracks changed), rebuilding")
        except Exception as e:
            print(f"[offline] {family}: cache unreadable ({e!r}), rebuilding")
    before = {n: set(s) for n, s in splits.items()}
    for n, s in splits.items():
        attach_fn(s, n == 'train')
    features = {n: {k: v for k, v in s.items() if k not in before[n]} for n, s in splits.items()}
    if not any(features[n] for n in features):
        print(f"[offline] {family}: nothing was attached, cache not written")
        return
    tmp = path + '.tmp'
    with open(tmp, 'wb') as f:
        pickle.dump({'fingerprint': fp, 'features': features}, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)
    print(f"[offline] {family}: saved cache ({os.path.basename(path)})")

def interactive_pick_sampling_protocol(task):
    """One menu per task. Matching windows is what makes the table comparison valid."""
    print('\n--- sampling protocol (%s) ---' % task)
    if task == '3class':
        print('  [0] own -- DATA_OPTS unchanged. Final eval uses that same overlap.')
        print('  [1] diving_deeper -- intention table. obs=15, overlap=0.3, stride=10.')
        print('      Their counts: train 8213, val 2299, test 6472.')
        print('      Your features stay. Put your metrics beside that table.')
        raw = input('[sampling_protocol] 0/1 [default 0]: ').strip()
        name = 'diving_deeper' if raw == '1' else 'own'
        if raw not in ('', '0', '1'):
            print('  ! unknown answer, using own.')
            name = 'own'
    else:
        print('  [0] own -- DATA_OPTS unchanged. Final eval stays overlap=1.')
        print('  [1] clipcross -- PIE column, including the methods they retrained.')
        print('      A 2s sequence (60 frames) with 0.6s overlap, stride 42.')
        print('      The network reads the last 0.5s (15 frames), not all 60.')
        print('      The supplement prints both 807+1975 and 414+1386. This run prints its own count.')
        print('      Your features stay. Put your metrics beside that column only if the count matches.')
        print('  [2] scene_stgcn -- obs=15, train overlap=0.5, val/test overlap=0.')
        print('      Same hard-coded overlaps as their pie_intent_graph.py.')
        print('      Your features stay. Put your binary metrics beside their table.')
        print('  [3] pie2019 -- obs=15, overlap=0.5 on train, val and test.')
        print('      The 2019 sampling. own keeps your final overlap=1 and is not this row.')
        raw = input('[sampling_protocol] 0/1/2/3 [default 0]: ').strip()
        name = {'1': 'clipcross', '2': 'scene_stgcn', '3': 'pie2019'}.get(raw, 'own')
        if raw not in ('', '0', '1', '2', '3'):
            print('  ! unknown answer, using own.')
            name = 'own'
    print('[config] SAMPLING_PROTOCOL = %s' % name)
    return name


def apply_sampling_protocol(data_opts, opts):
    """Writes the lengths and overlaps that training and final eval read."""
    name = opts.get('sampling_protocol', 'own')
    task = opts.get('task', 'binary')
    if task == '3class' and name not in ('own', 'diving_deeper'):
        name = 'own'
    if task != '3class' and name == 'diving_deeper':
        name = 'own'
    data_opts['sampling_protocol'] = name
    if name == 'own':
        if task == '3class':
            print('[protocol] own 3-class. DATA_OPTS kept. Final eval uses that overlap.')
        else:
            print('[protocol] own binary. DATA_OPTS kept. Final eval stays overlap=1.')
        return
    if name == 'clipcross':
        data_opts['max_size_observe'] = 15
        data_opts['min_track_size'] = 60
        data_opts['sample_span'] = 60
        data_opts['seq_overlap_rate'] = 0.3
        data_opts['val_overlap_rate'] = 0.3
        data_opts['test_overlap_rate'] = 0.3
        data_opts['fstride'] = 1
        print('[protocol] ClipCross: sample span=60, overlap=0.3, stride=42.')
        print('[protocol] The network reads the last 15 frames of each span.')
        print('[protocol] Supplement section 4 says test 807+1975. Section 5 says 414+1386.')
        print('[protocol] This run prints the count it built and does not choose one of those two.')
        print('[protocol] Your features stay.')
        return
    if name == 'scene_stgcn':
        data_opts['max_size_observe'] = 15
        data_opts['min_track_size'] = 15
        data_opts['seq_overlap_rate'] = 0.5
        data_opts['val_overlap_rate'] = 0.0
        data_opts['test_overlap_rate'] = 0.0
        data_opts['fstride'] = 1
        print('[protocol] Scene-STGCN sampling: obs=15, train overlap=0.5, val/test overlap=0.')
        print('[protocol] Your features stay. Compare the binary metrics with their table.')
        if opts.get('use_scene_graph'):
            print('[protocol] caption: this run uses annotated scene boxes, as their graph does.')
        else:
            print('[protocol] caption: this run keeps your features and does not add their annotation boxes.')
        return
    if name == 'diving_deeper':
        data_opts['max_size_observe'] = 15
        data_opts['min_track_size'] = 15
        data_opts['seq_overlap_rate'] = 0.3
        data_opts['val_overlap_rate'] = 0.3
        data_opts['test_overlap_rate'] = 0.3
        data_opts['fstride'] = 1
        print('[protocol] Diving Deeper intention sampling: obs=15, overlap=0.3 everywhere.')
        print('[protocol] targets train/val/test = 8213/2299/6472. Your features stay.')
        return
    if name == 'pie2019':
        data_opts['max_size_observe'] = 15
        data_opts['min_track_size'] = 15
        data_opts['fstride'] = 1
        data_opts['seq_overlap_rate'] = 0.5
        data_opts['val_overlap_rate'] = 0.5
        data_opts['test_overlap_rate'] = 0.5
        print('[protocol] PIE 2019 sampling: obs=15, overlap=0.5 on train, val and test.')
        print('[protocol] Your features stay. own still evaluates at overlap=1.')

        return
    raise ValueError('unknown sampling_protocol: %s' % name)

def prepare_data(opts, data_opts, pie_path):
    """Sequences, optional offline features, balancing, velocity, and the final loss object."""
    from pie_data_Hesam import PIE, print_annotated_pedestrian_fields
    from augmentation import augment_pie_tracks

    data_opts = copy.deepcopy(data_opts)
    data_opts['data_split_type'] = opts['split_type']
    data_opts.update(opts['split_opts'])
    apply_sampling_protocol(data_opts, opts)
    if opts.get('task') == '3class':
        data_opts['output_type'] = ['intention_3class']
        print('[task] output_type = intention_3class')
    else:
        data_opts['output_type'] = ['intention_binary']
        print('[task] output_type = intention_binary (intention_prob > 0.5)')

    offline = set(opts.get('offline', []))     # subset of {'pose', 'scene', 'flow'}
    pose_dir = os.path.join(pie_path, 'extra', 'pose')
    scene_dir = os.path.join(pie_path, 'extra', 'scene')
    flow_dir = os.path.join(pie_path, 'extra', 'flow')

    print_phase(PHASE_BUILD_SEQUENCES)
    imdb = PIE(data_path=pie_path)
    ensure_split_seed(imdb, data_opts['data_split_type'], data_opts, opts['split_seed'])
    print_annotated_pedestrian_fields(imdb)
    train, val, test = build_split_sequences(imdb, data_opts, carve_seed=opts['split_seed'])


    cache_dir = os.path.join(pie_path, 'data_cache', 'offline_features')
    os.makedirs(cache_dir, exist_ok=True)
    splits = {'train': train, 'val': val, 'test': test}
    split_tag = hashlib.md5(json.dumps(
        {'split_type': opts.get('split_type', 'default'),
         'split_seed': opts.get('split_seed', 42),
         'split_opts': opts.get('split_opts', {}),
         'data': {k: data_opts.get(k) for k in ('seq_type', 'min_track_size', 'fstride',
                                                'height_rng', 'squarify_ratio', 'subset')}},
        sort_keys=True, default=str).encode()).hexdigest()[:10]

    def cache_path(name):
        return os.path.join(cache_dir, f"{name}_{OFFLINE_CACHE_VERSION}_{split_tag}.pkl")

    if 'pose' in offline:
        _require_dir(pose_dir, 'pose')
        from extra_features import attach_pose, attach_pose_dynamics, attach_pose_critical
        pose_scale = opts.get('pose_scale', 'bbox_relative')
        pose_h = opts.get('pose_min_height', 0)

        def attach_pose_family(split, verbose):
            attach_pose(split, pose_dir, scale=pose_scale, min_bbox_height=pose_h, verbose=verbose)
            attach_pose_dynamics(split, pose_dir, min_bbox_height=pose_h, verbose=verbose)
            attach_pose_critical(split, pose_dir, min_bbox_height=pose_h, verbose=verbose)

        attach_with_cache('pose', splits, cache_path(f"pose_{pose_scale}_h{pose_h}_crit1"),
                          attach_pose_family)

    if 'scene' in offline:
        _require_dir(scene_dir, 'scene')
        from extra_features import attach_scene, attach_scene_critical, attach_light_color

        def attach_scene_family(split, verbose):
            attach_scene(split, scene_dir, verbose=verbose)
            attach_scene_critical(split, scene_dir, verbose=verbose)
            attach_light_color(split, scene_dir, verbose=verbose)

        attach_with_cache('scene', splits, cache_path('scene_light1'), attach_scene_family)
    from train_helpers import interactive_pick_sidewalk_rel
    sidewalk_mode = interactive_pick_sidewalk_rel()
    if sidewalk_mode in ('s', 'p'):
        if 'scene' not in offline:
            print('[sidewalk_rel] scene was not loaded. Nothing appended.')
        elif opts['balance_mode'] == 'augmentation':
            print('[sidewalk_rel] skipped. Augmented boxes are not paired with a moved sidewalk vector.')
        else:
            from extra_features import attach_sidewalk_relation, append_scene_critical_sw
            pose_for_rel = pose_dir if 'pose' in offline else None

            def attach_sw(split, verbose):
                attach_sidewalk_relation(
                    split, scene_dir, pose_dir=pose_for_rel,
                    min_bbox_height=opts.get('pose_min_height', 0), verbose=verbose)
                if sidewalk_mode == 'p':
                    append_scene_critical_sw(split)

            attach_with_cache(
                'sidewalk_rel', splits, cache_path('sidewalk_rel_v2_' + sidewalk_mode), attach_sw)

    if 'flow' in offline and opts['balance_mode'] != 'augmentation':
        _require_dir(flow_dir, 'flow')
        if opts.get('flow_representation') == 'dense':
            _require_dir(os.path.join(flow_dir, 'crop_full'), 'flow')
            print('[flow] dense: crop_full only. flow_critical, flow_res and the other summaries are not attached.')
        else:
            from extra_features import attach_flow, attach_flow_relative, attach_flow_residual_stats, attach_flow_critical

            def attach_flow_family(split, verbose):
                attach_flow(split, flow_dir, verbose=verbose)
                attach_flow_relative(split, verbose=verbose)
                attach_flow_residual_stats(split, flow_dir, verbose=verbose)
                attach_flow_critical(split, flow_dir, verbose=verbose)

            attach_with_cache('flow', splits, cache_path('flow_crit1'), attach_flow_family)

    lens = [len(track) for track in train['image']]
    print(f"tracks={len(lens)}  min_len={min(lens)}  max_len={max(lens)}")
    min_ts = data_opts['min_track_size']
    print(f"tracks shorter than {min_ts}:", sum(length < min_ts for length in lens))

    print_phase(PHASE_BALANCING)
    train, val = apply_balancing_strategy(
        imdb, train, val, opts['balance_mode'], augment_pie_tracks,
        val_augment_mode=(opts['val_augment_mode'] or 'undersample_val'),
        data_seed=opts['data_seed'])

    _feature_keys = ('pose', 'pose_dyn', 'pose_critical', 'scene', 'scene_critical',
                     'sidewalk_rel', 'scene_critical_sw', 'flow_bbox', 'flow_crop',
                     'flow_ped', 'flow_rel_ped_crop', 'flow_rel_bbox_crop', 'flow_res', 'flow_critical')
    for _name, _split in (('train', train), ('val', val)):
        for _k in _feature_keys:
            if _k in _split:
                assert len(_split[_k]) == len(_split['image']), \
                    f"{_name}: '{_k}' is misaligned with tracks after balancing"

    if opts['balance_mode'] == 'augmentation' and (offline & {'pose', 'scene'}):
        print("[warning] augmentation mode: pose/scene of synthetic copies are only re-indexed, "
              "not mirrored/jittered together with the bbox -- do not interpret pose/scene "
              "results obtained in this mode.")
        for split in (train, val, test):
            split.pop('pose_dyn', None)
            split.pop('pose_critical', None)
        print("[warning] pose_dyn and pose_critical removed: invalid for augmented copies.")

    # Human-annotated pedestrian attributes. Answer 'n' unless this is a labelled run.
    from pie_attributes import attach_interactive as attach_attributes_menu
    train, val, test = attach_attributes_menu(train, val, test, pie_path)

    # Annotated scene boxes (cw_node, tl_node, ...). ONE source only: pie_scene_nodes.
    # After balancing, so track lists stay aligned.
    if opts['balance_mode'] == 'augmentation':
        print("[warning] augmentation mode: scene-object nodes are SKIPPED "
              "(object boxes are not augmented together with the bbox).")
    else:
        from pie_scene_nodes import attach_interactive as attach_scene_menu
        train, val, test = attach_scene_menu(train, val, test, pie_path)

    # velocity is computed from bbox only (no disk reads), so it is always attached
    from extra_features import attach_velocity, attach_tte, attach_motion_relations
    for split in (train, val, test):
        attach_velocity(split)
        attach_motion_relations(split)
    if opts.get('use_tte'):
        print("[LEAKAGE] tte = frames until the critical point. Ablation only, never a headline run.")
        for split in (train, val, test):
            attach_tte(split, verbose=(split is train))
    if opts.get('task') == '3class':
        def _write_three(split):
            built = []
            for track in split['intention_prob']:
                rows = []
                for frame in track:
                    p = float(np.asarray(frame).ravel()[0])
                    if p < (1.0 / 3.0):
                        rows.append([1.0, 0.0, 0.0])
                    elif p < (2.0 / 3.0):
                        rows.append([0.0, 1.0, 0.0])
                    else:
                        rows.append([0.0, 0.0, 1.0])
                built.append(rows)
            split['intention_3class'] = built
        for split in (train, val, test):
            _write_three(split)
        print('[task] intention_3class written from intention_prob on train/val/test')

    if 'flow' not in offline:
        print("[flow] not selected: nothing loaded")
    elif opts['balance_mode'] == 'augmentation':
        print("[warning] flow was selected but is SKIPPED in augmentation mode: "
              "no flow_* feature will appear in the menu.")
    print_phase(PHASE_LOSS_FINALIZE)
    from focal_loss import bce_plus_focal_loss

    if opts['loss_name'] == 'weighted_bce':
        pos_weight = compute_pos_weight_from_train(train)
        loss_name = f"weighted_bce_pw{pos_weight:.4f}"
        loss_fn = weighted_binary_crossentropy(pos_weight=pos_weight)
    elif (isinstance(opts.get('loss_fn'), tuple)
          and len(opts['loss_fn']) == 3
          and opts['loss_fn'][0] == 'wbce_focal_auto'):
        _, gamma, focal_weight = opts['loss_fn']
        pos_weight = compute_pos_weight_from_train(train)
        loss_fn = bce_plus_focal_loss(
            gamma=gamma,
            focal_weight=focal_weight,
            pos_weight=pos_weight)
        loss_name = loss_fn.__name__

    elif opts.get('loss_name') == 'c3_weighted_focal':
        from focal_loss import class_balanced_categorical_focal
        counts = np.zeros(3, dtype=np.float64)
        for track in train['intention_3class']:
            arr = np.asarray(track, dtype=np.float64)
            counts[int(np.argmax(arr[-1] if arr.ndim == 2 else arr))] += 1.0
        counts = np.maximum(counts, 1.0)
        weights = counts.sum() / counts
        weights = weights / weights.mean()
        ui_push = float(opts.get('c3_ui_push', 1.0))
        if ui_push != 1.0:
            weights = weights * np.array([1.0, ui_push, 1.0], dtype=np.float64)
            weights = weights / weights.mean()
        gamma = float(opts.get('c3_gamma', 1.0))
        focal_weight = float(opts.get('c3_focal_weight', 1.0))
        print(f"[c3 loss] train-track counts nci={counts[0]:.0f} ui={counts[1]:.0f} ci={counts[2]:.0f}")
        print(f"[c3 loss] gamma={gamma} focal_weight={focal_weight} ui_push={ui_push}")
        print(f"[c3 loss] final weights nci={weights[0]:.3f} ui={weights[1]:.3f} ci={weights[2]:.3f}")
        if counts[1] >= counts[0]:
            print('[c3 loss] UI is not rarer than NCI at track level. Inverse-frequency alone will not create a third mode.')
        loss_fn = class_balanced_categorical_focal(
            weights, gamma=gamma, focal_weight=focal_weight)
        loss_name = loss_fn.__name__
        pos_weight = None
    else:
        pos_weight = None
        loss_name = opts['loss_name']
        loss_fn = opts['loss_fn']
    print(f"[config] LOSS_FUNCTION (final) = {loss_name}")
    return dict(imdb=imdb, train=train, val=val, test=test, data_opts=data_opts,
                loss_name=loss_name, loss_fn=loss_fn, pos_weight=pos_weight)

def attach_bbox_branch(*splits):
    """Adds beh_seq['bbox_branch']: a copy of the (already augmented) raw bbox."""
    for split in splits:
        split['bbox_branch'] = [[[float(v) for v in box] for box in track]
                                for track in split['bbox']]
    print(f"[bbox_branch] attached to {len(splits)} split(s)")
def choose_run_identity(opts, data, hp, pie_path):
    """Decoder features, per-feature scaling, architecture and run name."""
    experiments_root = os.path.join(pie_path, 'experiments')
    use_visual = opts['use_visual']
    split_tag = build_data_split_tag(opts['split_type'], data['data_opts'])
    print(f"[config] DATA_SPLIT_TAG = {split_tag}")

    menu_spec = menu_group_spec(opts)
    data['train']['_menu_groups'] = menu_spec
    try:
        decoder_features, feature_stds = interactive_pick_decoder_features(
            data['train'], use_visual=use_visual)
    finally:
        data['train'].pop('_menu_groups', None)
    if 'static_attrs' in decoder_features:
        from train_helpers import pack_static_attrs
        members = list(data['train'].get('_static_pack_names') or [])
        if not members:
            raise RuntimeError(
                'static_attrs was selected but _static_pack_names is missing on train')
        pack_static_attrs(data['train'], data['val'], data['test'], members)
    leaked = [name for name in decoder_features if str(name).startswith('intention_')]
    if leaked:
        raise ValueError(
            f"{leaked} is the intention label, not an input. "
            "The menu must not offer it. Do not train with the answer in the decoder.")
    data['data_opts']['decoder_input_type'] = decoder_features
    if 'bbox_branch' in decoder_features:
        attach_bbox_branch(data['train'], data['val'], data['test'])

    # Global answer: default for every ordinary extra (the old question is kept).
    opts['extra_norm'] = interactive_pick_extra_norm()
    opts['feature_norm'] = interactive_pick_feature_norms(
        decoder_features, opts['extra_norm'], feature_stds=feature_stds,
        menu_spec=menu_spec)

    from architecture_registry import get_architecture_config, interactive_pick_aux_loss
    arch_name = opts.get('architecture')
    if not arch_name:
        from architecture_registry import interactive_pick_architecture
        arch_name = interactive_pick_architecture() if use_visual else 'decoder_only'
        opts['architecture'] = arch_name
    arch_cfg = get_architecture_config(arch_name)

    opts['feature_target'] = arch_cfg['feature_target']
    opts['fusion'] = arch_cfg['fusion']
    opts['zero_visual'] = arch_cfg.get('zero_visual', False)
    if 'branch_mode' not in opts:
        opts['branch_mode'] = None
    if arch_name in ('branchattn', 'branchattn_temporal') and not opts.get('branch_mode'):
        from architecture_registry import interactive_pick_branch_mode
        opts['branch_mode'] = interactive_pick_branch_mode()
    if not arch_cfg.get('use_temporal_menu', False):
        opts['temporal_encoder'] = None
        opts['temporal_hp'] = {}
        opts['temporal_fusion'] = 'pie_concat'
    elif not opts.get('temporal_encoder'):
        from temporal_encoders import choose_temporal_for_menu
        choose_temporal_for_menu(opts)

    print(f"[config] ARCHITECTURE  = {arch_name}")
    print(f"[config] FUSION        = {opts['fusion']}")
    print(f"[config] FEATURE_TARGET= {opts['feature_target']}")
    print(f"[config] BRANCH_MODE   = {opts.get('branch_mode')}")
    print(f"[config] ZERO_VISUAL   = {opts['zero_visual']}")
    print(f"[config] TEMPORAL_FUSION = {opts.get('temporal_fusion')}")

    if use_visual and 'bbox_branch' in decoder_features and opts['fusion'] == 'pie':
        print("[warning] bbox_branch + fusion=pie: the copy is only concatenated into the "
              "decoder input. For a PARALLEL bbox branch choose branchattn or branchattn_temporal.")

    opts['aux_loss_weight'] = 0.0
    aux_applies = (arch_name in ('branchattn', 'branchattn_temporal', 'pcpa')
                   and opts.get('branch_mode') in (
                       'static_pool', 'core_plus_extras', 'gated_add', None))
    if aux_applies:
        opts['aux_loss_weight'] = interactive_pick_aux_loss()
    else:
        print("[config] AUX_LOSS_WEIGHT = 0. No aux heads: pie, option 8 and "
              "branch_mode=temporal_concat have no branches to attach them to.")
    print(f"[config] AUX_LOSS_WEIGHT = {opts['aux_loss_weight']}")

    if use_visual and 'bbox_branch' in decoder_features and opts['fusion'] == 'pie':
        print("[warning] bbox_branch + fusion=pie: the copy is only concatenated into the "
              "decoder input. For a PARALLEL bbox branch choose branchattn or branchattn_temporal.")

    # Temporal encoder menu (only for temporal_encoders architecture)
    # if arch_cfg.get('use_temporal_menu', False):
    #     from temporal_encoders import choose_temporal_for_menu
    #     choose_temporal_for_menu(opts)
    # else:
    #     opts['temporal_encoder'] = None
    #     opts['temporal_hp'] = {}

    # Interactive fusion mode when offline features are present
    # has_offline = any(f not in ('bbox',) for f in decoder_features)
    # if arch_name in ('temporal_encoders', 'branchattn', 'branchattn_temporal', 'pcpa') and has_offline:
    #     opts['fusion_mode'] = interactive_pick_fusion_mode(has_offline)
    #     print(f"[config] FUSION_MODE = {opts['fusion_mode']}")
    # else:
    #     opts['fusion_mode'] = 'pie_concat'

    # Auxiliary loss (only meaningful for multi-branch modes)
    # opts['aux_loss_weight'] = 0.0
    # multi_branch = (
    #     (arch_name in ('branchattn', 'branchattn_temporal')
    #      and opts.get('branch_mode') in ('static_pool', 'core_plus_extras'))
    #     or opts.get('fusion_mode') == 'core_plus_extras'
    # )
    # if multi_branch:
    #     opts['aux_loss_weight'] = interactive_pick_aux_loss()
    #     print(f"[config] AUX_LOSS_WEIGHT = {opts['aux_loss_weight']}")

    print(f"[config] TEMPORAL_ENCODER = {opts.get('temporal_encoder')}")
    print(f"[config] TEMPORAL_HP      = {opts.get('temporal_hp')}")
    print(f"[config] USE_TTE  = {opts.get('use_tte')}")
    print(f"[config] FLOW_FEATURES   = {[f for f in decoder_features if f.startswith('flow_')]}")

    full_tag = build_run_hyperparam_tag(
        hp['reg'], opts['clip_type'], opts['clip_amount'], opts['balance_mode'],
        hp['lr'], hp['lstm_dropout'], hp['lstm_recurrent_dropout'],
        data['loss_name'], opts['monitor_metric'], split_tag,
        weight_decay=opts['weight_decay'],
        early_stop_min_delta=hp['es_min_delta'],
        early_stop_patience=hp['es_patience'],
        seed=opts['train_seed'], rec_activation=opts['rec_act'],
        normalize_decoder_bbox=opts['normalize_bbox'],
        use_plateau=opts['use_plateau'], decoder_features=decoder_features,
        feature_target=opts['feature_target'], fusion=opts['fusion'],
        extra_norm=opts['extra_norm'], pose_scale=opts.get('pose_scale', 'bbox_relative'),
        eval_every=opts['eval_every'], val_augment_mode=opts['val_augment_mode'],
        pose_min_height=opts.get('pose_min_height', 0))

    short_tag = build_short_run_tag(
        opts['fusion'], opts['feature_target'], decoder_features,
        opts['split_type'], split_tag,
        temporal_encoder=opts.get('temporal_encoder') or opts.get('branch_tag'),
        task=opts.get('task', 'binary'))
    if not use_visual:
        short_tag = 'NoVis_' + short_tag.replace('_context', '', 1)

    if opts.get('zero_decoder_bbox'):
        short_tag = 'ZeroBbox_' + short_tag

    ctag = capacity_tag(opts.get('capacity'))
    if ctag:
        short_tag = ctag + short_tag

    if opts.get('visual_norm'):
        log_first = bool((opts.get('capacity') or {}).get('log1p'))
        short_tag = ('VNormLog_' if log_first else 'VNorm_') + short_tag
    if opts.get('branch_mode'):
        short_tag = opts['branch_mode'] + '_' + short_tag
    if opts.get('branch_group_mode') and opts.get('branch_group_mode') != 'separate':
        short_tag = str(opts['branch_group_mode']).replace(',', '+') + '_' + short_tag
    if opts.get('use_scene_graph'):
        short_tag = 'Star_' + short_tag
    if opts.get('backbone') and opts['backbone'] != 'vgg16':
        short_tag = opts['backbone'] + '_' + short_tag

    leak_inputs = [k for k in ('tte', 'obd_speed', 'gps_speed') if k in decoder_features]
    if leak_inputs:
        short_tag = 'LEAK_' + short_tag
        print(f"[LEAKAGE] decoder inputs {leak_inputs}: leakage-prone run, never a headline result.")

    architecture = arch_name
    run_name = interactive_pick_new_run_name(
        os.path.join(experiments_root, hp['framework'], architecture),
        hyperparam_tag=short_tag)

    print(f"\n[config] ARCHITECTURE = {architecture}")
    print(f"[config] RUN_NAME     = {run_name}")
    return dict(architecture=architecture, run_name=run_name,
                decoder_features=decoder_features, full_tag=full_tag)

def _print_section(title, items):
    print(f"\n--- {title} ---")
    for key, value in items:
        print(f"{key:<22}-> {value}")
    return title, items


def setup_gpu(tf):
    gpus = tf.config.list_physical_devices('GPU')
    print("GPUs visible to TF:", gpus)
    assert len(gpus) > 0, (
        "No GPU visible to TensorFlow -- check driver/CUDA install, or run "
        "the CPU variant instead.")
    for gpu in gpus:
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError as exc:
            print(f"[warning] could not set memory growth on {gpu}: {exc}")
    print("Running with GPU enabled.")


def start_run(opts, hp, data, ident, pie_path):
    """TensorFlow init, run folder, console log, model object."""
    import tensorflow as tf
    if hp['deterministic_ops']:
        tf.config.experimental.enable_op_determinism()
        print("[seed] TF op determinism ENABLED")
    configure_tf_logging()

    from experiment_paths import get_experiment_paths
    paths = get_experiment_paths(
        pie_path=pie_path, framework=hp['framework'],
        architecture=ident['architecture'], run_name=ident['run_name'])

    log_path = os.path.join(
        paths['log_dir'], f"console_{time.strftime('%d%b%Y-%Hh%Mm%Ss')}.txt")
    start_console_log(log_path)
    print(f"Run dir      -> {paths['run_dir']}")
    print(f"Console log  -> {log_path}")
    _choices = {
        'opts': {k: v for k, v in opts.items() if k != 'loss_fn'},
        'hp': hp,
        'loss_name': data['loss_name'],
        'architecture': ident['architecture'],
        'run_name': ident['run_name'],
        'decoder_features': ident['decoder_features'],
        'split_opts': {k: data['data_opts'].get(k)
                       for k in ('random_params', 'kfold_params')},
    }
    save_choices_json(paths['run_dir'], _choices)

    sec_arch = _print_section('architecture hyperparams', [
        ('hidden_units', hp['hidden_units']),
        ('convlstm_filters', hp['convlstm_filters']),
        ('convlstm_kernel', hp['convlstm_kernel']),
        ('regularizer_val', hp['reg']),
        ('lstm_dropout', hp['lstm_dropout']),
        ('lstm_rec_dropout', hp['lstm_recurrent_dropout']),
        ('lstm_rec_activation', opts['rec_act']),
        ('branch_mode', opts.get('branch_mode')),
        ('branch_visual_encoder', opts.get('branch_visual_encoder')),
        ('branch_temporal_kind', opts.get('branch_temporal_kind')),
        ('branch_visual_hp', opts.get('branch_visual_hp')),
        ('branch_temporal_hp', opts.get('branch_temporal_hp')),
        ('aux_loss_weight', opts.get('aux_loss_weight', 0.0))])
    sec_opt = _print_section('optimizer/training hyperparams', [
        ('lr', hp['lr']),
        ('clip_type', opts['clip_type']),
        ('clip_amount', opts['clip_amount']),
        ('weight_decay', opts['weight_decay']),
        ('batch_size', opts['batch_size']),
        ('es_min_delta', hp['es_min_delta']),
        ('es_patience', hp['es_patience']),
        ('use_plateau', opts['use_plateau']),
        ('monitor_metric', f"{opts['monitor_metric']} (mode={opts['monitor_mode']})"),
        ('loss', data['loss_name'])])
    sec_data = _print_section('data hyperparams', [
        ('data_split_type', opts['split_type']),
        ('balance_mode', opts['balance_mode']),
        ('val_augment_mode', opts['val_augment_mode']),
        ('normalize_decoder_bbox', opts['normalize_bbox']),
        ('pose_scale', opts.get('pose_scale')),
        ('feature_target', opts.get('feature_target')),
        ('fusion', opts.get('fusion')),
        ('extra_norm', opts.get('extra_norm')),
        ('feature_norm', opts.get('feature_norm')),
        ('zero_visual', opts.get('zero_visual', False))])

    write_run_summary(paths['run_dir'], ident['full_tag'], [
        ('features and settings (not in the folder name)', [
            ('decoder_features', ident['decoder_features']),
            ('task', opts.get('task')),
            ('sampling_protocol', opts.get('sampling_protocol')),
            ('paper_protocol', opts.get('paper_protocol')),
            ('output_type', data['data_opts'].get('output_type')),
            ('seq_overlap_rate', data['data_opts'].get('seq_overlap_rate')),
            ('max_size_observe', data['data_opts'].get('max_size_observe')),
            ('min_track_size', data['data_opts'].get('min_track_size')),
            ('balance_mode', opts.get('balance_mode')),
            ('backbone', opts.get('backbone')),
            ('branch_mode', opts.get('branch_mode')),
            ('flow_representation', opts.get('flow_representation', 'summary')),
            ('branch_group_mode', opts.get('branch_group_mode')),
            ('use_scene_graph', opts.get('use_scene_graph')),
        ]),
        ('run identity', [
            ('architecture', ident['architecture']),
            ('run_name (folder)', paths['run_folder_name']),
            ('train_seed', opts.get('train_seed')),
            ('shuffle_seed', opts.get('shuffle_seed')),
            ('data_seed', opts.get('data_seed')),
            ('split_seed', opts.get('split_seed')),
            ('use_visual', opts.get('use_visual')),
            ('visual_norm', opts.get('visual_norm')),
            ('visual_pipeline', visual_experiment_code(
                opts.get('visual_norm'), (opts.get('capacity') or {}).get('log1p'))),
            ('decoder_features', ident['decoder_features']),
            ('temporal_encoder', opts.get('temporal_encoder')),
            ('temporal_hp', opts.get('temporal_hp')),
            ('use_tte', opts.get('use_tte')),
            ('log_mode', opts.get('log_mode')),
            ('eval_every', opts.get('eval_every')),
            ('pose_min_height', opts.get('pose_min_height')),
            ('split_opts', {k: data['data_opts'].get(k)
                            for k in ('random_params', 'kfold_params')}),
        ]),
        sec_arch, sec_opt, sec_data,
    ])

    print()
    setup_gpu(tf)

    from pie_intent_experiment import PIEIntentExperiment

    model = PIEIntentExperiment(
        framework=hp['framework'], architecture=ident['architecture'],
        run_name=ident['run_name'], run_dir=paths['run_dir'],
        num_hidden_units=hp['hidden_units'], regularizer_val=hp['reg'],
        lstm_dropout=hp['lstm_dropout'],
        lstm_recurrent_dropout=hp['lstm_recurrent_dropout'],
        convlstm_num_filters=hp['convlstm_filters'],
        convlstm_kernel_size=hp['convlstm_kernel'],
        lstm_recurrent_activation=opts['rec_act'])
    model.temporal_encoder = opts.get('temporal_encoder')
    model.temporal_hp = opts.get('temporal_hp', {})
    print(f"[config] temporal_encoder = {model.temporal_encoder}")

    model.normalize_decoder_bbox = opts['normalize_bbox']
    model.feature_target = opts.get('feature_target', 'decoder')
    model.fusion = opts.get('fusion', 'pie')
    model.branch_mode = opts.get('branch_mode')  # None for non-branch architectures
    model.branch_group_mode = opts.get('branch_group_mode', 'separate')
    model.use_scene_graph = bool(opts.get('use_scene_graph', False))
    print('[config] branch_group_mode=%s use_scene_graph=%s' % (
        model.branch_group_mode, model.use_scene_graph))
    model.branch_temporal_kind = opts.get('branch_temporal_kind')
    model.branch_temporal_hp = opts.get('branch_temporal_hp') or {}
    model.branch_visual_encoder = opts.get('branch_visual_encoder')
    model.branch_visual_hp = opts.get('branch_visual_hp') or {}
    model.aux_loss_weight = float(opts.get('aux_loss_weight', 0.0) or 0.0)
    model.temporal_fusion = opts.get('temporal_fusion', 'pie_concat')
    model.extra_norm = opts.get('extra_norm', 'none')
    model.pose_scale = opts.get('pose_scale', 'bbox_relative')
    model.zero_visual = opts.get('zero_visual', False)
    model.feature_norm = opts.get('feature_norm') or {}
    model.zero_decoder_bbox = opts.get('zero_decoder_bbox', False)
    model.use_visual = opts.get('use_visual', True)
    model.backbone_name = opts.get('backbone') or 'vgg16'
    model.extra_input_dropout = 0.0
    model.flow_representation = opts.get('flow_representation', 'summary')
    model.flow_root = os.path.join(pie_path, 'extra', 'flow')
    print(f"[config] flow_representation={model.flow_representation}")
    model.capacity = opts.get('capacity')
    cap = opts.get('capacity') or {}
    if cap.get('hidden_units') and int(cap['hidden_units']) != model._num_hidden_units:
        model._num_hidden_units = int(cap['hidden_units'])
        print(f"[capacity] decoder hidden units overridden -> {model._num_hidden_units}")
    model.visual_norm_enabled = bool(opts.get('visual_norm', False))
    model.use_percentile = bool(opts.get('use_percentile', False))
    model.percentile_scale = None
    model.visual_norm = None
    model.extra_norm_stats = None
    print(f"[config] model.normalize_decoder_bbox = {model.normalize_decoder_bbox}")
    print(f"[config] branch_mode={model.branch_mode} temporal_fusion={model.temporal_fusion}")
    print(f"[config] routing fusion={model.fusion} target={model.feature_target} "
          f"extra_norm={model.extra_norm} pose_scale={model.pose_scale} "
          f"zero_visual={model.zero_visual} use_visual={model.use_visual}")
    print(model)
    return model, paths

def train_and_report(model, opts, hp, data, paths):
    import tensorflow as tf
    d_opts = data['data_opts']
    print(f"Epochs for this run -> {hp['n_epochs']}")
    print_phase(PHASE_TRAINING)
    print("min_track_size =", d_opts['min_track_size'])
    print("seq_overlap_rate =", d_opts['seq_overlap_rate'])

    saved = model.train(
        data_train=data['train'], data_val=data['val'],
        data_test=(data['test'] if opts['eval_every'] is not None else None),
        epochs=hp['n_epochs'], loss=[data['loss_fn']], metrics=['accuracy'],
        batch_size=opts['batch_size'], optimizer_type='rmsprop',
        optimizer_params={
            'lr': hp['lr'],
            'clip_type': opts['clip_type'],
            'clip_amount': opts['clip_amount'],
            'weight_decay': opts['weight_decay'],
        },
        data_opts=d_opts,
        monitor_metric=opts['monitor_metric'],
        monitor_mode=opts['monitor_mode'],
        early_stop_min_delta=hp['es_min_delta'],
        early_stop_patience=hp['es_patience'],
        seed=opts['train_seed'],
        shuffle_seed=opts['shuffle_seed'],
        use_plateau=opts['use_plateau'],
        eval_every=opts['eval_every'],
        plateau_patience=hp.get('plateau_patience', 3),
        plateau_factor=hp.get('plateau_factor', 0.5),
        plateau_min_lr=hp.get('plateau_min_lr', 1e-7),
        plateau_min_delta=hp.get('plateau_min_delta', 1e-4))

    append_model_summary(paths['run_dir'], model.train_model)

    print("encoder seq length:", model._encoder_seq_length)
    print("L2 reg term now:", float(tf.add_n(model.train_model.losses)))
    print("decoder seq length:", model._decoder_seq_length)
    print("model input shapes:", [i.shape for i in model.train_model.inputs])
    print(f"Model + configs saved to: {saved}")
    assert os.path.abspath(saved) == os.path.abspath(paths['run_dir']), (
        "saved_files_path diverged from the intended run_dir -- check "
        "PIEIntentExperiment.get_path.")

    history_path = paths.get('history_path', os.path.join(paths['run_dir'], 'history.pkl'))
    if not os.path.exists(history_path):
        history_path = os.path.join(saved, 'history.pkl')
    history = None
    if os.path.exists(history_path):
        with open(history_path, 'rb') as fid:
            history = pickle.load(fid)
        protocol = d_opts.get('sampling_protocol', 'own')
        if protocol == 'own':
            print(f"[note] per-epoch overlap={d_opts['seq_overlap_rate']}. "
                  f"Final eval of this own protocol uses overlap=1.")
        elif protocol == 'scene_stgcn':
            print('[note] scene_stgcn: per-epoch val uses overlap 0. '
                  'Final val/test also use overlap 0. Your features stay.')
        else:
            print(f"[note] protocol={protocol}. Final eval uses overlap="
                  f"{d_opts['seq_overlap_rate']}, same as training. "
                  f"Compare that table with the paper. Your features stay.")
        print_full_history_table(history)
        if is_full():
            print_best_epoch_summary(
                os.path.join(saved, 'epoch_metrics.json'),
                monitor_metric=opts['monitor_metric'],
                monitor_mode=opts['monitor_mode'])
        from train_helpers import print_branch_usefulness
        print_branch_usefulness(saved, class_gaps=data['train'].get('_class_gaps') or {})
    else:
        print(f"[warning] could not find history.pkl -- checked: "
              f"{paths.get('history_path')} and {os.path.join(saved, 'history.pkl')}")
    tf.keras.backend.clear_session()
    return saved, history


def evaluate_run(model, data, saved, paths, history, hp):
    """Best checkpoint at overlap 1, only on the splits chosen in the menu."""
    from plot_metrics import plot_training_metrics
    d_opts = data['data_opts']
    order = tuple(hp.get('final_splits') or ('test',))
    catalog = {'train': data['train'], 'val': data['val'], 'test': data['test']}
    unknown = [name for name in order if name not in catalog]
    if unknown:
        raise ValueError('unknown final split: %s' % unknown)
    splits = tuple((name, catalog[name]) for name in order)
    print('[final_eval] best checkpoint on %s. Other splits are not run.' % [n for n, _ in splits])

    if 'intention_3class' in (d_opts.get('output_type') or []):
        print_phase(PHASE_FULL_EVAL)
        print('[eval] 3-class. Decision is argmax. No threshold sweep.')
        metrics = {}
        for name, seq in splits:
            metrics[name] = evaluate_split_multiclass(
                model, seq, d_opts, saved, paths, name)
        print_summary_selected(
            'SUMMARY -- 3-CLASS (argmax)',
            'Only the splits selected in [final_eval].',
            metrics, order)
        return dict(metrics=metrics, metrics_calibrated=None, threshold=None,
                    metrics_prior_corrected=None, metrics_custom=None)

    print_phase(PHASE_FULL_EVAL)
    metrics = {}
    for name, seq in splits:
        metrics[name] = evaluate_split_full_metrics(
            model, seq, d_opts, saved, paths, name, threshold=0.5)

    best_thresh = 0.5
    calibrated = None
    if 'val' in metrics:
        print_phase(PHASE_CALIBRATION)
        val_prob, val_true = load_ped_intents_pkl(saved, 'val')
        best_thresh, _ = find_best_threshold_by_f1(val_prob, val_true)
        calibration = build_calibration_dict(
            threshold=best_thresh, metric='f1', val_true=val_true, val_prob=val_prob,
            pos_weight_used=data['pos_weight'])
        with open(os.path.join(saved, 'calibration.json'), 'w', encoding='utf-8') as fid:
            json.dump(calibration, fid, indent=2)
        print('[calibration] best threshold on val = %.2f (val %s = %.4f)' % (
            best_thresh, calibration['metric_optimized'],
            calibration['val_score_at_threshold']))
        print_phase(PHASE_RECOMPUTE_CALIBRATED)
        calibrated = {
            name: recompute_split_metrics_at_threshold(saved, paths, name, best_thresh)
            for name, _seq in splits}
    else:
        print('[calibration] skipped. Val was not selected, so the threshold stays 0.5.')

    present = {name: metrics[name] for name in ('train', 'val', 'test') if name in metrics}
    plot_training_metrics(
        history,
        present.get('train'),
        present.get('val'),
        present.get('test'),
        saved,
        calibrated_metrics=None if calibrated is None else (
            calibrated.get('train'),
            calibrated.get('val'),
            calibrated.get('test')))
    if len(present) < 3:
        print('[plot] comparison drawn only for selected splits: %s. '
              'Loss and epoch curves still use history.' % sorted(present))

    protocol = d_opts.get('sampling_protocol', 'own')
    if protocol == 'own':
        note = 'own protocol, final overlap=1. Per-epoch overlap=%s.' % d_opts['seq_overlap_rate']
    elif protocol == 'scene_stgcn':
        note = 'scene_stgcn sampling: train overlap=0.5, val/test overlap=0. Your features stay.'
    else:
        note = '%s sampling, overlap=%s on every split. Your features stay.' % (
            protocol, d_opts['seq_overlap_rate'])
    print_summary_selected('SUMMARY (threshold=0.5)', note, metrics, order)
    if calibrated is not None:
        print_summary_selected(
            'SUMMARY (calibrated threshold=%.2f)' % best_thresh,
            'Threshold chosen on val only, then applied to the selected splits.',
            calibrated, order)

    prior_corrected = None
    if data['pos_weight'] is not None:
        prior_corrected = {
            name: recompute_split_metrics_prior_corrected(saved, paths, name, data['pos_weight'])
            for name, _seq in splits}
        print_summary_selected(
            'SUMMARY (prior-corrected, pos_weight=%.4f)' % data['pos_weight'],
            'AUC is unchanged. Accuracy and NLL use the natural class prior.',
            prior_corrected, order)

    import numpy as np
    train_labels = [int(lbl[0][0]) for lbl in data['train']['intention_binary']]
    track_rate = sum(train_labels) / len(train_labels)
    print('[threshold] train positive rate by track = %.4f' % track_rate)
    if 'train' in metrics:
        _prob, train_true = load_ped_intents_pkl(saved, 'train')
        print('[threshold] train positive rate by window = %.4f' % float(np.mean(np.asarray(train_true).astype(int))))

    space = hp.get('threshold_space', 'raw')
    thr = hp.get('decision_threshold', 0.5)
    if space == 'corrected' and data['pos_weight'] is None:
        print("[warning] threshold_space='corrected' needs loss=weighted_bce; using 'raw'.")
        space = 'raw'
    custom = None
    if thr == 0.5:
        print('[threshold] decision_threshold=0.5 is already the table above.')
    else:
        custom = {name: recompute_split_metrics_custom(
                      saved, paths, name, thr, space, data['pos_weight'],
                      tag='custom_%s_%s' % (space, thr))
                  for name, _seq in splits}
        print_summary_selected(
            'SUMMARY -- CUSTOM (space=%s, threshold=%s)' % (space, thr),
            'Applied only to the selected splits.',
            custom, order)

    return dict(metrics=metrics, metrics_calibrated=calibrated, threshold=best_thresh,
                metrics_prior_corrected=prior_corrected, metrics_custom=custom)

def run_training_pipeline(hp, data_opts, pie_path):
    """Menus, training, and both evaluation overlaps. The console-log redirect is always undone."""
    opts = pick_run_options(hp)
    data = prepare_data(opts, data_opts, pie_path)
    ident = choose_run_identity(opts, data, hp, pie_path)
    try:
        model, paths = start_run(opts, hp, data, ident, pie_path)
        saved, history = train_and_report(model, opts, hp, data, paths)
        results = evaluate_run(model, data, saved, paths, history, hp)
    finally:
        stop_console_log()
    return dict(model=model, paths=paths, saved_files_path=saved,
                history=history, opts=opts, **results)