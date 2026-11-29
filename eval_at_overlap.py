"""Re-score a saved checkpoint at one overlap. Does not train.

Re-windows this run's own tracks. It does not rebuild another paper's test list.

cd /d "D:\PIE codes\PIE"
python eval_at_overlap.py "D:\PIE codes\PIE_dataset\experiments\tensorflow\branchattn_temporal\gated_add_BAttnT7_bin_defaultSplit" 1
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from evaluate_saved_run import (
    _restore_loss_marker, _paths_for_existing_run, _check_pos_weight,
)
from pie_intent_helpers import compute_full_metrics, compute_multiclass_metrics
from train_helpers import load_ped_intents_pkl


def evaluate_at_overlap(run_dir, overlap, pie_path=None, split_name='test'):
    import json
    import pickle
    import tensorflow as tf
    from train_pipeline import prepare_data, setup_gpu, attach_bbox_branch
    from pie_intent_experiment import PIEIntentExperiment

    run_dir = os.path.abspath(run_dir)
    pie_path = os.path.abspath(pie_path or os.environ.get('PIE_PATH') or '')
    if not pie_path:
        raise RuntimeError('Pass pie_path or set PIE_PATH.')
    os.environ['PIE_PATH'] = pie_path
    overlap = float(overlap)
    tag = f"{split_name}_ov{str(overlap).replace('.', 'p')}"

    with open(os.path.join(run_dir, 'choices.json'), encoding='utf-8') as fid:
        choices = json.load(fid)
    with open(os.path.join(run_dir, 'hyperparams.json'), encoding='utf-8') as fid:
        saved_hp = json.load(fid)
    opts = dict(choices['opts'])
    hp = dict(choices['hp'])
    _restore_loss_marker(opts)
    data_opts = saved_hp['data_opts']
    chosen_decoder = list(choices['decoder_features'])

    if hp.get('deterministic_ops'):
        tf.config.experimental.enable_op_determinism()
    setup_gpu(tf)
    paths = _paths_for_existing_run(pie_path, run_dir)
    data = prepare_data(opts, data_opts, pie_path)
    data['data_opts']['decoder_input_type'] = chosen_decoder
    if 'bbox_branch' in chosen_decoder:
        attach_bbox_branch(data['train'], data['val'], data['test'])
    _check_pos_weight(choices.get('loss_name'), data.get('pos_weight'))

    model = PIEIntentExperiment(
        framework=hp['framework'],
        architecture=choices['architecture'],
        run_name=choices['run_name'],
        run_dir=run_dir,
        num_hidden_units=hp['hidden_units'],
        regularizer_val=hp['reg'],
        lstm_dropout=hp['lstm_dropout'],
        lstm_recurrent_dropout=hp['lstm_recurrent_dropout'],
        convlstm_num_filters=hp['convlstm_filters'],
        convlstm_kernel_size=hp['convlstm_kernel'],
        lstm_recurrent_activation=opts['rec_act'])
    model.flow_representation = opts.get('flow_representation', 'summary')
    model.flow_root = os.path.join(pie_path, 'extra', 'flow')
    model.use_visual = opts.get('use_visual', True)
    model.backbone_name = opts.get('backbone') or 'vgg16'
    model.normalize_decoder_bbox = opts.get('normalize_bbox', False)
    model.feature_norm = opts.get('feature_norm') or {}

    split = {'train': data['train'], 'val': data['val'], 'test': data['test']}[split_name]
    model.test_chunk(
        split, data['data_opts'], run_dir, visualize=False,
        results_suffix=f'_{tag}', overlap_override=overlap,
        feature_subset=split_name)
    y_prob, y_true = load_ped_intents_pkl(run_dir, tag)
    out_path = os.path.join(run_dir, f'metrics_{tag}.json')
    task = opts.get('task', 'binary')
    if task == '3class':
        metrics = compute_multiclass_metrics(y_true, y_prob, save_path=out_path)
    else:
        metrics = compute_full_metrics(y_true, y_prob, save_path=out_path, threshold=0.5)
    print(f"[overlap-eval] split={split_name} overlap={overlap} n={metrics['n_test_samples']}")
    print(f"[overlap-eval] positive_rate={metrics.get('positive_rate_gt', 'n/a')}")
    print(f"[overlap-eval] roc_auc={metrics['roc_auc']:.4f} balanced_acc={metrics['balanced_acc']:.4f}")
    print(f"[overlap-eval] this is your own re-windowing, not another paper's test list")
    print(f"[overlap-eval] wrote {out_path}")
    return metrics


if __name__ == '__main__':
    if len(sys.argv) not in (3, 4, 5):
        raise SystemExit(
            'usage: python eval_at_overlap.py <run_dir> <overlap> [pie_path] [split]')
    _pie = sys.argv[3] if len(sys.argv) >= 4 else None
    _split = sys.argv[4] if len(sys.argv) == 5 else 'test'
    evaluate_at_overlap(sys.argv[1], sys.argv[2], _pie, _split)