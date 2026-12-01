"""Decoder matrix blocks and their scaling.

Columns 0:4 = main bbox (scaled by normalize_bbox in PIEIntent).
Every other selected feature is one block, in menu order (feature_spans).
Each block gets its own scaling from feature_norm: none / bbox_style / zscore.

feature_target
  decoder  extras stay in the decoder LSTM only (PIE paper)
  encoder  extras tiled over the 7x7 map as extra ConvLSTM channels
  both     tiled into ConvLSTM and also concatenated into the decoder LSTM
  (branchattn ignores this and always uses decoder: every block has its own branch)

fusion
  pie                  one ConvLSTM, repeat, concat, one LSTM, sigmoid
  pcpa                 ConvLSTM branch + bbox LSTM + ONE shared extras LSTM, then attention
  branchattn           sub-menu branch_mode, below
  branchattn_temporal  same sub-menu; temporal attention only where that mode says so

branch_mode, only when fusion is branchattn or branchattn_temporal
  static_pool        Dense on the Flatten vector, one LSTM per block, BranchAttnPool
  temporal_concat    RepeatVector of the raw Flatten, concat the whole decoder, one LSTM.
                     Same injection as fusion='pie'. Extra columns stay inside that LSTM.
  core_plus_extras   RepeatVector of the raw Flatten concatenated with bbox only, one core LSTM.
                     Each later block is its own LSTM, then BranchAttnPool.
                     Temporal attention is applied only to those extra LSTMs.

use_visual=False -> decoder-only model, no VGG16 input at all.
"""
import numpy as np
import tensorflow as tf
from keras.layers import (Concatenate, ConvLSTM2D, Dense, Dropout, Flatten, Input, LSTM,
                          RepeatVector, Conv2D, TimeDistributed, Add, Multiply,
                          GlobalAveragePooling2D)
from keras.models import Model
from visual_norm import ChannelStandardize, visual_op_order
from utils import PIE_IMG_WIDTH, PIE_IMG_HEIGHT
from visual_norm import ChannelStandardize
from visual_percentile import PositivePercentileScale
from static_branch import StaticFirstStep, STATIC_KEYS, add_static_gated

# gated_add only: constant per-track features share ONE gated Dense branch.
GROUP_STATIC_IN_GATED_ADD = True
# False: no aux head on the static branch (no direct "predict the label from
# per-track constants" loss, and the per-head aux weight is unchanged by it).
STATIC_AUX_HEAD = False

class SliceColumns(tf.keras.layers.Layer):
    def __init__(self, start, end=None, **kwargs):
        super().__init__(**kwargs)
        self.start = int(start)
        self.end = None if end is None else int(end)

    def call(self, x):
        return x[:, :, self.start:self.end]

    def get_config(self):
        config = super().get_config()
        config.update(start=self.start, end=self.end)
        return config


class BroadcastExtraChannels(tf.keras.layers.Layer):
    """(B,T,H,W,C) + (B,T,F) -> (B,T,H,W,C+F). F is constant across the map."""

    def call(self, inputs):
        maps, extra = inputs
        shape = tf.shape(maps)
        extra = extra[:, :, tf.newaxis, tf.newaxis, :]
        extra = tf.tile(extra, [1, 1, shape[2], shape[3], 1])
        return tf.concat([maps, extra], axis=-1)


class BranchAttention(tf.keras.layers.Layer):
    """Softmax over branch vectors of equal width. Output is one vector."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.score = Dense(1, name='branch_score')

    def call(self, branches):
        stacked = tf.stack(branches, axis=1)
        logits = tf.squeeze(self.score(stacked), axis=-1)
        weights = tf.nn.softmax(logits, axis=1)
        return tf.reduce_sum(stacked * weights[:, :, tf.newaxis], axis=1)

    def get_config(self):
        return super().get_config()


class AdditiveTemporalAttention(tf.keras.layers.Layer):
    """(B,T,D) -> (B,D): softmax over time with an additive (tanh) score."""

    def __init__(self, units=64, **kwargs):
        super().__init__(**kwargs)
        self.units = units
        self.hidden = Dense(units, activation='tanh')
        self.score = Dense(1, use_bias=False)

    def call(self, seq):
        w = tf.nn.softmax(tf.squeeze(self.score(self.hidden(seq)), -1), axis=1)
        return tf.reduce_sum(seq * w[:, :, tf.newaxis], axis=1)

    def get_config(self):
        config = super().get_config()
        config.update(units=self.units)
        return config


class BranchAttnPool(tf.keras.layers.Layer):
    """Softmax over N equal-width branch vectors, one score head PER branch."""

    def __init__(self, n_branches, return_weights=False, **kwargs):
        super().__init__(**kwargs)
        self.n_branches = int(n_branches)
        self.return_weights = return_weights
        self.scores = [Dense(1, name=f'score_{i}') for i in range(self.n_branches)]

    def call(self, branches):
        logits = tf.concat([s(b) for s, b in zip(self.scores, branches)], axis=1)
        w = tf.nn.softmax(logits, axis=1)
        pooled = tf.reduce_sum(tf.stack(branches, axis=1) * w[:, :, tf.newaxis], axis=1)
        return [pooled, w] if self.return_weights else pooled

    def get_config(self):
        config = super().get_config()
        config.update(n_branches=self.n_branches, return_weights=self.return_weights)
        return config

class Log1p(tf.keras.layers.Layer):
    """log(1 + max(x, 0)). VGG16 features are >= 0 after ReLU; the clamp only guards float noise."""

    def call(self, x):
        return tf.math.log1p(tf.maximum(x, 0.0))

    def get_config(self):
        return super().get_config()

CUSTOM_OBJECTS = {
    'SliceColumns': SliceColumns,
    'BroadcastExtraChannels': BroadcastExtraChannels,
    'BranchAttention': BranchAttention,
    'AdditiveTemporalAttention': AdditiveTemporalAttention,
    'BranchAttnPool': BranchAttnPool,
    'ChannelStandardize': ChannelStandardize,
    'Log1p': Log1p,
    'PositivePercentileScale': PositivePercentileScale,
    'StaticFirstStep': StaticFirstStep,
}
from scene_star import StarGraphStep
CUSTOM_OBJECTS['StarGraphStep'] = StarGraphStep
from temporal_encoders import CUSTOM_OBJECTS as _TEMPORAL_OBJECTS
CUSTOM_OBJECTS.update(_TEMPORAL_OBJECTS)

def make_sequence_branch(kind, feat, seq_in, units, lstm_kw, hp=None, dropout=0.0,
                         l2_value=0.0, attention=False):
    """(B, T, D) -> (B, units) for one decoder branch.
    kind='lstm' reproduces the original branch (same layer names).
    Other kinds: Dense(units) per step, dropout, temporal block, last step.
    attention=True is honoured only for 'lstm'."""
    if kind == 'lstm':
        out = LSTM(name=f'branch_{feat}', return_sequences=attention, **lstm_kw)(seq_in)
        if attention:
            out = AdditiveTemporalAttention(name=f'tattn_{feat}')(out)
        return out
    from temporal_encoders import (BRANCH_KINDS, TemporalTransformer, S4Layer, S4DLayer,
                                   MambaBlock, LastStep)
    if kind not in BRANCH_KINDS:
        raise ValueError(f'unknown branch temporal kind: {kind!r}')
    hp = dict(hp or {})
    n_state = int(hp.get('n_state', 16))
    n_layers = int(hp.get('num_layers', 1))
    x = Dense(units, kernel_regularizer=lstm_kw.get('kernel_regularizer'),
              name=f'bproj_{feat}')(seq_in)
    if dropout:
        x = Dropout(dropout, name=f'bdrop_{feat}')(x)
    if kind == 'transformer':
        heads = int(hp.get('num_heads', 4))
        if units % heads:
            raise ValueError(f'hidden units {units} not divisible by num_heads {heads}')
        return TemporalTransformer(
            units, num_heads=heads, num_layers=n_layers, ff_mult=int(hp.get('ff_mult', 4)),
            dropout=min(float(dropout), 0.1), l2_value=l2_value, causal=True,
            name=f'bblock_{feat}')(x)
    if kind == 's4':
        return S4Layer(units, n_state=n_state, name=f'bblock_{feat}')(x)
    if kind == 's4d':
        return S4DLayer(units, n_complex=n_state, name=f'bblock_{feat}')(x)
    for k in range(n_layers):
        x = MambaBlock(units, n_state=n_state, name=f'bblock_{feat}_{k}')(x)
    return LastStep(name=f'blast_{feat}')(x)

def bbox_log_ratio(block):
    """Same transform as PIEIntent._normalize_decoder_bbox, for any (..., 4) raw block."""
    x = np.asarray(block, dtype=np.float32)
    x1, y1, x2, y2 = x[..., 0], x[..., 1], x[..., 2], x[..., 3]
    w = np.maximum(x2 - x1, 1.0) / PIE_IMG_WIDTH
    h = np.maximum(y2 - y1, 1.0) / PIE_IMG_HEIGHT
    out = np.empty_like(x)
    out[..., 0] = 0.5 * (x1 + x2) / PIE_IMG_WIDTH
    out[..., 1] = y2 / PIE_IMG_HEIGHT
    out[..., 2] = np.log(h) / 5.0
    out[..., 3] = np.log(w) / 5.0
    return out


def scale_side_features(model, decoder_input, fit=False):
    """LEGACY global z-score on columns after bbox. Used only by runs without feature_norm."""
    mode = getattr(model, 'extra_norm', 'none')
    array = np.asarray(decoder_input, dtype=np.float32)
    if mode != 'zscore' or array.ndim != 3 or array.shape[-1] <= 4:
        return array
    extra = array[..., 4:]
    if fit or getattr(model, 'extra_norm_stats', None) is None:
        flat = extra.reshape(-1, extra.shape[-1])
        mean = flat.mean(axis=0)
        std = flat.std(axis=0)
        std[std < 1e-6] = 1.0
        model.extra_norm_stats = {
            'mean': mean.astype(np.float64).tolist(),
            'std': std.astype(np.float64).tolist(),
        }
        print(f"[config] extra z-score fit on {flat.shape[0]} rows, "
              f"width={flat.shape[1]} (bbox columns left raw)")
    mean = np.asarray(model.extra_norm_stats['mean'], dtype=np.float32)
    std = np.asarray(model.extra_norm_stats['std'], dtype=np.float32)
    out = array.copy()
    out[..., 4:] = (extra - mean) / std
    return out


def apply_feature_norms(model, decoder_input, spans, fit=False):
    """Per-block scaling from the menu (model.feature_norm).
    Blocks named bbox* are zeroed when model.zero_decoder_bbox is set (visual-only diagnostic).
    'bbox' itself is otherwise skipped: PIEIntent._normalize_decoder_bbox already handled it.
    Runs without feature_norm (old runs) use the legacy scale_side_features()."""
    norms = getattr(model, 'feature_norm', None)
    if norms is None:
        return scale_side_features(model, decoder_input, fit=fit)

    zero_bbox = getattr(model, 'zero_decoder_bbox', False)
    array = np.asarray(decoder_input, dtype=np.float32).copy()
    stats = dict(getattr(model, 'extra_norm_stats', None) or {})
    for key, start, end in (spans or []):
        if key.startswith('bbox') and zero_bbox:
            array[..., start:end] = 0.0
            continue
        if key == 'bbox':
            continue
        mode = norms.get(key, 'none')
        if mode == 'none':
            continue
        block = array[..., start:end]
        if mode == 'bbox_style':
            array[..., start:end] = bbox_log_ratio(block)
        elif mode == 'zscore':
            if fit:
                flat = block.reshape(-1, end - start)
                std = flat.std(axis=0)
                std[std < 1e-6] = 1.0
                stats[key] = {'mean': flat.mean(axis=0).tolist(), 'std': std.tolist()}
                print(f"[config] z-score '{key}' fit on {flat.shape[0]} rows (train only)")
            elif key not in stats:
                raise RuntimeError(
                    f"no train statistics for '{key}': this model was not trained with "
                    f"that feature. Refusing to fit on val/test.")
            mean = np.asarray(stats[key]['mean'], dtype=np.float32)
            std = np.asarray(stats[key]['std'], dtype=np.float32)
            array[..., start:end] = (block - mean) / std
        elif isinstance(mode, str) and mode.startswith('x') and mode[1:].replace('.', '', 1).isdigit():
            factor = float(mode[1:])
            array[..., start:end] = block * factor
            if fit:
                print(f"[config] constant scale '{key}' x{factor}")
        else:
            raise ValueError(f"unknown feature_norm {mode!r} for {key!r}")
    model.extra_norm_stats = stats
    return array


def restore_routing(model, hyperparams):
    """Copy routing flags saved at train time onto a reloaded experiment.
    Old runs: no 'use_visual' -> True; no 'feature_norm' -> None (legacy scaling)."""
    if not hyperparams:
        return
    model.feature_target = hyperparams.get('feature_target', 'decoder')
    model.fusion = hyperparams.get('fusion', 'pie')
    model.branch_mode = hyperparams.get('branch_mode')
    model.branch_mode = hyperparams.get('branch_mode')
    model.branch_group_mode = hyperparams.get('branch_group_mode', getattr(model, 'branch_group_mode', 'separate'))
    if 'use_scene_graph' in hyperparams:
        model.use_scene_graph = bool(hyperparams.get('use_scene_graph'))
    model.branch_temporal_kind = hyperparams.get('branch_temporal_kind')
    model.branch_temporal_hp = hyperparams.get('branch_temporal_hp')
    model.branch_visual_encoder = hyperparams.get('branch_visual_encoder')
    model.branch_visual_hp = hyperparams.get('branch_visual_hp')
    model.temporal_fusion = hyperparams.get('temporal_fusion', 'pie_concat')
    model.extra_norm = hyperparams.get('extra_norm', 'none')
    model.extra_norm_stats = hyperparams.get('extra_norm_stats')
    model.feature_norm = hyperparams.get('feature_norm')
    model.use_visual = hyperparams.get('use_visual', True)
    model.backbone_name = hyperparams.get('backbone', 'vgg16')
    model.capacity = hyperparams.get('capacity')
    model.visual_norm = hyperparams.get('visual_norm')
    model.percentile_scale = hyperparams.get('percentile_scale')
    model.pose_scale = hyperparams.get('pose_scale', 'bbox_relative')
    model.zero_decoder_bbox = hyperparams.get('zero_decoder_bbox', False)
    model.flow_representation = hyperparams.get('flow_representation', 'summary')
    model.flow_root = hyperparams.get('flow_root')
    spans = hyperparams.get('feature_spans')
    model.feature_spans = [tuple(s) for s in spans] if spans else None


def _build_decoder_only(intent):
    """Decoder-only model: one LSTM over the decoder matrix. No VGG16 input."""
    width = int(intent._decoder_input_size)
    dec_in = Input(shape=(intent._decoder_seq_length, width), name='decoder_input')
    hidden = LSTM(
        units=intent._num_hidden_units,
        dropout=intent._lstm_dropout,
        recurrent_dropout=intent._lstm_recurrent_dropout,
        kernel_regularizer=intent._kernel_regularizer,
        recurrent_regularizer=intent._recurrent_regularizer,
        bias_regularizer=intent._bias_regularizer,
        activation=intent._activation,
        recurrent_activation=intent._lstm_recurrent_activation,
        name='decoder_network')(dec_in)
    head_act = getattr(intent, "_head_activation", "sigmoid")
    output = Dense(
        intent._decoder_dense_output_size, activation=head_act,
        kernel_regularizer=intent._kernel_regularizer,
        bias_regularizer=intent._bias_regularizer,
        name="decoder_dense")(hidden)
    print(f"[config] decoder-only model: decoder_width={width}")
    return Model(inputs=dec_in, outputs=output, name='model')


def build_intention_model(intent):
    """Build decoder-only, pie, pcpa or branchattn. Reads routing flags from the PIEIntent instance."""
    if not getattr(intent, 'use_visual', True):
        return _build_decoder_only(intent)

    target = getattr(intent, 'feature_target', 'decoder')
    fusion = getattr(intent, 'fusion', 'pie')
    units = intent._num_hidden_units
    width = int(intent._decoder_input_size)
    extra_width = max(0, width - 4)
    if extra_width == 0 and target != 'decoder':
        print("[config] no extra columns; feature_target forced to decoder")
        target = 'decoder'
    if fusion in ('branchattn', 'branchattn_temporal') and target != 'decoder':
        print("[config] branchattn: feature_target forced to decoder (no tiling onto the VGG map)")
        target = 'decoder'
    attn_weights = None
    flow_in = None
    flow_seq = None
    print(f"[config] fusion={fusion} feature_target={target} "
          f"decoder_width={width} extra_width={extra_width}")

    maps_in = Input(
        shape=(intent._sequence_length,) + intent.context_model.output_shape[1:],
        name='encoder_input')
    if getattr(intent, 'zero_visual', False):
        maps = tf.zeros_like(maps_in)
    else:
        maps = maps_in

    vn = getattr(intent, 'visual_norm', None)
    if getattr(intent, 'zero_visual', False):
        vn = None
    cap = getattr(intent, 'capacity', None) or {}

    ops = visual_op_order(vn, cap)
    print(f"[visual_pipeline] graph order: VGG -> {' -> '.join(ops) if ops else '(raw)'} -> ConvLSTM")
    for op in ops:
        if op == 'standardize':
            maps = ChannelStandardize(vn['mean'], vn['std'], name='visual_standardize')(maps)
        else:
            maps = Log1p(name='log1p_input')(maps)
    # Optional positive-percentile scaling (no centering, no clipping)
    pscale = getattr(intent, 'percentile_scale', None)
    if pscale and not getattr(intent, 'zero_visual', False):
        from visual_percentile import PositivePercentileScale
        maps = PositivePercentileScale(pscale['scales'], name='visual_percentile')(maps)
        print("[visual_pipeline] applied PositivePercentileScale")
    channels = maps.shape[-1]
    if channels is not None and int(channels) != 512:
        maps = TimeDistributed(
            Conv2D(512, 1, name="backbone_to_512"),
            name="backbone_project")(maps)
        print(f"[visual] 1x1 projection {int(channels)} -> 512 after visual norm, before ConvLSTM")

    if cap.get('input_reduce'):
        maps = TimeDistributed(Conv2D(cap['input_reduce'], 1, name='input_reduce_conv'),
                            name='input_reduce')(maps)

    dec_in = Input(
        shape=(intent._decoder_seq_length, width),
        name='decoder_input')
    bbox = SliceColumns(0, 4, name='bbox_slice')(dec_in)

    if target in ('encoder', 'both') and extra_width > 0:
        extra = SliceColumns(4, None, name='extra_slice_enc')(dec_in)
        maps = BroadcastExtraChannels(name='tile_extra')([maps, extra])

    rs = bool(cap.get("return_sequences", False))
    visual_encoder = getattr(intent, 'branch_visual_encoder', None)
    custom_visual = (bool(visual_encoder) and visual_encoder != 'convlstm2d'
                     and fusion in ('branchattn', 'branchattn_temporal'))
    if custom_visual:
        if rs:
            raise ValueError("custom branch visual encoder needs ConvLSTM return_sequences=False")
        from temporal_encoders import build_visual_context
        vhp = dict(getattr(intent, 'branch_visual_hp', None) or {})
        visual = build_visual_context(
            visual_encoder, maps,
            d_model=vhp.get('d_model', 128),
            convlstm_filters=vhp.get('convlstm_filters', intent._convlstm_num_filters),
            convlstm_kernel=vhp.get('convlstm_kernel', intent._convlstm_kernel_size),
            n_state=vhp.get('n_state', 64 if visual_encoder in ('s4', 's4d') else 16),
            num_heads=vhp.get('num_heads', 4), num_layers=vhp.get('num_layers', 2),
            ff_mult=vhp.get('ff_mult', 4), mimo_rank=vhp.get('mimo_rank', 4),
            dropout=intent._lstm_dropout,
            recurrent_dropout=intent._lstm_recurrent_dropout,
            recurrent_activation=intent._lstm_recurrent_activation,
            l2_value=intent.reg_value)
        if cap.get('encoder_reduce'):
            print("[capacity] encoder_reduce is not applied to a custom visual encoder")
        print(f"[config] branch visual encoder = {visual_encoder} {vhp}")
    else:
        conv = ConvLSTM2D(
            filters=intent._convlstm_num_filters,
            kernel_size=intent._convlstm_kernel_size,
            kernel_regularizer=intent._kernel_regularizer,
            recurrent_regularizer=intent._recurrent_regularizer,
            bias_regularizer=intent._bias_regularizer,
            dropout=intent._lstm_dropout,
            recurrent_dropout=intent._lstm_recurrent_dropout,
            return_sequences=rs,
            name='conv_lstm2d')(maps)
        if cap.get('encoder_reduce'):
            if rs:
                conv = TimeDistributed(
                    Conv2D(cap['encoder_reduce'], 1, name='encoder_reduce_conv'),
                    name='encoder_reduce')(conv)
            else:
                conv = Conv2D(cap['encoder_reduce'], 1, name='encoder_reduce')(conv)
        if rs:
            visual = TimeDistributed(Flatten(name='encoder_flatten'), name='td_flatten')(conv)
            # visual shape: (B, T, flat)
        else:
            visual = Flatten(name='encoder_flatten')(conv)

    lstm_kw = dict(
        units=units,
        dropout=intent._lstm_dropout,
        recurrent_dropout=intent._lstm_recurrent_dropout,
        kernel_regularizer=intent._kernel_regularizer,
        recurrent_regularizer=intent._recurrent_regularizer,
        bias_regularizer=intent._bias_regularizer,
        activation=intent._activation,
        recurrent_activation=intent._lstm_recurrent_activation)
    extra_do = getattr(intent, 'extra_input_dropout', None)
    extra_do = intent._lstm_dropout if extra_do is None else float(extra_do)
    extra_kw = {**lstm_kw, 'dropout': extra_do}
    print(f"[config] extra_input_dropout={extra_do} (core keeps {intent._lstm_dropout})")
    if fusion == 'pie':
        if rs:
            # visual is already (B, T, flat); no RepeatVector needed
            side = bbox if target == 'encoder' else dec_in
            fused = Concatenate(axis=2, name='concatenate')([visual, side])
        else:
            repeated = RepeatVector(intent._decoder_seq_length)(visual)
            side = bbox if target == 'encoder' else dec_in
            fused = Concatenate(axis=2, name='concatenate')([repeated, side])
        hidden = LSTM(name='decoder_network', **lstm_kw)(fused)

    elif fusion == 'pcpa':
        vis_h = Dense(units, activation='tanh', name='vis_proj',
                      kernel_regularizer=intent._kernel_regularizer)(visual)
        bbox_h = LSTM(name='bbox_branch', **lstm_kw)(bbox)
        branches = [vis_h, bbox_h]
        names = ['visual', 'bbox']
        if extra_width > 0 and target != 'encoder':
            extra = SliceColumns(4, None, name='extra_slice_branch')(dec_in)
            branches.append(LSTM(name='extra_branch', **lstm_kw)(extra))
            names.append('extras')
        hidden = BranchAttention(name='branch_attention')(branches)
        intent.branch_names = names

    elif fusion in ('branchattn', 'branchattn_temporal'):
        spans = getattr(intent, 'feature_spans', None)
        assert spans and spans[0][0] == 'bbox', f"feature_spans missing or bbox not first: {spans}"
        temporal = fusion == 'branchattn_temporal'
        mode = getattr(intent, 'branch_mode', None) or 'static_pool'
        print(f"[config] branch_mode={mode} temporal_attention={temporal}")
        branch_kind = getattr(intent, 'branch_temporal_kind', None) or 'lstm'
        branch_hp = dict(getattr(intent, 'branch_temporal_hp', None) or {})
        attn = temporal and branch_kind == 'lstm'
        if temporal and not attn:
            print(f"[warning] additive temporal attention exists only for lstm branches; "
                  f"ignored for '{branch_kind}'")
        if mode == 'temporal_concat' and branch_kind != 'lstm':
            print(f"[warning] temporal_concat has no branches; branch kind '{branch_kind}' ignored")
        print(f"[config] branch_temporal_kind={branch_kind} {branch_hp}")
        if getattr(intent, 'flow_representation', 'summary') == 'dense':
            if mode == 'temporal_concat':
                raise ValueError('dense flow has no branch in temporal_concat. Choose gated_add, core_plus_extras, or static_pool.')
            flow_in = Input(
                shape=(intent._decoder_seq_length, 32, 32, 2),
                name='flow_input')
            flow_seq = TimeDistributed(GlobalAveragePooling2D(), name='flow_gap')(
                TimeDistributed(
                    Conv2D(16, 3, padding='same', activation='relu'),
                    name='flow_conv_time')(flow_in))
            print('[flow dense] input (15, 32, 32, 2) -> Conv2D 16 per frame -> GAP -> (15, 16) -> branch flow_dense')
        if mode == 'static_pool':
            vis_h = Dense(units, activation='tanh', name='vis_proj',
                          kernel_regularizer=intent._kernel_regularizer)(visual)
            branches = [vis_h]
            for feat_name, start, end in spans:
                part = SliceColumns(start, end, name=f'slice_{feat_name}')(dec_in)
                out = make_sequence_branch(
                    branch_kind, feat_name, part, units, extra_kw, hp=branch_hp,
                    dropout=extra_do, l2_value=intent.reg_value, attention=attn)
                branches.append(out)
            if flow_seq is not None:
                branches.append(make_sequence_branch(
                    branch_kind, 'flow_dense', flow_seq, units, extra_kw, hp=branch_hp,
                    dropout=extra_do, l2_value=intent.reg_value, attention=attn))
            hidden, attn_weights = BranchAttnPool(
                len(branches), return_weights=True, name='branch_attention')(branches)
            intent.branch_names = ['visual'] + [s[0] for s in spans] + (
                ['flow_dense'] if flow_seq is not None else [])

        elif mode == 'temporal_concat':
            if temporal:
                print('[warning] temporal_concat uses one LSTM; additive temporal attention is not applied')
            if extra_width > 0:
                print('[warning] temporal_concat keeps extra columns inside the one LSTM, not as branches')
            repeated = RepeatVector(intent._decoder_seq_length)(visual)
            hidden = LSTM(name='decoder_network', **lstm_kw)(
                Concatenate(axis=2, name='concatenate')([repeated, dec_in]))
            intent.branch_names = ['pie_concat']

        elif mode == 'core_plus_extras':
            repeated = RepeatVector(intent._decoder_seq_length)(visual)
            core = LSTM(name='core_decoder', **lstm_kw)(
                Concatenate(axis=2, name='core_concat')([repeated, bbox]))
            branches = [core]
            names = ['core_bbox_visual']
            for feat_name, start, end in spans:
                if feat_name == 'bbox':
                    continue
                part = SliceColumns(start, end, name=f'slice_{feat_name}')(dec_in)
                out = make_sequence_branch(
                    branch_kind, feat_name, part, units, extra_kw, hp=branch_hp,
                    dropout=extra_do, l2_value=intent.reg_value, attention=attn)
                branches.append(out)
                names.append(feat_name)
            if flow_seq is not None:
                branches.append(make_sequence_branch(
                    branch_kind, 'flow_dense', flow_seq, units, extra_kw, hp=branch_hp,
                    dropout=extra_do, l2_value=intent.reg_value, attention=attn))
                names.append('flow_dense')
            if len(branches) == 1:
                hidden = core
            else:
                hidden, attn_weights = BranchAttnPool(
                    len(branches), return_weights=True, name='branch_attention')(branches)
            intent.branch_names = names

        elif mode == 'gated_add':
            repeated = RepeatVector(intent._decoder_seq_length)(visual)
            core = LSTM(name='core_decoder', **lstm_kw)(
                Concatenate(axis=2, name='core_concat')([repeated, bbox]))
            branches = [core]
            names = ['core_bbox_visual']
            residual = core
            gates = []
            gate_names = []
            static_ranges = []
            group_mode = getattr(intent, 'branch_group_mode', None) or 'separate'
            use_star = bool(getattr(intent, 'use_scene_graph', False))
            scene_keys = {
                'cw_node', 'tl_node', 'pd_node', 'vh_node', 'st_node', 'sg_node',
            }
            legacy = {
                'separate': set(),
                'flow': {'flow'},
                'pose': {'pose'},
                'scene': {'scene'},
                'flow_pose': {'flow', 'pose'},
                'flow_pose_scene': {'flow', 'pose', 'scene'},
            }
            if group_mode in legacy:
                groups = legacy[group_mode]
            else:
                groups = {part.strip() for part in str(group_mode).split(',') if part.strip()}
            group_flow = 'flow' in groups
            group_pose = 'pose' in groups
            group_scene = ('scene' in groups) and not use_star
            print('[config] gated_add group_mode=%s parsed=%s scene_star=%s' % (
                group_mode, sorted(groups), use_star))

            flow_group = []
            pose_group = []
            scene_group = []
            other_spans = []
            for feat_name, start, end in spans:
                if feat_name == 'bbox':
                    continue
                if GROUP_STATIC_IN_GATED_ADD and feat_name in STATIC_KEYS:
                    static_ranges.append((start, end))
                    continue
                if use_star and feat_name in scene_keys:
                    scene_group.append((feat_name, start, end))
                    continue
                if group_flow and feat_name.startswith('flow_') and feat_name != 'flow_dense':
                    flow_group.append((feat_name, start, end))
                elif group_pose and feat_name.startswith('pose'):
                    pose_group.append((feat_name, start, end))
                elif group_scene and feat_name in scene_keys:
                    scene_group.append((feat_name, start, end))
                else:
                    other_spans.append((feat_name, start, end))

            def _add_branch(part, name):
                nonlocal residual
                rel = make_sequence_branch(
                    branch_kind, name, part, units, extra_kw, hp=branch_hp,
                    dropout=extra_do, l2_value=intent.reg_value, attention=attn)
                gate = Dense(1, activation='sigmoid', name='gate_%s' % name)(
                    Concatenate(name='gate_in_%s' % name)([core, rel]))
                residual = Add(name='add_%s' % name)([
                    residual,
                    Multiply(name='gated_%s' % name)([gate, rel]),
                ])
                branches.append(rel)
                names.append(name)
                gates.append(gate)
                gate_names.append(name)

            for feat_name, start, end in other_spans:
                part = SliceColumns(start, end, name='slice_%s' % feat_name)(dec_in)
                _add_branch(part, feat_name)

            def _add_concat_group(group, group_name):
                if len(group) > 1:
                    parts = [
                        SliceColumns(start, end, name='slice_%s' % feat_name)(dec_in)
                        for feat_name, start, end in group
                    ]
                    combined = Concatenate(name='%s_cat' % group_name)(parts)
                    print('[config] %s concatenated: %s' % (
                        group_name, [item[0] for item in group]))
                    _add_branch(combined, group_name)
                elif group:
                    feat_name, start, end = group[0]
                    part = SliceColumns(start, end, name='slice_%s' % feat_name)(dec_in)
                    _add_branch(part, feat_name)

            if group_flow:
                _add_concat_group(flow_group, 'flow_group')
            if group_pose:
                _add_concat_group(pose_group, 'pose_group')
            if group_scene and not use_star:
                _add_concat_group(scene_group, 'scene_group')

            if use_star:
                if not scene_group:
                    print('[warning] scene_star is on but no cw/tl/pd/vh/st/sg '
                          'column was selected. Star branch skipped.')
                else:
                    from scene_star import StarGraphStep
                    scene_parts = [
                        SliceColumns(start, end, name='slice_%s' % feat_name)(dec_in)
                        for feat_name, start, end in scene_group
                    ]
                    graph_seq = StarGraphStep(
                        units, n_nodes=1 + len(scene_parts), name='scene_star')(
                        [bbox] + scene_parts)
                    print('[config] scene_star center=bbox neighbors=%s' % (
                        [item[0] for item in scene_group],))
                    _add_branch(graph_seq, 'scene_star')

            if flow_seq is not None:
                rel = make_sequence_branch(
                    branch_kind, 'flow_dense', flow_seq, units, extra_kw, hp=branch_hp,
                    dropout=extra_do, l2_value=intent.reg_value, attention=attn)
                gate = Dense(1, activation='sigmoid', name='gate_flow_dense')(
                    Concatenate(name='gate_in_flow_dense')([core, rel]))
                residual = Add(name='add_flow_dense')([
                    residual, Multiply(name='gated_flow_dense')([gate, rel])])
                branches.append(rel)
                names.append('flow_dense')
                gates.append(gate)
                gate_names.append('flow_dense')
            if static_ranges:
                residual, static_h, static_gate = add_static_gated(
                    dec_in, core, residual, static_ranges, units,
                    kernel_regularizer=lstm_kw.get('kernel_regularizer'))
                gates.append(static_gate)
                gate_names.append('static')
                if STATIC_AUX_HEAD:
                    branches.append(static_h)
                    names.append('static')
                print('[config] static branch: %d constant columns -> one gated Dense (no LSTM), '
                      'aux head=%s' % (sum(b - a for a, b in static_ranges), STATIC_AUX_HEAD))
            hidden = residual
            intent.branch_names = names
            intent.gate_names = gate_names
            if gates:
                attn_weights = Concatenate(axis=1, name='gate_stack')(gates)
                print('[config] gated_add: core always kept; %d independent residual gates' % len(gates))
                print('[config] gated_add: branch_kind=%s temporal_attention=%s' % (
                    branch_kind, attn))
                print('[warning] gates are independent sigmoids, not a softmax. '
                      'A gate near 0 drops only its own residual. The core stays.')
                if not attn and branch_kind == 'lstm':
                    print('[warning] additive temporal attention is off '
                          '(architecture is not branchattn_temporal). Each residual uses the last step.')
            else:
                print('[config] gated_add: no extra features selected; core only')
        else:
            raise ValueError(f'unknown branch_mode: {mode!r}')

    else:
        raise ValueError(f"unknown fusion: {fusion!r}")


    # --- Auxiliary heads for multimodal learning (optional) ---
    use_aux_loss = getattr(intent, 'use_aux_loss', False)
    aux_outputs = []
    if use_aux_loss and fusion in ('branchattn', 'branchattn_temporal'):

        for i, branch in enumerate(branches):
            aux = Dense(
                intent._decoder_dense_output_size,
                activation=getattr(intent, '_head_activation', 'sigmoid'),
                kernel_regularizer=intent._kernel_regularizer,
                bias_regularizer=intent._bias_regularizer,
                name=f'aux_head_{i}'
            )(branch)
            aux_outputs.append(aux)

    head_act = getattr(intent, "_head_activation", "sigmoid")
    output = Dense(
        intent._decoder_dense_output_size, activation=head_act,
        kernel_regularizer=intent._kernel_regularizer,
        bias_regularizer=intent._bias_regularizer,
        name="decoder_dense")(hidden)
    model_inputs = [maps_in, dec_in] if flow_in is None else [maps_in, dec_in, flow_in]
    if aux_outputs:

        model = Model(
            inputs=model_inputs,
            outputs=[output] + aux_outputs,
            name='model'
        )
        intent.aux_output_count = len(aux_outputs)
    else:
        model = Model(inputs=model_inputs, outputs=output, name='model')
        intent.aux_output_count = 0

    if attn_weights is not None:
        intent.attention_model = Model(inputs=model_inputs, outputs=attn_weights)
    # --- Auxiliary heads for multimodal learning (optional) ---
    intent.aux_train_model = None
    intent.aux_head_names = []
    aux_weight = float(getattr(intent, 'aux_loss_weight', 0.0) or 0.0)

    # Generalized: any fusion that produced a list of branches can have aux heads
    if (aux_weight > 0
            and 'branches' in locals()
            and len(branches) > 1
            and hasattr(intent, 'branch_names')
            and len(branches) == len(intent.branch_names)):
        heads = []
        for name, branch in zip(intent.branch_names, branches):
            heads.append(Dense(
                intent._decoder_dense_output_size,
                activation=getattr(intent, '_head_activation', 'sigmoid'),
                kernel_regularizer=intent._kernel_regularizer,
                bias_regularizer=intent._bias_regularizer,
                name=f'aux_{name}')(branch))
        intent.aux_head_names = [f'aux_{n}' for n in intent.branch_names]
        intent.aux_train_model = Model(
            inputs=model_inputs,
            outputs=[output] + heads,
            name='model_aux')
        print(f"[config] aux heads (train only): {intent.aux_head_names}")
    elif aux_weight > 0:
        print("[warning] aux_loss_weight > 0 ignored: no multi-branch structure found")
    return model