# architecture_registry.py
"""Interactive architecture registry. PIE is one option among others."""

ARCHITECTURES = {
    'pie_convlstm': {
        'desc': 'PIE paper: ConvLSTM on VGG + single LSTM on bbox/decoder',
        'fusion': 'pie',
        'feature_target': 'decoder',
    },
    'bbox_only': {
        'desc': 'BBox-only baseline (zero visual features, LSTM on bbox)',
        'fusion': 'pie',
        'feature_target': 'decoder',
        'zero_visual': True,
    },
    'pcpa': {
        'desc': 'PCPA-style: visual branch + bbox LSTM + shared extras + attention',
        'fusion': 'pcpa',
        'feature_target': 'decoder',
    },
    'branchattn': {
        'desc': 'Branch attention. Sub-menu: static_pool, temporal_concat, core_plus_extras, or gated_add. No temporal-encoder questions.',
        'fusion': 'branchattn',
        'feature_target': 'decoder',
    },
    'branchattn_temporal': {
        'desc': 'Same four fusion choices as branchattn, including gated_add. static_pool: temporal attention on every span including bbox. core_plus_extras and gated_add: temporal attention only on extra spans, not on the core. temporal_concat: no temporal attention.',
        'fusion': 'branchattn_temporal',
        'feature_target': 'decoder',
    },
    'encoder_extras': {
        'desc': 'Extras tiled into ConvLSTM channels (feature_target=encoder)',
        'fusion': 'pie',
        'feature_target': 'encoder',
    },
    'both': {
        'desc': 'Extras in both ConvLSTM channels and decoder LSTM',
        'fusion': 'pie',
        'feature_target': 'both',
    },
    'temporal_encoders': {
        'desc': 'PIE decoder + selectable temporal visual encoder (ConvLSTM2D / Transformer / S4 / S4D / Mamba)',
        'fusion': 'pie',
        'feature_target': 'decoder',
        'use_temporal_menu': True,
    },
    'decoder_only': {
        'desc': 'use_visual=False. One LSTM on the decoder matrix. No ConvLSTM, no visual_norm, no capacity.',
        'fusion': 'pie',
        'feature_target': 'decoder',
    },
}


def interactive_pick_architecture(default='pie_convlstm'):
    """Print menu and return chosen architecture name."""
    names = list(ARCHITECTURES.keys())
    print('\n--- Architecture ---')
    for i, name in enumerate(names, 1):
        meta = ARCHITECTURES[name]
        mark = ' *' if name == default else ''
        print(f'  {i}. {name}{mark} — {meta["desc"]}')
    raw = input(f'Select [1-{len(names)}] (default {default}): ').strip()
    if not raw:
        return default
    try:
        idx = int(raw) - 1
        if 0 <= idx < len(names):
            return names[idx]
    except ValueError:
        pass
    print('Invalid choice, using default')
    return default


def interactive_pick_branch_mode(default='static_pool'):
    """Sub-menu for branchattn and branchattn_temporal. Does not change other architectures."""
    modes = ['static_pool', 'temporal_concat', 'core_plus_extras', 'gated_add']
    print('\n--- Branch fusion ---')
    print(' 1. static_pool       Dense(visual) + one LSTM per column + softmax')
    print(' 2. temporal_concat   one LSTM, no branches')
    print(' 3. core_plus_extras  core LSTM + one LSTM per extra + softmax')
    print(' 4. gated_add         core always kept; one residual encoder per extra;')
    print('                      gate sees core and that feature; independent sigmoid')
    raw = input('Select [1-4] (default 1): ').strip()
    if not raw:
        return default
    try:
        idx = int(raw) - 1
        if 0 <= idx < len(modes):
            return modes[idx]
    except ValueError:
        pass
    print('Invalid choice, using static_pool')
    return 'static_pool'


def interactive_pick_branch_grouping():
    """Only used when branch_mode is gated_add.

    Enter keeps the old wiring: one residual LSTM per non-static column.
    '1,2' groups flow_* into one LSTM and pose* into another LSTM.
    It does not concatenate flow with pose. Static keys stay on one Dense.
    """
    print('\n--- gated_add grouping ---')
    print('  0. separate     old: one LSTM per feature  <-- default')
    print('  1. flow         concat flow_* summaries into ONE LSTM')
    print('  2. pose         concat pose* into ONE LSTM')
    print('  3. scene        concat cw/tl/pd/vh/st/sg into ONE LSTM')
    print('  Several groups are allowed: 1,2 or 1,2,3.')
    print('  Each number is its own LSTM. 1,2 does not glue flow onto pose.')
    catalog = {'1': 'flow', '2': 'pose', '3': 'scene'}
    while True:
        raw = input('[grouping] 0 or a list such as 1,2 [default: 0]: ').strip()
        if raw in ('', '0'):
            group_mode = 'separate'
            break
        parts = [p.strip() for p in raw.split(',') if p.strip()]
        if parts and all(p in catalog for p in parts):
            group_mode = ','.join(catalog[p] for p in dict.fromkeys(parts))
            break
        print('  ! use 0, or commas of 1, 2, 3. Example: 1,2')
    print('[scene_star] one gated message from each selected scene node into bbox.')
    print('             Not Scene-STGCN. Default is no.')
    print('             If yes, those scene nodes are NOT also given their own LSTM.')
    print('             They must be selected later in the decoder menu (cw_node, tl_node, ...).')
    star_raw = input('[scene_star] y/n [default: n]: ').strip().lower()
    use_star = star_raw in ('y', 'yes')
    print('[config] BRANCH_GROUP = %s' % group_mode)
    print('[config] SCENE_STAR   = %s' % use_star)
    return group_mode, use_star
    
def interactive_pick_aux_loss(default=0.0):
    """Total weight of the per-branch auxiliary losses. 0 = off (single loss, as before)."""
    print('\n--- Auxiliary per-branch loss (any multi-branch architecture) ---')
    print('  0   off (only the loss on the fused output)  <-- default')
    print('  >0  every branch gets its own sigmoid head; the TOTAL aux weight is split equally')
    print('      between the heads (main loss weight stays 1.0). Try 0.25 / 0.5 / 1.0.')
    raw = input(f'aux_loss_weight (default {default}): ').strip()
    if not raw:
        return float(default)
    try:
        value = float(raw)
        if value >= 0:
            return value
    except ValueError:
        pass
    print('Invalid value, aux loss off')
    return 0.0

def interactive_pick_fusion_mode(has_offline_features, default='pie_concat'):
    """Dead menu. Do not call.
    branchattn uses branch_mode. Option 8 uses temporal_fusion.
    This question used to be stored as opts['fusion_mode'] and never reached the graph.
    """
    raise RuntimeError(
        "interactive_pick_fusion_mode is not wired. "
        "Use branch_mode or temporal_fusion.")
    if not has_offline_features:
        return 'pie_concat'
    print('\n--- Fusion mode (when offline features are present) ---')
    print('  1. pie_concat *     RepeatVector + Concatenate all decoder features + one LSTM')
    print('  2. core_plus_extras Visual+bbox core LSTM + separate LSTM per extra feature + BranchAttnPool')
    raw = input(f'Select [1-2] (default {default}): ').strip()
    if not raw:
        return default
    if raw == '1':
        return 'pie_concat'
    if raw == '2':
        return 'core_plus_extras'
    print('Invalid choice, using pie_concat')
    return 'pie_concat'

def get_architecture_config(name):
    """Return fusion / feature_target / flags for the chosen architecture."""
    if name not in ARCHITECTURES:
        raise ValueError(f'Unknown architecture: {name}')
    cfg = ARCHITECTURES[name].copy()
    cfg['name'] = name
    return cfg