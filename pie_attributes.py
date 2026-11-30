"""
pie_attributes.py
Interactive attachment of ALL pedestrian attributes from annotations_attributes.
Leaky attributes are listed with explicit warnings but NEVER attached by default.
"""

import hashlib
import os
import pickle
import xml.etree.ElementTree as ET
import numpy as np

# Official mappings (from pie_data.py)
ATTR_SPEC = {
    'age':              {'width': 4, 'type': 'cat', 'map': {'child':0,'young':1,'adult':2,'senior':3}, 'safe': True},
    'gender':           {'width': 3, 'type': 'cat', 'map': {'n/a':0,'female':1,'male':2}, 'safe': True},
    'intersection':     {'width': 5, 'type': 'cat', 'map': {'midblock':0,'T':1,'T-left':2,'T-right':3,'four-way':4}, 'safe': True},
    'designated':       {'width': 1, 'type': 'bin', 'map': {'ND':0,'D':1}, 'safe': True},
    'signalized':       {'width': 4, 'type': 'cat', 'map': {'n/a':0,'C':1,'S':2,'CS':3}, 'safe': True},
    'traffic_direction':{'width': 1, 'type': 'bin', 'map': {'OW':0,'TW':1}, 'safe': True},
    'num_lanes':        {'width': 1, 'type': 'scalar', 'safe': True},
    'group_size':       {'width': 1, 'type': 'scalar', 'safe': True},
    'motion_direction': {'width': 3, 'type': 'cat', 'map': {'n/a':0,'LAT':1,'LONG':2}, 'safe': True},
    # LEAKY — listed but never attached
    'intention_prob':   {'width': 1, 'type': 'scalar', 'safe': False},
    'crossing':         {'width': 1, 'type': 'scalar', 'safe': False},
    'crossing_point':   {'width': 1, 'type': 'scalar', 'safe': False},
    'critical_point':   {'width': 1, 'type': 'scalar', 'safe': False},
    'exp_start_point':  {'width': 1, 'type': 'scalar', 'safe': False},
}

LEAKY_WARNING = (
    "  *** LEAKAGE WARNING ***  This is the ground-truth label or future timing. "
    "Using it as input is scientifically invalid and not comparable to any paper."
)

def _map_text(key, value):
    spec = ATTR_SPEC.get(key, {})
    if 'map' in spec:
        return spec['map'].get(str(value).strip(), 0)
    try:
        return float(value)
    except (ValueError, TypeError):
        return 0.0

def _attr_fingerprint(attr_root):
    rows = []
    for dirpath, _dirnames, files in os.walk(attr_root):
        for fname in sorted(files):
            if not fname.endswith('_attributes.xml'):
                continue
            path = os.path.join(dirpath, fname)
            stat = os.stat(path)
            rows.append('%s:%d:%d' % (path, int(stat.st_mtime), stat.st_size))
    return hashlib.md5('\n'.join(rows).encode('utf-8')).hexdigest()[:16]


def _index_attributes(pie_path):
    attr_root = os.path.join(pie_path, 'annotations_attributes')
    if not os.path.isdir(attr_root):
        print("[WARN] annotations_attributes not found at %s" % attr_root)
        return {}, set()
    cache_dir = os.path.join(pie_path, 'data_cache')
    os.makedirs(cache_dir, exist_ok=True)
    cache_path = os.path.join(
        cache_dir, 'attributes_index_%s.pkl' % _attr_fingerprint(attr_root))
    if os.path.isfile(cache_path):
        with open(cache_path, 'rb') as handle:
            payload = pickle.load(handle)
        print('[attributes] cache hit %s  pedestrians=%d' % (
            os.path.basename(cache_path), len(payload['index'])))
        return payload['index'], set(payload['found_keys'])
    index = {}
    found_keys = set()
    for setid in sorted(os.listdir(attr_root)):
        set_path = os.path.join(attr_root, setid)
        if not os.path.isdir(set_path):
            continue
        for fname in os.listdir(set_path):
            if not fname.endswith('_attributes.xml'):
                continue
            tree = ET.parse(os.path.join(set_path, fname))
            for ped in tree.findall('./pedestrian'):
                ped_id = ped.get('id')
                if not ped_id:
                    continue
                attrs = {}
                for k, v in ped.items():
                    if k == 'id':
                        continue
                    found_keys.add(k)
                    if k in ATTR_SPEC:
                        attrs[k] = _map_text(k, v)
                index[ped_id] = attrs
    with open(cache_path, 'wb') as handle:
        pickle.dump(
            {'index': index, 'found_keys': sorted(found_keys)},
            handle, protocol=pickle.HIGHEST_PROTOCOL)
    print('[attributes] indexed %d pedestrians' % len(index))
    print('[attributes] cache saved %s' % cache_path)
    return index, found_keys
    
def _pack_vector(attrs, selected):
    parts = []
    for key in selected:
        spec = ATTR_SPEC[key]
        val = attrs.get(key, 0)
        if spec['type'] == 'cat':
            oh = np.zeros(spec['width'], dtype=np.float32)
            idx = int(val) if 0 <= int(val) < spec['width'] else 0
            oh[idx] = 1.0
            parts.append(oh)
        else:
            parts.append(np.array([float(val)], dtype=np.float32))
    return np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)

def _first_str(x):
    while isinstance(x, (list, tuple, np.ndarray)):
        if len(x) == 0:
            return ''
        x = x[0]
    return str(x)


def attach_attributes(split, index, selected):
    """split: dict key -> list over tracks. Adds '<key>_node': list of (T, width)."""
    if not selected:
        return split
    id_key = next((k for k in ('pid', 'ped_id', 'ped_ids', 'id') if k in split), None)
    if id_key is None:
        raise KeyError('no pedestrian-id key in split; keys: %s' % sorted(split.keys()))
    out = dict(split)
    for key in selected:
        out[f'{key}_node'] = []
    missing = []
    for i in range(len(split['bbox'])):
        pid = _first_str(split[id_key][i]).split('__aug')[0]
        attrs = index.get(pid)
        if attrs is None:
            missing.append(pid)
        T = len(split['bbox'][i])
        for key in selected:
            if attrs is None:
                # a real zero row; _pack_vector({}) would silently set class 0 (e.g. 'child')
                vec = np.zeros(ATTR_SPEC[key]['width'], dtype=np.float32)
            else:
                vec = _pack_vector(attrs, [key])
            out[f'{key}_node'].append(np.tile(vec, (T, 1)).astype(np.float32))
    print('[attributes] id_key=%s  tracks=%d  id not in XML=%d' % (
        id_key, len(split['bbox']), len(missing)))
    if missing:
        print('[attributes] WARNING zero vector used for e.g. %s' % missing[:3])
    return out

def print_inventory(found_keys):
    print("\n=== ALL discovered attribute keys ===")
    safe = []
    leaky = []
    for k in sorted(found_keys):
        if k in ATTR_SPEC:
            if ATTR_SPEC[k]['safe']:
                safe.append(k)
            else:
                leaky.append(k)
        else:
            print(f"  {k}  (unknown, not mapped)")
    print("SAFE (can be attached):")
    for k in safe:
        print(f"  {k}  (width={ATTR_SPEC[k]['width']})")
    print("LEAKY (listed but NEVER attached):")
    for k in leaky:
        print(f"  {k}  {LEAKY_WARNING}")

def choose_attributes(found_keys):
    safe_keys = [k for k in ATTR_SPEC if ATTR_SPEC[k]['safe'] and k in found_keys]
    print("\n[pedestrian attributes] select SAFE features to attach:")
    for i, k in enumerate(safe_keys):
        w = ATTR_SPEC[k]['width']
        print(f"  [{i}] {k}_node  ({w} numbers per frame)")
    print("  [a] all safe")
    print("  [n] none")
    raw = input("Enter comma-separated indices, 'a' or 'n' [default: n]: ").strip().lower()
    if raw in ('n', ''):
        return []
    if raw == 'a':
        return safe_keys
    try:
        idxs = [int(x) for x in raw.split(',')]
        return [safe_keys[i] for i in idxs if 0 <= i < len(safe_keys)]
    except Exception:
        print("Invalid input, using none.")
        return []

def attach_interactive(train, val, test, pie_path):
    index, found_keys = _index_attributes(pie_path)
    print_inventory(found_keys)
    selected = choose_attributes(found_keys)
    print(f"[attributes] selected SAFE nodes: {[k+'_node' for k in selected]}")
    train = attach_attributes(train, index, selected)
    val = attach_attributes(val, index, selected)
    test = attach_attributes(test, index, selected)
    return train, val, test

if __name__ == '__main__':
    print("pie_attributes.py ready. Call attach_interactive() from train_pipeline.py")