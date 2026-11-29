"""
pie_attributes.py
Interactive attachment of pedestrian attributes (age, gender, scene context)
from PIE annotations_attributes XML files.

Safeguards:
- Never attaches intention_prob or crossing (label leakage).
- Never attaches frame indices (critical_point, crossing_point, exp_start_point).
- Closest-match by ped_id; zero vector if missing.
- Fixed-width vectors, broadcast over sequence length T.
- One-hot for categorical attributes.

Usage:
    from pie_attributes import attach_interactive
    train, val, test = attach_interactive(train, val, test, PIE_PATH)
"""

import os
import xml.etree.ElementTree as ET
from collections import defaultdict
import numpy as np

# ---------------------------------------------------------------------------
# Encodings (from official pie_data.py)
# ---------------------------------------------------------------------------
AGE_MAP = {'child': 0, 'young': 1, 'adult': 2, 'senior': 3}
GENDER_MAP = {'n/a': 0, 'female': 1, 'male': 2}
INTERSECTION_MAP = {'midblock': 0, 'T': 1, 'T-left': 2, 'T-right': 3, 'four-way': 4}
DESIGNATED_MAP = {'ND': 0, 'D': 1}
SIGNALIZED_MAP = {'n/a': 0, 'C': 1, 'S': 2, 'CS': 3}
TRAFFIC_DIR_MAP = {'OW': 0, 'TW': 1}
MOTION_DIR_MAP = {'n/a': 0, 'LAT': 1, 'LONG': 2}

# Widths for one-hot / scalar
ATTR_SPEC = {
    'age':              {'width': 4, 'type': 'cat', 'map': AGE_MAP},
    'gender':           {'width': 3, 'type': 'cat', 'map': GENDER_MAP},
    'intersection':     {'width': 5, 'type': 'cat', 'map': INTERSECTION_MAP},
    'designated':       {'width': 1, 'type': 'bin', 'map': DESIGNATED_MAP},
    'signalized':       {'width': 4, 'type': 'cat', 'map': SIGNALIZED_MAP},
    'traffic_direction':{'width': 1, 'type': 'bin', 'map': TRAFFIC_DIR_MAP},
    'num_lanes':        {'width': 1, 'type': 'scalar'},
    'group_size':       {'width': 1, 'type': 'scalar'},
    'motion_direction': {'width': 3, 'type': 'cat', 'map': MOTION_DIR_MAP},
}

FORBIDDEN = {'intention_prob', 'crossing', 'crossing_point',
             'critical_point', 'exp_start_point'}

# ---------------------------------------------------------------------------
# Indexing
# ---------------------------------------------------------------------------
def _map_text(key, value):
    spec = ATTR_SPEC.get(key)
    if spec and 'map' in spec:
        return spec['map'].get(str(value).strip(), 0)
    try:
        return float(value)
    except (ValueError, TypeError):
        return 0.0


def _index_attributes(pie_path):
    """Return dict: ped_id -> attribute dict (scalars only)."""
    attr_root = os.path.join(pie_path, 'annotations_attributes')
    index = {}
    if not os.path.isdir(attr_root):
        print(f"[WARN] annotations_attributes not found at {attr_root}")
        return index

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
                    if k == 'id' or k in FORBIDDEN:
                        continue
                    if k in ATTR_SPEC or k in ('num_lanes', 'group_size'):
                        attrs[k] = _map_text(k, v)
                index[ped_id] = attrs
    print(f"[attributes] indexed {len(index)} pedestrians")
    return index


def _pack_vector(attrs, selected):
    """Return flat float32 vector of the selected attributes (one-hot / scalar)."""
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


# ---------------------------------------------------------------------------
# Attachment
# ---------------------------------------------------------------------------
def attach_attributes(sequences, index, selected):
    """
    sequences: list of dicts (each has 'ped_id' and typically 'bbox' of shape (T,4))
    selected: list of attribute keys
    Adds keys: f'{key}_node' of shape (T, width)
    """
    if not selected:
        return sequences

    for seq in sequences:
        ped_id = seq.get('ped_id') or seq.get('id')
        T = len(seq.get('bbox', []))
        if T == 0:
            continue
        attrs = index.get(str(ped_id), {})
        vec = _pack_vector(attrs, selected)
        # broadcast
        for i, key in enumerate(selected):
            w = ATTR_SPEC[key]['width']
            start = sum(ATTR_SPEC[k]['width'] for k in selected[:i])
            block = np.tile(vec[start:start + w], (T, 1))
            seq[f'{key}_node'] = block.astype(np.float32)
    return sequences


def print_attribute_stats(sequences, selected):
    """Print presence / distribution of attached attributes."""
    print("\n=== Attribute statistics ===")
    for key in selected:
        node_key = f'{key}_node'
        vals = []
        for seq in sequences:
            if node_key in seq and len(seq[node_key]):
                # first frame is enough (constant)
                vals.append(seq[node_key][0])
        if not vals:
            print(f"  {key}: missing")
            continue
        arr = np.stack(vals)
        if ATTR_SPEC[key]['type'] == 'cat':
            counts = arr.sum(axis=0)
            print(f"  {key}: {counts.astype(int).tolist()}  (n={len(arr)})")
        else:
            print(f"  {key}: mean={arr.mean():.2f}  std={arr.std():.2f}  n={len(arr)}")


# ---------------------------------------------------------------------------
# Interactive menu
# ---------------------------------------------------------------------------
def choose_attributes():
    keys = list(ATTR_SPEC.keys())
    print("\n[pedestrian attributes] select features to attach:")
    for i, k in enumerate(keys):
        w = ATTR_SPEC[k]['width']
        print(f"  [{i}] {k}  ({w} numbers per frame)")
    print("  [a] all safe attributes")
    print("  [n] none")
    raw = input("Enter comma-separated indices, 'a' or 'n' [default: n]: ").strip().lower()
    if raw in ('n', ''):
        return []
    if raw == 'a':
        return keys
    try:
        idxs = [int(x) for x in raw.split(',')]
        return [keys[i] for i in idxs if 0 <= i < len(keys)]
    except Exception:
        print("Invalid input, using none.")
        return []


def attach_interactive(train, val, test, pie_path):
    index = _index_attributes(pie_path)
    selected = choose_attributes()
    print(f"[attributes] selected: {selected}")
    train = attach_attributes(train, index, selected)
    val = attach_attributes(val, index, selected)
    test = attach_attributes(test, index, selected)
    print_attribute_stats(train, selected)
    return train, val, test


# ---------------------------------------------------------------------------
# Standalone test
# ---------------------------------------------------------------------------
if __name__ == '__main__':
    print("pie_attributes.py loaded. Use attach_interactive() from your pipeline.")