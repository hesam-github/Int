"""Closest ground-truth scene object per class, one vector per frame.

These are the location nodes of Scene-STGCN, not that paper's graph and
not its VGG crop of the object. Boxes come from the current frame of
annotations/*_annt.xml only. No later frame is read.

Transit station is not its own XML label. Official pie_data.py stores
bus_stop and train_stop as the type of label 'sign'. Those two types are
the station node. The other sign types are the traffic-sign node.

Pedestrian attributes (age, gender, intention_prob) are not written.
intention_prob is the human label.
"""

import hashlib
import os
import pickle
import sys
import xml.etree.ElementTree as ET

import numpy as np

STATE_NAMES = ('undefined', 'red', 'yellow', 'green')
STATE_TO_ID = {'__undefined__': 0, 'red': 1, 'yellow': 2, 'green': 3}
STATION_TYPES = ('bus_stop', 'train_stop')

PAPER_NODES = (
    ('pd_node', 'other pedestrian (not the target)', 'pedestrian'),
    ('vh_node', 'vehicle', 'vehicle'),
    ('tl_node', 'traffic light + lamp state', 'traffic_light'),
    ('st_node', 'transit station (sign type bus_stop or train_stop)', 'station'),
    ('sg_node', 'traffic sign (every other sign type)', 'sign'),
    ('cw_node', 'crosswalk', 'crosswalk'),
)
PAPER_BEST = ('cw_node', 'tl_node')
PAPER_ALL = tuple(key for key, _text, _kind in PAPER_NODES)


def _center(box):
    return (0.5 * (box[0] + box[2]), 0.5 * (box[1] + box[3]))


def _iou(a, b):
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    denom = area_a + area_b - inter
    if denom <= 0.0:
        return 0.0
    return inter / denom


def _attr(box, name):
    node = box.find('./attribute[@name="%s"]' % name)
    if node is None or node.text is None:
        return None
    return node.text.strip()


def _parse_video(xml_path):
    tree = ET.parse(xml_path)
    size = tree.find('./meta/task/original_size')
    width = float(size.findtext('width') or 1920)
    height = float(size.findtext('height') or 1080)
    objects = []
    labels = {}
    for track in tree.findall('./track'):
        label = track.get('label')
        frames = {}
        ident = None
        for box in track.findall('./box'):
            if int(box.get('outside') or 0) == 1:
                continue
            frame = int(box.get('frame'))
            rect = [
                float(box.get('xtl')), float(box.get('ytl')),
                float(box.get('xbr')), float(box.get('ybr')),
            ]
            kind = _attr(box, 'type')
            state = _attr(box, 'state')
            if ident is None:
                ident = _attr(box, 'id')
            frames[frame] = (rect, kind, state)
        if not frames:
            continue
        labels[label] = labels.get(label, 0) + 1
        objects.append({'label': label, 'id': ident, 'frames': frames})
    return {'width': width, 'height': height, 'objects': objects, 'labels': labels}


def _scene_fingerprint(root):
    rows = []
    for dirpath, _dirnames, files in os.walk(root):
        for fname in sorted(files):
            if not fname.endswith('_annt.xml'):
                continue
            path = os.path.join(dirpath, fname)
            stat = os.stat(path)
            rows.append('%s:%d:%d' % (path, int(stat.st_mtime), stat.st_size))
    return hashlib.md5('\n'.join(rows).encode('utf-8')).hexdigest()[:16]


def _index_annotations(pie_path):
    root = os.path.join(pie_path, 'annotations')
    if not os.path.isdir(root):
        raise SystemExit('annotations folder not found: %s' % root)
    cache_dir = os.path.join(pie_path, 'data_cache')
    os.makedirs(cache_dir, exist_ok=True)
    cache_path = os.path.join(cache_dir, 'scene_index_%s.pkl' % _scene_fingerprint(root))
    if os.path.isfile(cache_path):
        with open(cache_path, 'rb') as handle:
            payload = pickle.load(handle)
        index = payload['index']
        totals = payload['totals']
        print('[scene] cache hit %s  videos=%d' % (
            os.path.basename(cache_path), len(index)))
    else:
        index = {}
        totals = {}
        sets = [name for name in sorted(os.listdir(root)) if name.startswith('set')]
        for set_id in sets:
            folder = os.path.join(root, set_id)
            names = [name for name in sorted(os.listdir(folder)) if name.endswith('_annt.xml')]
            for name in names:
                vid = name[: -len('_annt.xml')]
                parsed = _parse_video(os.path.join(folder, name))
                index[(set_id, vid)] = parsed
                for label, count in parsed['labels'].items():
                    totals[label] = totals.get(label, 0) + count
                print('[scene] indexed %s/%s  tracks=%d' % (
                    set_id, vid, len(parsed['objects'])))
        with open(cache_path, 'wb') as handle:
            pickle.dump({'index': index, 'totals': totals}, handle,
                        protocol=pickle.HIGHEST_PROTOCOL)
        print('[scene] cache saved %s' % cache_path)
    print('[scene] track counts by XML label:')
    for label in sorted(totals):
        print('    %-16s %d' % (label, totals[label]))
    return index, totals

def _ids_from_image(path):
    path = str(path).replace('\\', '/')
    parts = path.split('/')
    return parts[-3], parts[-2], int(os.path.splitext(parts[-1])[0])


def _ped_id(sequence, index):
    if 'ped_id' not in sequence:
        return None
    item = sequence['ped_id'][index]
    while isinstance(item, (list, tuple)):
        if not item:
            return None
        item = item[0]
    return str(item)


def _same_id(xml_id, seq_id):
    if xml_id is None or seq_id is None:
        return False
    a = str(xml_id)
    b = str(seq_id)
    return a == b or b.endswith('_' + a) or a.endswith('_' + b)


def _frame_kind(obj, frame, kind):
    hit = obj['frames'].get(frame)
    if hit is None:
        return None
    rect, type_name, state = hit
    if kind == 'pedestrian':
        if obj['label'] != 'pedestrian':
            return None
    elif kind == 'station':
        if obj['label'] != 'sign' or type_name not in STATION_TYPES:
            return None
    elif kind == 'sign':
        if obj['label'] != 'sign' or type_name in STATION_TYPES:
            return None
    elif obj['label'] != kind:
        return None
    return rect, type_name, state


def _closest(objects, kind, frame, ped_box, ped_id):
    ped_c = _center(ped_box)
    best = None
    best_d = None
    for obj in objects:
        parsed = _frame_kind(obj, frame, kind)
        if parsed is None:
            continue
        rect, type_name, state = parsed
        if kind == 'pedestrian' and (
                _same_id(obj['id'], ped_id) or _iou(rect, ped_box) > 0.5):
            continue
        c = _center(rect)
        dist = (c[0] - ped_c[0]) ** 2 + (c[1] - ped_c[1]) ** 2
        if best_d is None or dist < best_d:
            best_d = dist
            best = (rect, type_name, state)
    return best


def _pack(hit, ped_box, width, height, with_state):
    geom = np.zeros(5, dtype=np.float32)
    if hit is None:
        if not with_state:
            return geom
        return np.concatenate([geom, np.zeros(4, dtype=np.float32)], axis=0)
    rect, _type_name, state = hit
    pcx, pcy = _center(ped_box)
    ocx, ocy = _center(rect)
    geom[0] = 1.0
    geom[1] = (ocx - pcx) / width
    geom[2] = (ocy - pcy) / height
    geom[3] = abs(rect[2] - rect[0]) / width
    geom[4] = abs(rect[3] - rect[1]) / height
    if not with_state:
        return geom
    hot = np.zeros(4, dtype=np.float32)
    hot[STATE_TO_ID.get(state or '__undefined__', 0)] = 1.0
    return np.concatenate([geom, hot], axis=0)


def _node_table():
    return {key: kind for key, _text, kind in PAPER_NODES}


def attach_scene_nodes(sequence, index, keys):
    """Write one array per selected key, aligned with sequence['bbox'].

    A missing object is a zero row. tl_node has 9 numbers. Every other
    node has 5. The target pedestrian is never used as pd_node.
    """
    wanted = _node_table()
    unknown = [key for key in keys if key not in wanted]
    if unknown:
        raise SystemExit('unknown scene node: %s' % unknown)
    images = sequence['image']
    boxes = sequence['bbox']
    store = {key: [] for key in keys}
    seen = {key: 0 for key in keys}
    n_frames = 0
    for track_i, (track_images, track_boxes) in enumerate(zip(images, boxes)):
        ped_id = _ped_id(sequence, track_i)
        rows = {key: [] for key in keys}
        for image_path, ped_box in zip(track_images, track_boxes):
            set_id, vid, frame = _ids_from_image(image_path)
            video = index.get((set_id, vid))
            objects = [] if video is None else video['objects']
            width = 1920.0 if video is None else video['width']
            height = 1080.0 if video is None else video['height']
            ped_box = [float(v) for v in ped_box]
            for key in keys:
                hit = _closest(objects, wanted[key], frame, ped_box, ped_id)
                vec = _pack(hit, ped_box, width, height, key == 'tl_node')
                rows[key].append(vec)
                seen[key] += int(vec[0] > 0.0)
            n_frames += 1
        for key in keys:
            store[key].append(np.stack(rows[key], axis=0))
    for key in keys:
        sequence[key] = store[key]
        print('[scene] %-8s frames present=%.3f  width=%d' % (
            key, seen[key] / max(n_frames, 1), store[key][0].shape[-1]))
    return sequence


def _track_label(sequence, i):
    if 'intention_binary' in sequence:
        return int(np.asarray(sequence['intention_binary'][i]).ravel()[0])
    return int(np.asarray(sequence['intention_prob'][i]).ravel()[0] > 0.5)


def print_class_gap(sequence, keys):
    labels = np.array([_track_label(sequence, i) for i in range(len(sequence['bbox']))])
    print('[scene] tracks=%d  positive_rate=%.3f' % (len(labels), float(labels.mean())))
    for key in keys:
        means = np.stack([np.mean(track, axis=0) for track in sequence[key]], axis=0)
        pos = means[labels == 1].mean(axis=0) if np.any(labels == 1) else np.zeros(means.shape[1])
        neg = means[labels == 0].mean(axis=0) if np.any(labels == 0) else np.zeros(means.shape[1])
        gap = np.abs(pos - neg)
        names = ['present', 'dx', 'dy', 'w', 'h']
        if key == 'tl_node':
            names = names + list(STATE_NAMES)
        print('[scene] %s max|mean_pos-mean_neg|=%.4f' % (key, float(gap.max())))
        for name, g, p, n in zip(names, gap, pos, neg):
            print('    %-10s gap=%.4f  pos=%.4f  neg=%.4f' % (name, float(g), float(p), float(n)))


def choose_nodes(totals):
    print('')
    print('[scene] which annotated objects become decoder features?')
    print('  [0] crosswalk + traffic light. Paper Table II best (AUC 0.86).  <-- default')
    print('  [a] all six paper nodes. Their own table: AUC 0.85, below [0].')
    for i, (key, text, _kind) in enumerate(PAPER_NODES, start=1):
        print('  [%d] %s  -> %s' % (i, key, text))
    extra = sorted(set(totals) - {'pedestrian', 'vehicle', 'traffic_light', 'sign', 'crosswalk'})
    if extra:
        print('[scene] XML also has %s. Not turned into nodes.' % extra)
    print('[scene] age, gender and intention_prob are not offered. intention_prob is the label.')
    raw = input('[scene] 0, a, or indices such as 3,6 [default: 0]: ').strip().lower()
    if raw in ('', '0'):
        return PAPER_BEST
    if raw == 'a':
        return PAPER_ALL
    try:
        idxs = [int(part.strip()) for part in raw.split(',') if part.strip()]
    except ValueError:
        raise SystemExit('enter 0, a, or indices such as 3,6')
    if any(i < 1 or i > len(PAPER_NODES) for i in idxs):
        raise SystemExit('each index must be 1..%d' % len(PAPER_NODES))
    return tuple(PAPER_NODES[i - 1][0] for i in dict.fromkeys(idxs))

def _clip01(value):
    if value < 0.0:
        return 0.0
    if value > 1.0:
        return 1.0
    return value


def _count_kind(objects, kind, frame, ped_box, ped_id):
    total = 0
    for obj in objects:
        parsed = _frame_kind(obj, frame, kind)
        if parsed is None:
            continue
        rect = parsed[0]
        if kind == 'pedestrian' and (
                _same_id(obj['id'], ped_id) or _iou(rect, ped_box) > 0.5):
            continue
        total += 1
    return total


def _same_frame_number(series, track_i, frame_i):
    if series is None or track_i >= len(series):
        return None
    row = np.asarray(series[track_i][frame_i], dtype=np.float32).ravel()
    if row.size == 0 or not np.isfinite(row[0]):
        return None
    return float(row[0])


def attach_agent_relations(sequence, index):
    """One fixed relation vector per frame. Does not edit cw_node or tl_node.

    Closest current-frame box only, plus how many boxes of that class are
    visible. Closing speed is previous distance minus current distance on
    this track. The first frame and a disappearing object contribute 0.
    Ego has no bbox in PIE: OBD speed and yaw rate of the same frame.
    """
    names = (
        'pd_present', 'pd_dist', 'pd_closing', 'pd_count',
        'vh_present', 'vh_dist', 'vh_closing', 'vh_count',
        'cw_present', 'cw_dist', 'cw_closing',
        'tl_present', 'tl_dist', 'tl_closing', 'tl_red', 'tl_green',
        'sg_present', 'sg_dist', 'sg_closing',
        'st_present', 'st_dist', 'st_closing',
        'ego_speed', 'ego_yaw_rate',
    )
    kinds = (
        ('pedestrian', True),
        ('vehicle', True),
        ('crosswalk', False),
        ('sign', False),
        ('station', False),
    )
    images = sequence['image']
    boxes = sequence['bbox']
    speeds = sequence.get('obd_speed')
    yrps = sequence.get('yrp')
    built = []
    present = {kind: 0 for kind, _counted in kinds}
    present['traffic_light'] = 0
    n_frames = 0
    n_speed = 0
    for track_i, (track_images, track_boxes) in enumerate(zip(images, boxes)):
        ped_id = _ped_id(sequence, track_i)
        rows = []
        prev_dist = {}
        prev_yaw = None
        for frame_i, (image_path, ped_box) in enumerate(zip(track_images, track_boxes)):
            set_id, vid, frame = _ids_from_image(image_path)
            video = index.get((set_id, vid))
            objects = [] if video is None else video['objects']
            width = 1920.0 if video is None else video['width']
            height = 1080.0 if video is None else video['height']
            ped_box = [float(v) for v in ped_box]
            row = []
            for kind, counted in kinds:
                hit = _closest(objects, kind, frame, ped_box, ped_id)
                dist = 0.0
                if hit is not None:
                    geom = _pack(hit, ped_box, width, height, False)
                    dist = float(np.hypot(geom[1], geom[2]))
                    present[kind] += 1
                closing = 0.0
                if hit is not None and kind in prev_dist:
                    closing = prev_dist[kind] - dist
                prev_dist[kind] = dist if hit is not None else None
                row.extend([1.0 if hit is not None else 0.0, dist, closing])
                if counted:
                    row.append(min(_count_kind(objects, kind, frame, ped_box, ped_id), 5) / 5.0)
            tl_hit = _closest(objects, 'traffic_light', frame, ped_box, ped_id)
            tl_dist = 0.0
            red = 0.0
            green = 0.0
            if tl_hit is not None:
                geom = _pack(tl_hit, ped_box, width, height, False)
                tl_dist = float(np.hypot(geom[1], geom[2]))
                state_id = STATE_TO_ID.get(tl_hit[2] or '__undefined__', 0)
                red = 1.0 if state_id == 1 else 0.0
                green = 1.0 if state_id == 3 else 0.0
                present['traffic_light'] += 1
            tl_closing = 0.0
            if tl_hit is not None and 'traffic_light' in prev_dist:
                tl_closing = prev_dist['traffic_light'] - tl_dist
            prev_dist['traffic_light'] = tl_dist if tl_hit is not None else None
            row.extend([1.0 if tl_hit is not None else 0.0, tl_dist, tl_closing, red, green])
            speed = _same_frame_number(speeds, track_i, frame_i)
            yaw = _same_frame_number(yrps, track_i, frame_i)
            ego_speed = 0.0 if speed is None else _clip01(speed / 40.0)
            yaw_rate = 0.0
            if yaw is not None and prev_yaw is not None:
                delta = yaw - prev_yaw
                if delta > 180.0:
                    delta -= 360.0
                if delta < -180.0:
                    delta += 360.0
                yaw_rate = max(-1.0, min(1.0, delta / 5.0))
            if speed is not None:
                n_speed += 1
            prev_yaw = yaw
            row.extend([ego_speed, yaw_rate])
            rows.append(row)
            n_frames += 1
        built.append(np.asarray(rows, dtype=np.float32))
    sequence['agent_rel'] = built
    width = int(built[0].shape[-1]) if built else 0
    print('[agent_rel] width=%d. Not an object crop and not an ST-graph.' % width)
    print('[agent_rel] cw_node and tl_node were not edited.')
    print('[agent_rel] Scene-STGCN Table II: all six classes scored below traffic-light + crosswalk.')
    print('[agent_rel] Select this key alone before adding it to cw_node and tl_node.')
    print('[agent_rel] columns: %s' % ', '.join(names))
    for kind in ('pedestrian', 'vehicle', 'crosswalk', 'traffic_light', 'sign', 'station'):
        print('[agent_rel] %-14s present=%.3f' % (kind, present[kind] / max(n_frames, 1)))
    print('[agent_rel] ego OBD present=%.3f. PIE has no ego bbox.' % (n_speed / max(n_frames, 1)))
    if width != len(names):
        raise RuntimeError('agent_rel width %d != %d names' % (width, len(names)))
    return sequence

def attach_interactive(train, val, test, pie_path, keys=None):
    """Index once, ask which nodes, write them on all three splits.

    Call after balancing. Do not also call oracle_scene_nodes.attach_splits.
    """
    index, totals = _index_annotations(pie_path)
    if keys is None:
        keys = choose_nodes(totals)
    print('[scene] selected %s' % (list(keys),))
    print('[scene] do not also select light_color if tl_node is selected.')
    for split in (train, val, test):
        attach_scene_nodes(split, index, keys)
        attach_agent_relations(split, index)
    print_class_gap(train, keys)
    print('[agent_rel] attached on train, val and test. The decoder menu must still select it.')
    return train, val, test


def interactive():
    print('')
    print('PIE scene-object annotations. Closest box of the current frame only.')
    print('This does not build the Scene-STGCN graph and does not crop the object.')
    default_path = os.environ.get('PIE_PATH', r'D:\PIE codes\PIE_dataset')
    pie_path = input('PIE folder [%s]: ' % default_path).strip() or default_path
    _index, totals = _index_annotations(pie_path)
    keys = choose_nodes(totals)
    print('[scene] selected %s' % (list(keys),))
    print('Inside prepare_data, after balancing and before attach_velocity:')
    print('  from pie_scene_nodes import attach_interactive')
    print('  train, val, test = attach_interactive(train, val, test, pie_path, keys=%s)' % (list(keys),))


if __name__ == '__main__':
    interactive()
    sys.exit(0)