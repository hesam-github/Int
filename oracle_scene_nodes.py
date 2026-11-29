"""Closest ground-truth crosswalk and traffic light, one vector per frame.

This is the location stream of Scene-STGCN-(TL+Cw), packed into two
decoder features. It is not that paper's graph, and it does not see
the object crops. The paper's own table says those two boxes, not the
other object classes, carry the AUC jump. Vehicle, sign, station and
the second pedestrian are intentionally absent.

Oracle, not leakage: the box is the annotation of the current frame
only. No frame after the current index is read. The box is still a
human annotation, so a gain here is not a deployable result.

Copy beside the training entry point and run:

    python oracle_scene_nodes.py
"""

import os
import sys
import xml.etree.ElementTree as ET

import numpy as np

IMAGE_W = 1920.0
IMAGE_H = 1080.0
STATE_NAMES = ('undefined', 'red', 'yellow', 'green')
STATE_TO_ID = {'__undefined__': 0, 'red': 1, 'yellow': 2, 'green': 3}


def _center(box):
    return (0.5 * (box[0] + box[2]), 0.5 * (box[1] + box[3]))


def _parse_video(xml_path):
    """Traffic objects only. Pedestrian tracks are not required here."""
    tree = ET.parse(xml_path)
    objects = []
    for track in tree.findall('./track'):
        label = track.get('label')
        if label not in ('crosswalk', 'traffic_light'):
            continue
        frames = {}
        for box in track.findall('./box'):
            if int(box.get('outside') or 0) == 1:
                continue
            frame = int(box.get('frame'))
            rect = [
                float(box.get('xtl')), float(box.get('ytl')),
                float(box.get('xbr')), float(box.get('ybr')),
            ]
            state = 0
            if label == 'traffic_light':
                node = box.find('./attribute[@name="state"]')
                text = node.text if node is not None and node.text else '__undefined__'
                state = STATE_TO_ID.get(text, 0)
            frames[frame] = (rect, state)
        if frames:
            objects.append({'label': label, 'frames': frames})
    return objects


def _index_annotations(pie_path):
    """set/video -> list of crosswalk and traffic-light tracks."""
    root = os.path.join(pie_path, 'annotations')
    if not os.path.isdir(root):
        raise SystemExit('annotations folder not found: %s' % root)
    index = {}
    sets = [d for d in sorted(os.listdir(root)) if d.startswith('set')]
    for set_id in sets:
        folder = os.path.join(root, set_id)
        names = [n for n in sorted(os.listdir(folder)) if n.endswith('_annt.xml')]
        for name in names:
            vid = name[: -len('_annt.xml')]
            index[(set_id, vid)] = _parse_video(os.path.join(folder, name))
            print('[oracle] indexed %s/%s  objects=%d' % (
                set_id, vid, len(index[(set_id, vid)])))
    return index


def _ids_from_image(path):
    path = str(path).replace('\\', '/')
    parts = path.split('/')
    # .../setXX/video_YYYY/00000.png
    return parts[-3], parts[-2], int(os.path.splitext(parts[-1])[0])


def _closest(objects, label, frame, ped_box):
    ped_c = _center(ped_box)
    best = None
    best_d = None
    for obj in objects:
        if obj['label'] != label:
            continue
        hit = obj['frames'].get(frame)
        if hit is None:
            continue
        rect, state = hit
        c = _center(rect)
        dist = (c[0] - ped_c[0]) ** 2 + (c[1] - ped_c[1]) ** 2
        if best_d is None or dist < best_d:
            best_d = dist
            best = (rect, state, dist ** 0.5)
    return best


def _pack(hit):
    """presence + center offset / image size + size / image size.

    Absent object is a zero row, same convention as a missing graph node.
    """
    out = np.zeros(5, dtype=np.float32)
    if hit is None:
        return out
    rect, _state, _dist = hit
    pcx, pcy = _center(rect)
    # The caller subtracts the pedestrian center after this returns.
    out[0] = 1.0
    out[1] = pcx
    out[2] = pcy
    out[3] = abs(rect[2] - rect[0]) / IMAGE_W
    out[4] = abs(rect[3] - rect[1]) / IMAGE_H
    return out


def _relative(packed, ped_box):
    if packed[0] == 0.0:
        return packed
    pcx, pcy = _center(ped_box)
    packed = packed.copy()
    packed[1] = (packed[1] - pcx) / IMAGE_W
    packed[2] = (packed[2] - pcy) / IMAGE_H
    return packed


def _state_one_hot(hit):
    out = np.zeros(4, dtype=np.float32)
    if hit is None:
        return out
    out[int(hit[1])] = 1.0
    return out


def attach_tl_cw(sequence, index):
    """Add cw_node (T, 5) and tl_node (T, 9) aligned with sequence['bbox'].

    sequence keys used: image, bbox. frame_id is not trusted over the
    filename, because the filename is the frame the crop was taken from.
    """
    images = sequence['image']
    boxes = sequence['bbox']
    cw_all = []
    tl_all = []
    n_frames = 0
    n_cw = 0
    n_tl = 0
    for track_images, track_boxes in zip(images, boxes):
        cw_rows = []
        tl_rows = []
        for image_path, ped_box in zip(track_images, track_boxes):
            set_id, vid, frame = _ids_from_image(image_path)
            objects = index.get((set_id, vid), [])
            cw_hit = _closest(objects, 'crosswalk', frame, ped_box)
            tl_hit = _closest(objects, 'traffic_light', frame, ped_box)
            cw = _relative(_pack(cw_hit), ped_box)
            tl_geom = _relative(_pack(tl_hit), ped_box)
            tl = np.concatenate([tl_geom, _state_one_hot(tl_hit)], axis=0)
            cw_rows.append(cw)
            tl_rows.append(tl)
            n_frames += 1
            n_cw += int(cw[0] > 0)
            n_tl += int(tl[0] > 0)
        cw_all.append(np.stack(cw_rows, axis=0))
        tl_all.append(np.stack(tl_rows, axis=0))
    sequence = dict(sequence)
    sequence['cw_node'] = cw_all
    sequence['tl_node'] = tl_all
    print('[oracle] frames=%d  crosswalk present=%.3f  traffic light present=%.3f' % (
        n_frames, n_cw / max(n_frames, 1), n_tl / max(n_frames, 1)))
    return sequence


def _track_label(sequence, i):
    if 'intention_binary' in sequence:
        return int(sequence['intention_binary'][i][0][0])
    return int(sequence['intention_prob'][i][0][0] > 0.5)


def print_class_gap(sequence):
    """Track-level gap. A large gap means the box is a scene shortcut."""
    names = {
        'cw_node': ('present', 'dx', 'dy', 'w', 'h'),
        'tl_node': ('present', 'dx', 'dy', 'w', 'h') + STATE_NAMES,
    }
    labels = np.array([_track_label(sequence, i) for i in range(len(sequence['bbox']))])
    print('[oracle] tracks=%d  positive_rate=%.3f' % (len(labels), labels.mean()))
    for key, columns in names.items():
        # Mean over time, then mean over tracks of each class.
        means = []
        for track in sequence[key]:
            means.append(np.mean(track, axis=0))
        means = np.stack(means, axis=0)
        pos = means[labels == 1].mean(axis=0) if np.any(labels == 1) else np.zeros(means.shape[1])
        neg = means[labels == 0].mean(axis=0) if np.any(labels == 0) else np.zeros(means.shape[1])
        gap = np.abs(pos - neg)
        print('[oracle] %s max|mean_pos-mean_neg|=%.4f' % (key, float(gap.max())))
        for name, g, p, n in zip(columns, gap, pos, neg):
            print('    %-10s gap=%.4f  pos=%.4f  neg=%.4f' % (name, g, p, n))


def audit_only(pie_path):
    """Presence of the two objects, without building training windows."""
    index = _index_annotations(pie_path)
    n_cw = 0
    n_tl = 0
    n_obj = 0
    for objects in index.values():
        labels = {obj['label'] for obj in objects}
        n_obj += 1
        n_cw += int('crosswalk' in labels)
        n_tl += int('traffic_light' in labels)
    print('[oracle] videos=%d  with a crosswalk=%d  with a traffic light=%d' % (
        n_obj, n_cw, n_tl))
    print('[oracle] this count is videos, not intention windows.')
    return index


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def bce(prob, y):
    prob = np.clip(prob, 1e-6, 1.0 - 1e-6)
    return -(y * np.log(prob) + (1.0 - y) * np.log(1.0 - prob))


def gate_demo(aux_weight, gate_bias):
    """One core scalar, one extra scalar, one gate. Finite-difference dL/dw_b.

    aux_weight=0 leaves only the fused loss. The extra weight still gets a
    gradient through the add and through the gate input.
    """
    rng = np.random.RandomState(0)
    x_c = 0.7
    x_b = 1.3
    y = 1.0
    w_c = 0.4
    w_b = 0.5
    v = rng.normal(scale=0.3, size=2)
    u = 0.8
    u_a = 0.6

    def loss_at(wb):
        h_c = w_c * x_c
        h_b = wb * x_b
        g = sigmoid(v[0] * h_c + v[1] * h_b + gate_bias)
        fused = h_c + g * h_b
        main = bce(sigmoid(u * fused), y)
        aux = bce(sigmoid(u_a * h_b), y)
        return main + aux_weight * aux, g

    base, g = loss_at(w_b)
    eps = 1e-4
    plus, _ = loss_at(w_b + eps)
    grad = (plus - base) / eps
    print('[grad] aux_weight=%.2f  gate_bias=%+.1f  gate=%.4f  dL/dw_branch=%.6f' % (
        aux_weight, gate_bias, g, grad))
    return grad


def run_grad_demo():
    print('[grad] fused loss only, gate open around 0.5')
    gate_demo(aux_weight=0.0, gate_bias=0.0)
    print('[grad] fused loss plus a branch head')
    gate_demo(aux_weight=1.0, gate_bias=0.0)
    print('[grad] fused loss only, gate held shut (bias -8)')
    gate_demo(aux_weight=0.0, gate_bias=-8.0)
    print('[grad] branch head still trains while the gate is shut')
    gate_demo(aux_weight=1.0, gate_bias=-8.0)


def interactive():
    print('')
    print('Scene-STGCN location mimic. Two choices, then one action.')
    print('  [1] audit annotation files only')
    print('  [2] show how a closed aux weight still trains a branch')
    print('  [q] quit')
    choice = input('choice [1]: ').strip().lower() or '1'
    if choice == 'q':
        return
    if choice == '2':
        run_grad_demo()
        return
    default_path = os.environ.get('PIE_PATH', r'D:\PIE codes\PIE_dataset')
    pie_path = input('PIE folder [%s]: ' % default_path).strip() or default_path
    audit_only(pie_path)
    print('')
    print('To put the vectors in a training run, after the sequence dict exists:')
    print('  index = audit path once, then attach_tl_cw(sequence, index)')
    print('  decoder extras: cw_node (5) and tl_node (9)')
    print('  do not also select light_color; tl_node already contains the lamp state')
    print('  AUX_LOSS_WEIGHT = 0 is valid. The fused loss still reaches both LSTMs.')
    print('  leave vehicle, sign, station and gesture/look/action/cross out of this run')


def attach_splits(train, val, test, pie_path):
    """Attach cw_node (5) and tl_node (9) to the three split dicts."""
    index = _index_annotations(pie_path)
    out = []
    for name, split in (('train', train), ('val', val), ('test', test)):
        print('[oracle] split=%s' % name)
        out.append(attach_tl_cw(split, index))
    print_class_gap(out[0])
    return out[0], out[1], out[2]


if __name__ == '__main__':
    interactive()
    sys.exit(0)