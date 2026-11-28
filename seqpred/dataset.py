"""数据集读取：MuJoCo 自建数据 + 将来组长 V7 真数据的最小适配层。"""
import json
import os

import numpy as np

from tower_sim import IMAGE_FPS, N_IMAGES, STATE_FPS


def load_index(root, manifest='index.jsonl'):
    rows = []
    path = os.path.join(root, manifest)
    with open(path, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return [r for r in rows if r.get('status') == 'ok']


def load_sample(root, row):
    folder = os.path.join(root, 'samples', row['sample_id'])
    with open(os.path.join(folder, 'spec.json'), encoding='utf-8') as f:
        spec = json.load(f)
    with open(os.path.join(folder, 'labels.json'), encoding='utf-8') as f:
        labels = json.load(f)
    with np.load(os.path.join(folder, 'trajectory.npz')) as z:
        qpos = z['qpos_primary'].astype(np.float64)
        mass = z['mass_kg'].astype(np.float64)
    return dict(row=row, spec=spec, labels=labels, qpos=qpos, mass=mass)


def image_indices():
    """12 fps 的 73 个时刻对应的 60 Hz 状态下标。"""
    return np.arange(N_IMAGES) * (STATE_FPS // IMAGE_FPS)


def as_timeseries(qpos):
    """[601, n, 7] -> (times_s [73], pos [73, n, 3], quat [73, n, 4])"""
    idx = image_indices()
    return idx / STATE_FPS, qpos[idx, :, :3], qpos[idx, :, 3:7]


def min_edges(spec):
    return np.array([min(b['dimensions_m']) for b in spec['blocks']], dtype=np.float64)


def quat_angle_deg(q0, qt):
    w = np.abs(np.sum(q0 * qt, axis=-1))
    return np.degrees(2.0 * np.arccos(np.clip(w, -1.0, 1.0)))
