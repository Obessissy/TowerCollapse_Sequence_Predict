"""数据集分析：标签分布、倒塌起点分布、运动持续时间、倒塌幅度，并出图。

用法：
    python analyze.py --data ../data/v1 --out ../results/v1_all
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset import load_index

STATE_FPS = 60


def motion_duration(qpos, thresh=0.01):
    """最后一次"还有块在动"的时刻（s）。"""
    d = np.linalg.norm(np.diff(qpos[:, :, :3], axis=0), axis=-1).max(axis=1)  # [T-1]
    idx = np.where(d > thresh)[0]
    return float((idx[-1] + 1) / STATE_FPS) if idx.size else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--limit', type=int, default=500)
    args = ap.parse_args()

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    root = os.path.abspath(args.data)
    os.makedirs(args.out, exist_ok=True)
    rows = load_index(root)
    print(f'samples: {len(rows)}')

    # ---- 静态统计（全量）
    pos = [r for r in rows if r['collapse_by_6s'] == 1]
    tier_stat = {}
    for tier in ('simple', 'medium', 'complex'):
        t_rows = [r for r in rows if r['tier'] == tier]
        p = [r for r in t_rows if r['collapse_by_6s'] == 1]
        tier_stat[tier] = dict(total=len(t_rows), pos=len(p),
                               rate=round(len(p) / max(1, len(t_rows)), 3))
    mat_stat = {}
    for m in ('wood', 'stone', 'metal'):
        m_rows = [r for r in rows if r['material'] == m]
        p = [r for r in m_rows if r['collapse_by_6s'] == 1]
        mat_stat[m] = dict(total=len(m_rows),
                           rate=round(len(p) / max(1, len(m_rows)), 3))

    onsets = np.array([r['collapse_start_s'] for r in pos if r['collapse_start_s'] is not None])
    disp = np.array([r['max_displacement_m'] for r in pos])

    # ---- 需要读轨迹的部分（抽样）
    sub = rows[::max(1, len(rows) // args.limit)][:args.limit]
    heights, dur, dur_pos, dur_neg = [], [], [], []
    for r in sub:
        folder = os.path.join(root, 'samples', r['sample_id'])
        with open(os.path.join(folder, 'spec.json'), encoding='utf-8') as f:
            spec = json.load(f)
        heights.append(max(b['position_m'][2] + b['dimensions_m'][2] / 2
                           for b in spec['blocks']))
        with np.load(os.path.join(folder, 'trajectory.npz')) as z:
            d = motion_duration(z['qpos_primary'].astype(np.float64))
        dur.append(d)
        (dur_pos if r['collapse_by_6s'] == 1 else dur_neg).append(d)
    heights, dur = np.array(heights), np.array(dur)
    dur_pos, dur_neg = np.array(dur_pos or [0.0]), np.array(dur_neg or [0.0])

    stats = dict(
        samples=len(rows), positives=len(pos), rate=round(len(pos) / len(rows), 4),
        tier=tier_stat, material=mat_stat,
        onset_s=dict(p10=float(np.percentile(onsets, 10)), p50=float(np.percentile(onsets, 50)),
                     p90=float(np.percentile(onsets, 90)),
                     frac_below_0_5s=float((onsets < 0.5).mean())),
        max_disp_m=dict(median=float(np.median(disp)), p90=float(np.percentile(disp, 90))),
        height_m=dict(min=float(heights.min()), median=float(np.median(heights)),
                      max=float(heights.max())),
        motion_duration_s=dict(p10=float(np.percentile(dur, 10)),
                               median=float(np.median(dur)),
                               p90=float(np.percentile(dur, 90))),
        motion_duration_by_label=dict(
            collapse=dict(p10=float(np.percentile(dur_pos, 10)),
                          median=float(np.median(dur_pos)),
                          p90=float(np.percentile(dur_pos, 90))),
            stable=dict(median=float(np.median(dur_neg))),
            n_collapse=int(len(dur_pos)), n_stable=int(len(dur_neg))),
    )
    with open(os.path.join(args.out, 'dataset_stats.json'), 'w', encoding='utf-8') as f:
        json.dump(stats, f, ensure_ascii=False, indent=1)
    print(json.dumps(stats, ensure_ascii=False, indent=1))

    # ---- 出图
    fig, ax = plt.subplots(2, 2, figsize=(11, 7.5))
    ax[0, 0].hist(onsets, bins=30)
    ax[0, 0].set_xlabel('collapse onset (s)')
    ax[0, 0].set_ylabel('count')
    ax[0, 0].set_title(f'Collapse onset (n={len(onsets)})')

    ax[0, 1].hist(dur, bins=30)
    ax[0, 1].set_xlabel('motion duration (s)')
    ax[0, 1].set_title('How long does the motion last')

    ax[1, 0].hist(disp, bins=30)
    ax[1, 0].set_xlabel('max block displacement (m)')
    ax[1, 0].set_title('Collapse magnitude')

    ax[1, 1].scatter(heights, dur, s=6, alpha=.5)
    ax[1, 1].set_xlabel('tower height (m)')
    ax[1, 1].set_ylabel('motion duration (s)')
    ax[1, 1].set_title('Duration vs height')
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, 'dataset_overview.png'), dpi=140)
    plt.close(fig)
    print('saved', os.path.join(args.out, 'dataset_overview.png'))


if __name__ == '__main__':
    main()
