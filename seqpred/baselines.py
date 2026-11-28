"""三个状态预测基线 + 评估 + 出图。

  persistence       : 预测什么都不变（下界，也是最容易被 70% 稳定样本稀释的那个）
  linear            : 用前两个 12fps 采样估速度，线性外推
  linear+gravity    : 线性外推 + z 方向补 -0.5*g*t^2

评估指标（都按块最短边归一化，跨尺度可比）：
  pos_err_norm(k) = mean_blocks ||p_pred - p_gt|| / min_edge(block)
  rot_err_deg(k)  = mean_blocks angle(q_pred, q_gt)

用法：
    python baselines.py --data data/v1 --out results/v1
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset import (as_timeseries, load_index, load_sample, min_edges,
                     quat_angle_deg)


def predict_persistence(pos, quat, t, spec):
    n = pos.shape[1]
    return np.repeat(pos[0][None], len(t), axis=0), np.repeat(quat[0][None], len(t), axis=0)


def _quat_conj(q):
    return np.concatenate([q[..., :1], -q[..., 1:]], axis=-1)


def _quat_mul(a, b):
    aw, ax, ay, az = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bw, bx, by, bz = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ], axis=-1)


def _quat_from_rotvec(rv):
    """rotvec [...,3] -> 四元数 [...,4] (w,x,y,z)"""
    ang = np.linalg.norm(rv, axis=-1, keepdims=True)
    small = ang < 1e-9
    safe = np.where(small, 1.0, ang)
    half = ang / 2
    s = np.where(small, 0.5, np.sin(half) / safe)
    return np.concatenate([np.cos(half), rv * s], axis=-1)


def _rotvec_between(q0, q1):
    """从 q0 到 q1 的相对旋转向量（axis*angle）"""
    qr = _quat_mul(_quat_conj(q0), q1)
    w = np.clip(qr[..., 0], -1.0, 1.0)
    ang = 2 * np.arccos(w)
    s = np.sqrt(np.maximum(1e-12, 1 - w * w))
    axis = qr[..., 1:] / s[..., None]
    return axis * ang[..., None]


def predict_linear(pos, quat, t, spec, damping_tau=None):
    """匀速外推；damping_tau 不为 None 时速度按指数衰减（模拟"落地后停住"）。

    注意：这里刻意不做自由落体外推（p_z -= 0.5 g t^2）。塔里的块是被支撑的，
    6 秒自由落体会掉 176 m，误差 3000+ 倍块边长——那是错的下界，不是有用的基线。
    """
    dt = t[1] - t[0]
    v = (pos[1] - pos[0]) / dt                       # [n,3]
    if damping_tau is None:
        travel = t
    else:
        travel = damping_tau * (1.0 - np.exp(-t / damping_tau))
    p = pos[0][None] + v[None] * travel[:, None, None]     # [T,n,3]

    # 角速度同样处理
    omega = _rotvec_between(quat[0], quat[1]) / dt   # [n,3]
    if damping_tau is None:
        ang = t
    else:
        ang = damping_tau * (1.0 - np.exp(-t / damping_tau))
    rv = omega[None] * ang[:, None, None]
    q = _quat_mul(np.repeat(quat[0][None], len(t), axis=0), _quat_from_rotvec(rv))
    return p, q


BASELINES = {
    'persistence': lambda p, q, t, s: predict_persistence(p, q, t, s),
    'linear': lambda p, q, t, s: predict_linear(p, q, t, s, damping_tau=None),
    'linear_damped': lambda p, q, t, s: predict_linear(p, q, t, s, damping_tau=0.4),
}


def evaluate(root, split_by_label=True, manifest='index.jsonl'):
    rows = load_index(root, manifest)
    if not rows:
        raise SystemExit(f'no usable samples under {root}')

    names = list(BASELINES)
    # 累积器：每个基线 × 每个时域 × 每个子集
    acc = {n: {'pos': [], 'rot': []} for n in names}
    gt_motion = []
    horizons = None
    per_sample = []

    t0 = time.perf_counter()
    for i, row in enumerate(rows):
        s = load_sample(root, row)
        t, pos, quat = as_timeseries(s['qpos'])
        horizons = t
        edge = min_edges(s['spec'])[None, :, None]      # [1,n,1]
        label = int(s['labels']['collapse_by_6s'])

        gt_disp = np.linalg.norm(pos - pos[0][None], axis=-1) / edge[:, :, 0]
        gt_motion.append(gt_disp.mean(axis=1))

        rec = dict(sample_id=row['sample_id'], label=label,
                   tier=row['tier'], material=row['material'])
        for name, fn in BASELINES.items():
            p, q = fn(pos, quat, t, s['spec'])
            dpos = np.linalg.norm(p - pos, axis=-1) / edge[:, :, 0]      # [T,n]
            drot = quat_angle_deg(q, quat)                               # [T,n]
            acc[name]['pos'].append(dpos.mean(axis=1))
            acc[name]['rot'].append(drot.mean(axis=1))
            if split_by_label:
                acc[name].setdefault(f'pos_l{label}', []).append(dpos.mean(axis=1))
                acc[name].setdefault(f'rot_l{label}', []).append(drot.mean(axis=1))
        per_sample.append(rec)

        if (i + 1) % 200 == 0:
            print(f'  evaluated {i + 1}/{len(rows)}', flush=True)

    out = dict(
        root=os.path.abspath(root), samples=len(rows),
        horizons_s=[float(x) for x in horizons],
        baselines={},
        gt_motion_mean=[float(x) for x in np.mean(gt_motion, axis=0)],
        eval_seconds=round(time.perf_counter() - t0, 1),
    )
    for name in names:
        e = dict(
            pos_mean=[float(x) for x in np.mean(acc[name]['pos'], axis=0)],
            rot_mean=[float(x) for x in np.mean(acc[name]['rot'], axis=0)],
        )
        if split_by_label:
            for key in ('pos_l0', 'pos_l1', 'rot_l0', 'rot_l1'):
                if key in acc[name]:
                    e[key] = [float(x) for x in np.mean(acc[name][key], axis=0)]
        out['baselines'][name] = e

    # 关键汇总：6 s 终点 + 仅倒塌子集
    tail = -1
    out['summary_at_6s'] = {
        name: dict(
            pos_err_all=out['baselines'][name]['pos_mean'][tail],
            pos_err_collapse=out['baselines'][name].get('pos_l1', [0] * len(horizons))[tail],
            pos_err_stable=out['baselines'][name].get('pos_l0', [0] * len(horizons))[tail],
            rot_err_all=out['baselines'][name]['rot_mean'][tail],
        ) for name in names
    }
    return out


def make_plots(result, out_dir):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    os.makedirs(out_dir, exist_ok=True)
    t = np.array(result['horizons_s'])
    gt = np.array(result['gt_motion_mean'])

    # 图 1：全部样本上的位置误差 vs 预测时域
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    for name, e in result['baselines'].items():
        ax[0].plot(t, e['pos_mean'], label=name)
        ax[1].plot(t, e['rot_mean'], label=name)
    ax[0].plot(t, gt, 'k--', lw=1.2, label='ground-truth motion scale')
    ax[0].set_yscale('log')
    ax[0].set_xlabel('prediction horizon (s)')
    ax[0].set_ylabel('normalized position error (÷ min block edge)')
    ax[0].set_title('Position error (ALL samples)')
    ax[0].legend(fontsize=8)
    ax[1].set_xlabel('prediction horizon (s)')
    ax[1].set_ylabel('rotation error (deg)')
    ax[1].set_title('Rotation error (ALL samples)')
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 'err_vs_horizon_all.png'), dpi=140)
    plt.close(fig)

    # 图 2：按标签分组（这才是真正有意义的图）
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    for name, e in result['baselines'].items():
        if 'pos_l1' in e:
            ax[0].plot(t, e['pos_l1'], label=f'{name} (collapse)')
        if 'pos_l0' in e:
            ax[0].plot(t, e['pos_l0'], '--', label=f'{name} (stable)')
    ax[0].set_yscale('log')
    ax[0].set_xlabel('prediction horizon (s)')
    ax[0].set_ylabel('normalized position error')
    ax[0].set_title('Position error split by label')
    ax[0].legend(fontsize=7, ncol=2)
    for name, e in result['baselines'].items():
        if 'rot_l1' in e:
            ax[1].plot(t, e['rot_l1'], label=f'{name} (collapse)')
        if 'rot_l0' in e:
            ax[1].plot(t, e['rot_l0'], '--', label=f'{name} (stable)')
    ax[1].set_xlabel('prediction horizon (s)')
    ax[1].set_ylabel('rotation error (deg)')
    ax[1].set_title('Rotation error split by label')
    ax[1].legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 'err_vs_horizon_by_label.png'), dpi=140)
    plt.close(fig)

    # 图 3：真实运动幅度分布（说明"稳定样本几乎不动"这个陷阱）
    fig, ax = plt.subplots(figsize=(6, 4))
    gt_arr = np.array(result['gt_motion_mean'])
    ax.plot(t, gt_arr, 'k-')
    ax.set_xlabel('time (s)')
    ax.set_ylabel('mean normalized displacement')
    ax.set_title('Ground-truth motion magnitude (all samples)')
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 'gt_motion.png'), dpi=140)
    plt.close(fig)


def write_report(result, extra_summary, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    lines = ['# 基线评估报告（自动生成）', '']
    lines.append(f"- 数据目录：`{result['root']}`")
    lines.append(f"- 样本数：**{result['samples']}**")
    lines.append(f"- 评估耗时：{result['eval_seconds']} s")
    if extra_summary:
        lines.append(f"- 数据集摘要：{json.dumps(extra_summary, ensure_ascii=False)}")
    lines += ['', '## 6 s 终点误差', '',
              '| 基线 | 归一化位置误差(全体) | 仅倒塌样本 | 仅稳定样本 | 旋转误差(度) |',
              '|---|---:|---:|---:|---:|']
    for name, s in result['summary_at_6s'].items():
        lines.append(f"| {name} | {s['pos_err_all']:.4f} | {s['pos_err_collapse']:.4f} | "
                     f"{s['pos_err_stable']:.4f} | {s['rot_err_all']:.2f} |")
    lines += ['', '## 怎么读这张表', '',
              '- **仅稳定样本** 那一列，所有基线都会很低——这是"塔根本不动"，不是模型好。',
              '- **仅倒塌样本** 那一列的差距才是真信号：谁在这里低，谁真的学到了动力学。',
              '- `grading`：后面任何新模型必须同时打赢 `persistence`（倒塌列）和 `linear_gravity`，'
              '才算有贡献。', '']
    with open(os.path.join(out_dir, 'baseline_report.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--manifest', default='index.jsonl')
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    result = evaluate(args.data, manifest=args.manifest)
    result['manifest'] = args.manifest
    with open(os.path.join(args.out, 'baselines.json'), 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=1)
    make_plots(result, args.out)

    summary = None
    sp = os.path.join(args.data, 'summary.json')
    if os.path.exists(sp):
        with open(sp, encoding='utf-8') as f:
            summary = json.load(f)
    write_report(result, summary, args.out)

    print(json.dumps(result['summary_at_6s'], ensure_ascii=False, indent=1))
    print(f'\n结果已写入 {os.path.abspath(args.out)}')


if __name__ == '__main__':
    main()
