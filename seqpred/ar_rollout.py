"""自回归 rollout 评估：把一个"看 K 帧预测下一帧"的模型一步步滚到 3.0 s。

对比的是**推理策略**：
  * 一次性出全窗（我们主用的 BlockTransformer）：一次前向出 24 帧，误差不累积；
  * 自回归（本脚本）：每步只预测下一帧，再把自己的预测喂回去 —— 误差会累积。

因为一次性模型和自回归模型的观测窗不一样会产生混杂，对比时应拿**同样观测窗**的
一次性模型（这里是 `bt_ref12_h4`，K=4）作对照。

用法：
    python ar_rollout.py --cache ../data/cache/v3v4_ar_k4.npz \
        --ckpt ../runs/bt_ar/best.pt --data ../data/v3_scale3 \
        --split-file ../data/cache/splits_v3test.json \
        --oneshot ../runs/bt_ref12_h4 --out ../runs/bt_ar
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from block_transformer import load_checkpoint, quat_angle_deg, quat_from_rotvec
from seqdata import (FRAMES_PER_IMAGE, quat_mul, quat_normalize, quat_to_rotmat,
                     rotmat_to_6d, rotvec_between_quat, static_features,
                     observation_features)

KEYS = ('static', 'obs', 'y', 'mask', 'label')


# ------------------------------------------------------------------ 张量版特征
def to_t(t):
    return torch.as_tensor(t, dtype=torch.float32)


def obs_features_t(pos, quat, edge):
    """与 seqdata.observation_features 等价，但吃张量。pos/quat [B,K,n,3]/[B,K,n,4]"""
    disp = (pos - pos[:, :1]) / edge[:, None, :, None]
    vel = torch.zeros_like(disp)
    vel[:, 1:] = (pos[:, 1:] - pos[:, :-1]) / edge[:, None, :, None]
    R = quat_to_rotmat_t(quat)                              # [B,K,n,3,3]
    rot6 = torch.cat([R[..., :, 0], R[..., :, 1]], dim=-1)   # 前两**列**（= seqdata.rotmat_to_6d）
    # 注意 R 是 4 维 [B,K,n,3,3]，`R[..., 0]` 里的 `...` 已经吃掉前三维，
    # 所以 `R[...,0]` 本来就是"最后一维取 0"=第 0 列；写成 `[:, 0]` 只是为了不靠记忆。
    ang = torch.zeros(*pos.shape[:-1], 3, device=pos.device)
    ang[:, 1:] = rotvec_between_t(quat[:, :-1], quat[:, 1:])
    return torch.cat([disp, vel, rot6, ang], dim=-1)


def quat_to_rotmat_t(q):
    q = q / q.norm(dim=-1, keepdim=True).clamp(min=1e-9)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    ww, xx, yy, zz = w * w, x * x, y * y, z * z
    wx, wy, wz = w * x, w * y, w * z
    xy, xz, yz = x * y, x * z, y * z
    row0 = torch.stack([ww + xx - yy - zz, 2 * (xy - wz), 2 * (xz + wy)], dim=-1)
    row1 = torch.stack([2 * (xy + wz), ww - xx + yy - zz, 2 * (yz - wx)], dim=-1)
    row2 = torch.stack([2 * (xz - wy), 2 * (yz + wx), ww - xx - yy + zz], dim=-1)
    return torch.stack([row0, row1, row2], dim=-2)


def rotvec_between_t(q0, q1):
    qr = quat_mul_t(quat_conj_t(q0), q1)
    qr = torch.where(qr[..., :1] < 0, -qr, qr)
    v = qr[..., 1:]
    n = v.norm(dim=-1, keepdim=True)
    ang = 2.0 * torch.atan2(n, qr[..., :1].clamp(-1, 1))
    return v / n.clamp(min=1e-9) * ang


def quat_mul_t(a, b):
    aw, ax, ay, az = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bw, bx, by, bz = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return torch.stack([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw], dim=-1)


def quat_conj_t(q):
    return torch.cat([q[..., :1], -q[..., 1:]], dim=-1)


# ------------------------------------------------------------------ 主流程
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache', required=True, help='AR 缓存（只为拿 meta 里的常数）')
    ap.add_argument('--ckpt', required=True, help='AR 模型（next-step）')
    ap.add_argument('--data', required=True)
    ap.add_argument('--split-file', required=True)
    ap.add_argument('--oneshot', default='', help='同观测窗的一次性模型 run 目录（可选，做对照）')
    ap.add_argument('--out', required=True)
    ap.add_argument('--t0', type=int, default=12, help='rollout 起点帧（默认第 12 帧 = 1.0 s）')
    ap.add_argument('--t-end', type=int, default=36, help='rollout 终点帧（默认第 36 帧 = 3.0 s）')
    ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = ap.parse_args()

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    matplotlib.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
    matplotlib.rcParams['axes.unicode_minus'] = False

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from seqdata import load_cache
    meta = load_cache(args.cache)['meta']
    K = meta['obs_steps']
    splits = json.load(open(args.split_file, encoding='utf-8'))
    ids = splits['test']

    # ---- 读测试样本的真实轨迹
    rowmap = {}
    with open(os.path.join(args.data, 'index.jsonl'), encoding='utf-8') as f:
        for line in f:
            r = json.loads(line)
            if r.get('status') == 'ok':
                rowmap[r['sample_id']] = r

    picked = [s for s in ids if s in rowmap]
    N = len(picked)
    n_max = meta['n_max']
    n_states = args.t_end + 4
    pos = np.zeros((N, n_states, n_max, 3), dtype=np.float32)
    quat = np.zeros((N, n_states, n_max, 4), dtype=np.float32)
    edge = np.ones((N, n_max), dtype=np.float32)
    static = np.zeros((N, n_max, meta['n_static']), dtype=np.float32)
    mask = np.zeros((N, n_max), dtype=bool)
    label = np.zeros(N, dtype=np.int64)
    gt_pos = np.zeros((N, n_states, n_max, 3), dtype=np.float32)
    gt_quat = np.zeros((N, n_states, n_max, 4), dtype=np.float32)

    for j, sid in enumerate(picked):
        folder = os.path.join(args.data, 'samples', sid)
        with open(os.path.join(folder, 'spec.json'), encoding='utf-8') as f:
            spec = json.load(f)
        with np.load(os.path.join(folder, 'trajectory.npz')) as z:
            # 601 个 60 Hz 状态按 5 抽 1 得到 121 帧；这里只用到前 t_end+4 帧
            qp = z['qpos_primary'].astype(np.float32)[::FRAMES_PER_IMAGE][:n_states]
        n = len(spec['blocks'])
        e = np.array([min(b['dimensions_m']) for b in spec['blocks']], dtype=np.float32)
        pos[j, :, :n] = qp[:, :n, :3]
        quat[j, :, :n] = quat_normalize(qp[:, :n, 3:7])
        gt_pos[j, :, :n] = pos[j, :, :n]
        gt_quat[j, :, :n] = quat[j, :, :n]
        edge[j, :n] = e
        static[j, :n] = static_features(spec)
        mask[j, :n] = True
        label[j] = int(rowmap[sid]['collapse_by_6s'])

    P = torch.from_numpy(pos).to(args.device)
    Q = torch.from_numpy(quat).to(args.device)
    E = torch.from_numpy(edge).to(args.device)
    S = torch.from_numpy(static).to(args.device)
    M = torch.from_numpy(mask).to(args.device)
    GP = torch.from_numpy(gt_pos).to(args.device)
    GQ = torch.from_numpy(gt_quat).to(args.device)

    model, cfg, extra = load_checkpoint(args.ckpt, map_location=args.device)
    model.to(args.device).eval()
    print(f'AR 模型：第 {extra.get("epoch")} epoch，K={K}，rollout 帧 {args.t0}→{args.t_end}')

    times = []
    err_pos = torch.zeros(N, args.t_end - args.t0, device=args.device)
    err_rot = torch.zeros_like(err_pos)
    with torch.no_grad():
        for step, t in enumerate(range(args.t0, args.t_end)):
            lo = t - K + 1
            obs = obs_features_t(P[:, lo:t + 1], Q[:, lo:t + 1], E)      # [N,K,n,15]
            out = model(S, obs, M)
            dp = out['pos'][:, :, 0]                                     # [N,n,3]
            dr = out['rot'][:, :, 0]
            P[:, t + 1] = P[:, t] + dp * E[:, :, None]
            Q[:, t + 1] = quat_mul_t(Q[:, t], quat_from_rotvec(dr))
            Q[:, t + 1] = Q[:, t + 1] / Q[:, t + 1].norm(dim=-1, keepdim=True).clamp(min=1e-9)
            # 误差（与主指标同口径：按块最短边归一化、块上平均）
            ep = (P[:, t + 1] - GP[:, t + 1]).norm(dim=-1) / E              # [N,n]
            er = quat_angle_deg(rotvec_between_t(GQ[:, t + 1], Q[:, t + 1]),
                                torch.zeros_like(dr))                       # 已经是相对角
            w = M.float()
            err_pos[:, step] = (ep * w).sum(1) / w.sum(1).clamp(min=1)
            err_rot[:, step] = (er * w).sum(1) / w.sum(1).clamp(min=1)
            times.append((t + 1) / 12.0)

    lab = torch.from_numpy(label).to(args.device)
    res = {}
    for name, sel in (('all', torch.ones(N, dtype=bool, device=args.device)),
                      ('collapse', lab == 1), ('stable', lab == 0)):
        if sel.sum() == 0:
            continue
        res[name] = dict(pos=err_pos[sel].mean(0).cpu().tolist(),
                         rot=err_rot[sel].mean(0).cpu().tolist(), n=int(sel.sum()))

    oneshot = None
    if args.oneshot:
        p = os.path.join(args.oneshot, 'eval_test.json')
        if os.path.exists(p):
            ev = json.load(open(p, encoding='utf-8'))
            oneshot = ev['results']['BlockTransformer']

    def pick(curve_times, curve, target):
        i = int(np.argmin(np.abs(np.array(curve_times) - target)))
        return float(curve[i]), float(curve_times[i])

    print(f'\n仅倒塌子集（{res["collapse"]["n"]} 例）：')
    print(f'{"时刻":>6} {"自回归":>9} {"一次性":>9}')
    for target in (1.5, 2.0, 3.0):
        v, tt = pick(times, res['collapse']['pos'], target)
        line = f'{tt:6.2f} {v:9.4f}'
        if oneshot:
            v2, _ = pick(oneshot['times'], oneshot['pos_collapse'], target)
            line += f' {v2:9.4f}'
        print(line)

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    for name in ('collapse', 'stable'):
        if name in res:
            ax[0].plot(times, res[name]['pos'], label=f'自回归 ({name})')
            ax[1].plot(times, res[name]['rot'], label=f'自回归 ({name})')
    if oneshot:
        ax[0].plot(oneshot['times'], oneshot['pos_collapse'], 'k--', label='一次性出全窗 (collapse)')
        ax[1].plot(oneshot['times'], oneshot['rot_collapse'], 'k--', label='一次性出全窗 (collapse)')
    ax[0].set_xlabel('future time (s)'); ax[0].set_ylabel('normalized position error')
    ax[0].set_title('位置误差：自回归 vs 一次性'); ax[0].grid(alpha=0.3); ax[0].legend(fontsize=8)
    ax[1].set_xlabel('future time (s)'); ax[1].set_ylabel('rotation error (deg)')
    ax[1].set_title('旋转误差：自回归 vs 一次性'); ax[1].grid(alpha=0.3); ax[1].legend(fontsize=8)
    fig.tight_layout()
    p = os.path.join(args.out, 'ar_vs_oneshot.png')
    fig.savefig(p, dpi=140)
    plt.close(fig)
    with open(os.path.join(args.out, 'ar_rollout.json'), 'w', encoding='utf-8') as f:
        json.dump(dict(times=times, results=res, ckpt=os.path.abspath(args.ckpt),
                       oneshot=args.oneshot), f, ensure_ascii=False, indent=1)
    print('saved', p)


if __name__ == '__main__':
    main()
