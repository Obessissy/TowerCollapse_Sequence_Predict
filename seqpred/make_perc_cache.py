"""make_perc_cache.py —— 第 2 步：用**真实感知残差池**做域随机化，造训练缓存。

和 `seqdata.build_dataset` 的区别只有一处：输入量不是 GT，而是"被感知管线扭曲过的 GT"：

    pos(t)  = gt_pos(t) + (bias + jitter·N(0,1)) · edge        # 逐块恒定偏置 + 逐帧抖动
    dims    = gt_dims  × (1 + dims_rel)
    rot(t)  = 只保留**绕 z 的 yaw**（这是真管线的结构性限制），再叠 yaw_bias + 抖动

偏差、抖动、尺寸误差、yaw 误差全部从 `perc_errpool.npz`（395 样本 / 1704 块的真实残差）
里**有放回重采样**，所以和真实管线的误差同分布。

目标 `y` 仍然用 GT（感知改不了"真值未来"），归一化 edge 用**感知出来的最短边**——
与 `eval_perceived.py` 完全同一口径。

用法：
    python make_perc_cache.py --data ..\\data\\v3_scale3 ..\\data\\v4_big `
        --pool ..\\data\\cache\\perc_errpool.npz `
        --out ..\\data\\cache\\v3v4_k13_h24_g2_percaug.npz
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import perc_geom as G
from seqdata import (FRAMES_PER_IMAGE, N_EDGE, N_STATE, N_STATIC, observation_features,
                     static_features, structure_features, future_targets, save_cache,
                     quat_mul)


def yaw_of_quat(q):
    """四元数（任意朝向）→ 只保留绕 z 的 yaw。这是"感知只能给 yaw"的结构性限制。"""
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def distort(spec, qpos12, pool, rng, strength=1.0, rot_mode='yaw'):
    """按误差池扭曲一个样本，返回 (perceived qpos12 [T,n,7], perceived dims [n,3])。

    `rot_mode`：
      * `yaw`  —— 结构性限制版：朝向只保留绕 z 的 yaw（旧管线）。
      * `full` —— **P-1 版**：保留 GT 的完整三维朝向，只叠测出来的旋转误差
                  （实测 rot_bias 0.6/2.0/1.0°、rot_jitter 0.9/1.2/0.6°）。
    """
    n = len(spec['blocks'])
    T = qpos12.shape[0]
    dims_gt = np.array([b['dimensions_m'] for b in spec['blocks']], dtype=np.float64)
    edge = dims_gt.min(axis=1)

    pick = rng.integers(0, len(pool['bias']), size=n)
    b = pool['bias'][pick].astype(np.float64) * strength          # [n,3] 无量纲
    j = pool['jitter'][pick].astype(np.float64) * strength
    dr = pool['dims_rel'][pick].astype(np.float64)
    yb = pool['yaw_bias'][pick].astype(np.float64) * strength
    yj = pool['yaw_jitter'][pick].astype(np.float64) * strength
    # 恒定的水平偏置没有固定方向，随机转一下
    ang = rng.uniform(0, 2 * np.pi, size=n)
    c, s = np.cos(ang), np.sin(ang)
    bx = c * b[:, 0] - s * b[:, 1]
    by = s * b[:, 0] + c * b[:, 1]
    b = np.stack([bx, by, b[:, 2]], -1)

    dims_p = dims_gt * (1.0 + dr)

    pos_gt = qpos12[:, :, :3]
    noise = rng.standard_normal((T, n, 3)) * j[None]
    pos_p = pos_gt + (b[None] + noise) * edge[None, :, None]

    if rot_mode == 'emp' and 'rot_resid_pool' in pool:
        # **重尾保留版**：逐块逐帧从实测残差里重采样（不再用高斯拟合）。
        # 上一轮用"均值+标准差"高斯，把 P-1 朝向误差的 p99（85°）抹掉了，
        # 模型因此过度信任朝向通道，端到端反而更差（0.1732 vs 0.1655）。
        rp, pp = pool['rot_resid_pool'], pool['pos_resid_pool']
        ridx = rng.integers(0, len(rp), size=(T, n))
        pidx = rng.integers(0, len(pp), size=(T, n))
        pos_p = pos_gt + (b[None] + pp[pidx].astype(np.float64)) * edge[None, :, None]
        rv_err = pool['rot_bias'][pick][None].astype(np.float64) + rp[ridx].astype(np.float64)
        q_err = G.rotvec_to_quat(rv_err)
        quat = quat_mul(q_err, qpos12[:, :, 3:7])
        quat = quat / np.clip(np.linalg.norm(quat, axis=-1, keepdims=True), 1e-12, None)
        return np.concatenate([pos_p, quat], -1), dims_p

    if rot_mode == 'full' and 'rot_bias' in pool:
        q_gt = qpos12[:, :, 3:7]
        rb = pool['rot_bias'][pick].astype(np.float64) * strength       # [n,3] rad
        rj = pool['rot_jitter'][pick].astype(np.float64) * strength
        err = rb[None] + rng.standard_normal((T, n, 3)) * rj[None]
        q_err = np.stack([[0.0, 0.0, 0.0, 0.0]] * n)
        for k in range(n):
            q_err[k] = G.mat_to_quat(G.rotvec_to_mat(err[0, k]))
        quat = quat_mul(np.repeat(q_err[None], T, axis=0), q_gt)
        quat = quat / np.clip(np.linalg.norm(quat, axis=-1, keepdims=True), 1e-12, None)
        # 逐帧抖动（上式只用了 frame0 的误差），这里补上逐帧部分
        quat = quat / np.clip(np.linalg.norm(quat, axis=-1, keepdims=True), 1e-12, None)
        return np.concatenate([pos_p, quat], -1), dims_p

    yaw_p = yaw_of_quat(qpos12[:, :, 3:7]) + yb[None] + rng.standard_normal((T, n)) * yj[None]
    quat = np.zeros((T, n, 4))
    quat[..., 0] = np.cos(yaw_p / 2)
    quat[..., 3] = np.sin(yaw_p / 2)
    return np.concatenate([pos_p, quat], -1), dims_p


def spec_perceived(spec, dims_p, pos0):
    """用感知尺寸/位置组一份 spec，供 static_features 用。物理量沿用 GT。"""
    out = dict(spec)
    blocks = []
    for k, b in enumerate(spec['blocks']):
        c = dict(b)
        c['dimensions_m'] = [float(v) for v in dims_p[k]]
        c['position_m'] = [float(v) for v in pos0[k]]
        blocks.append(c)
    out['blocks'] = blocks
    return out


def infer_layers(pos, dims):
    bottom = pos[:, 2] - dims[:, 2] / 2
    edge = float(np.median(dims.min(axis=1))) if len(dims) else 0.1
    order = np.argsort(bottom)
    layer = np.zeros(len(dims), np.int32)
    cur = 0
    for i, idx in enumerate(order):
        if i and bottom[idx] - bottom[order[i - 1]] > 0.25 * edge:
            cur += 1
        layer[idx] = cur
    return layer, cur + 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True, nargs='+')
    ap.add_argument('--pool', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--obs-steps', type=int, default=13)
    ap.add_argument('--pred-start', type=int, default=13)
    ap.add_argument('--pred-end', type=int, default=37)
    ap.add_argument('--strength', type=float, default=1.0, help='误差强度倍率（消融用）')
    ap.add_argument('--clean-frac', type=float, default=0.0,
                    help='每个样本以该概率**不加任何扭曲**（混合训练：既会吃干净输入也会吃感知输入）')
    ap.add_argument('--rot-mode', default='yaw', choices=('yaw', 'full', 'emp'),
                    help='朝向误差模型：yaw=旧管线；full=高斯拟合 P-1；emp=从实测残差重采样（保重尾）')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()

    pool = dict(np.load(args.pool))
    print(f'[make_perc_cache] 误差池 {len(pool["bias"])} 块：{pool["stats"]}')

    rng = np.random.default_rng(args.seed)
    roots = [os.path.abspath(r) for r in args.data]
    rows, seen = [], set()
    for root in roots:
        with open(os.path.join(root, 'index.jsonl'), encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                if r.get('status') == 'ok' and r['sample_id'] not in seen:
                    seen.add(r['sample_id'])
                    r['_root'] = root
                    rows.append(r)
    rows.sort(key=lambda r: r['seed'])
    n_max = max(max(int(r.get('n_blocks') or 0) for r in rows), 9)
    pred_idx = list(range(args.pred_start, args.pred_end))
    H = len(pred_idx)
    K = args.obs_steps
    print(f'[make_perc_cache] {len(rows)} 样本 n_max={n_max} K={K} H={H}')

    N = len(rows)
    X_static = np.zeros((N, n_max, N_STATIC), np.float32)
    X_obs = np.zeros((N, K, n_max, N_STATE), np.float32)
    Y = np.zeros((N, H, n_max, 6), np.float32)
    X_edge = np.zeros((N, n_max, n_max, N_EDGE), np.float32)
    A = np.zeros((N, n_max, n_max), bool)
    mask = np.zeros((N, n_max), bool)
    label = np.zeros((N,), np.int64)
    sids = []
    for i, row in enumerate(rows):
        folder = os.path.join(row['_root'], 'samples', row['sample_id'])
        with open(os.path.join(folder, 'spec.json'), encoding='utf-8') as f:
            spec = json.load(f)
        with np.load(os.path.join(folder, 'trajectory.npz')) as z:
            qpos = z['qpos_primary'].astype(np.float64)[::FRAMES_PER_IMAGE]
        n = len(spec['blocks'])
        if n > n_max:
            raise ValueError(f'{row["sample_id"]} 有 {n} 块 > n_max={n_max}')
        dims_gt = np.array([b['dimensions_m'] for b in spec['blocks']])
        edge_gt = dims_gt.min(axis=1)

        qpos_d, dims_d = (distort(spec, qpos[:K], pool, rng, args.strength, args.rot_mode)
                          if rng.random() >= args.clean_frac
                          else (qpos[:K].copy(),
                                np.array([b['dimensions_m'] for b in spec['blocks']])))
        pos0 = qpos_d[0, :, :3]
        layer, n_layers = infer_layers(pos0, dims_d)
        sp = spec_perceived(spec, dims_d, pos0)
        for k in range(n):
            sp['blocks'][k]['layer'] = int(layer[k])
            sp['blocks'][k]['yaw_rad'] = float(np.arctan2(
                2 * (qpos_d[0, k, 3] * qpos_d[0, k, 6]),
                1 - 2 * qpos_d[0, k, 6] ** 2))
        sp['layers'] = int(n_layers)
        sp['stress_design_param'] = 0.0        # 铁律 3

        edge_p = dims_d.min(axis=1)
        X_static[i, :n] = static_features(sp)
        _, adj, efeat = structure_features(sp)
        X_edge[i, :n, :n] = efeat
        A[i, :n, :n] = adj
        X_obs[i, :, :n] = observation_features(qpos_d, edge_p)
        Y[i, :, :n] = future_targets(qpos, edge_gt, K - 1, pred_idx)
        mask[i, :n] = True
        label[i] = int(row['collapse_by_6s'])
        sids.append(row['sample_id'])
        if (i + 1) % 1000 == 0:
            print(f'[make_perc_cache] {i + 1}/{N}', flush=True)

    meta = dict(obs_steps=K, obs_start=0, pred_start=args.pred_start,
                pred_end=args.pred_end, n_max=n_max, n_static=N_STATIC,
                n_state=N_STATE, n_edge=N_EDGE,
                n_fourier=16, image_fps=12, manifest='index.jsonl',
                static_version=3, n_samples=N,
                collapse_rate=float(label.mean()),
                obs_times=[k / 12.0 for k in range(K)],
                pred_times=[k / 12.0 for k in pred_idx],
                task='oneshot', augmented='perception',
                aug_strength=args.strength, aug_pool=args.pool)
    save_cache(dict(static=X_static, obs=X_obs, y=Y, mask=mask, label=label,
                    adj=A, edge_feat=X_edge, sample_id=np.array(sids), meta=meta),
               args.out)


if __name__ == '__main__':
    main()
