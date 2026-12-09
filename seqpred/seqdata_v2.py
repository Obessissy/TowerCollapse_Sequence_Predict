"""seqdata_v2.py —— Planner Scorer v2（放前静态前瞻，K=1 零仿真观测）的数据管线。

与 v1（seqdata.py，K=13 看前 1 秒真实轨迹再预测 1-3 秒）的核心区别：
  1. 观测窗严格收紧到 K = 1（仅 t = 0 一帧静态构型，零速度、零角速度、零未来泄露）；
  2. 预测窗拉长到 0.083 - 3.0 s（H = 36 帧，连“放上去首秒怎么滑/怎么倾”一起预测）；
  3. 静态特征升级到 40 维：
       - 第 14 维 stress_design_param 强制置 0（彻底消除采样设计参数泄露）；
       - 原始 mx/my 改为支撑块局部系 yaw-aware 裕度（精确 SO(2) 不变）；
       - 新增 12 维放前几何与静力学量（全由 spec 计算，0 仿真）：
           28-30: 相对塔底的归一化 3D 坐标 (p - origin) / tower_edge
           31-33: 统一塔尺度下的块尺寸 dims / tower_edge
           34:    该块上方支撑子树的累计质量占比
           35-36: 上方累计质心在该块局部系的归一化偏心 (lx/hw, ly/hd)
           37:    该块顶面承受上方子树的累计支撑裕度
           38:    含自身与上方子树整体的质心对其下支撑块的裕度
           39:    全塔最小累计静力裕度（广播到每块）
  4. 可选：用已冻结的老 teacher（如 g2_s28，看过前 1 秒真值）提前抽取每个样本的
     t_logits [N] 与 t_mem [N, n_max, d_model]，供特权信息蒸馏使用。
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from seqdata import (FRAMES_PER_IMAGE, IMAGE_FPS, MATERIALS, N_EDGE, N_FOURIER,
                     N_STATE, future_targets, observation_features,
                     quat_to_rotmat, rotmat_to_6d, support_margins)

N_STATIC_V2 = 40


def _yaw_from_block(b):
    if 'yaw_rad' in b:
        return float(b['yaw_rad'])
    if 'yaw' in b:
        return float(b['yaw'])
    return 0.0


def _quat_from_yaw(yaw):
    h = 0.5 * float(yaw)
    return np.array([np.cos(h), 0.0, 0.0, np.sin(h)], dtype=np.float64)


def _local_margin_2d(target_xy, sup_xy, sup_half_xy, sup_yaw):
    """目标点在支撑块局部坐标系里的归一化偏心 (lx/hw, ly/hd) 与最小裕度。"""
    c, s = np.cos(-sup_yaw), np.sin(-sup_yaw)
    dx = float(target_xy[0] - sup_xy[0])
    dy = float(target_xy[1] - sup_xy[1])
    lx = c * dx - s * dy
    ly = s * dx + c * dy
    nx = lx / max(float(sup_half_xy[0]), 1e-9)
    ny = ly / max(float(sup_half_xy[1]), 1e-9)
    mx = 1.0 - abs(nx)
    my = 1.0 - abs(ny)
    return nx, ny, mx, my


def _support_graph(spec):
    """由初始 spec 构建有向支撑关系（支持单支撑与多支撑荷载分配）。

    返回：
      primary_parent: [n] int (-1 表示落地)
      load_weights:   [n, n] float，load_weights[j, i] 表示块 j 传给下方支撑块 i 的荷载比例
      adj:            [n, n] bool（无向主支撑邻接，兼容现有 GNN/注意力门）
      efeat:          [n, n, 6] float32（dx/e, dy/e, dz/e, frac, mx_local, my_local）
      struct8:        [n, 8] float32（对齐旧 static 16..23，但 mx/my 为局部系 yaw-aware）
    """
    blocks = spec['blocks']
    n = len(blocks)
    dims = np.array([b['dimensions_m'] for b in blocks], dtype=np.float64)
    pos = np.array([b['position_m'] for b in blocks], dtype=np.float64)
    yaw = np.array([_yaw_from_block(b) for b in blocks], dtype=np.float64)
    edge = dims.min(axis=1)
    half = dims[:, :2] / 2.0
    bottom = pos[:, 2] - dims[:, 2] / 2.0
    top = pos[:, 2] + dims[:, 2] / 2.0

    primary_parent = np.full(n, -1, dtype=np.int64)
    load_weights = np.zeros((n, n), dtype=np.float64)
    adj = np.zeros((n, n), dtype=bool)
    efeat = np.zeros((n, n, N_EDGE), dtype=np.float32)
    struct8 = np.zeros((n, 8), dtype=np.float32)

    for j in range(n):
        cands = []
        for i in range(n):
            if i == j:
                continue
            gap = bottom[j] - top[i]
            if gap < -0.02 * edge[j] or gap > 0.25 * edge[j]:
                continue
            # 水平投影重叠（用旋转外接近似足够筛出接触对，局部裕度精确带 yaw）
            ox = (min(pos[i, 0] + half[i, 0], pos[j, 0] + half[j, 0])
                  - max(pos[i, 0] - half[i, 0], pos[j, 0] - half[j, 0]))
            oy = (min(pos[i, 1] + half[i, 1], pos[j, 1] + half[j, 1])
                  - max(pos[i, 1] - half[i, 1], pos[j, 1] - half[j, 1]))
            if ox <= 0 or oy <= 0:
                continue
            area = float(ox * oy)
            cands.append((area, i))

        if not cands:
            dx = dy = 0.0
            dz = float(bottom[j])
            frac = 1.0
            mx = my = 1.0
            ground = 1.0
            sup_w = 5.0
        else:
            cands.sort(key=lambda t: t[0], reverse=True)
            best_area, best = cands[0]
            primary_parent[j] = best
            total_area = sum(a for a, _ in cands)
            for a, i in cands:
                load_weights[j, i] = a / max(total_area, 1e-12)

            dx = float(pos[j, 0] - pos[best, 0]) / edge[j]
            dy = float(pos[j, 1] - pos[best, 1]) / edge[j]
            dz = float(bottom[j] - top[best]) / edge[j]
            frac = float(best_area / max(dims[j, 0] * dims[j, 1], 1e-12))
            _, _, mx_raw, my_raw = _local_margin_2d(pos[j, :2], pos[best, :2], half[best], yaw[best])
            mx = float(np.clip(mx_raw, -1.0, 1.0))
            my = float(np.clip(my_raw, -1.0, 1.0))
            ground = 0.0
            sup_w = float(dims[best].min() / edge[j])
            adj[best, j] = adj[j, best] = True
            efeat[best, j] = efeat[j, best] = [dx, dy, dz, frac, mx, my]

        struct8[j] = [dx, dy, dz, frac, mx, my, ground, sup_w]

    return primary_parent, load_weights, adj, efeat, struct8


def cumulative_com_features(spec, primary_parent=None, load_weights=None):
    """计算放前静力学累计质心特征（纯几何 + 质量，0 仿真）。

    对每个块 i：
      - 按自顶向下荷载传递矩阵计算传到块 i 顶面的所有上覆块权重 w_above[j]（j 严格在 i 上方）；
      - 计算上覆荷载的加权质心在 i 局部系的偏心 (lx/hw_i, ly/hd_i) 与累计裕度 cum_margin_on_i；
      - 计算含 i 自身及上覆子树整体的质心对 i 下方主支撑块的裕度 subtree_margin_of_i；
      - 取全塔最小累计静力裕度 tower_min_cum_margin（同时可用于非学习物理基线）。
    """
    blocks = spec['blocks']
    n = len(blocks)
    dims = np.array([b['dimensions_m'] for b in blocks], dtype=np.float64)
    pos = np.array([b['position_m'] for b in blocks], dtype=np.float64)
    yaw = np.array([_yaw_from_block(b) for b in blocks], dtype=np.float64)
    half = dims[:, :2] / 2.0
    mass = np.array(spec['block_mass_kg'], dtype=np.float64)
    total_mass = max(float(mass.sum()), 1e-9)

    if primary_parent is None or load_weights is None:
        primary_parent, load_weights, _, _, _ = _support_graph(spec)

    # 按 z 从高到低拓扑传递荷载：T[j, i] = 块 j 的质量有多大比例压在块 i 顶面上（不含 j==i）
    order_desc = np.argsort(-pos[:, 2])
    trans = np.zeros((n, n), dtype=np.float64)
    for j in order_desc:
        # 块 j 把自身(1.0)以及压在 j 上方的全部荷载，按 load_weights[j, :] 传给下方支撑块
        parents = np.where(load_weights[j] > 0)[0]
        if len(parents) == 0:
            continue
        for p in parents:
            w = load_weights[j, p]
            trans[j, p] += w
            # 所有压在 j 上的块 k 也按比例 w 传给 p
            trans[:, p] += trans[:, j] * w

    cum_load_frac = np.zeros(n, dtype=np.float64)
    cum_lx = np.zeros(n, dtype=np.float64)
    cum_ly = np.zeros(n, dtype=np.float64)
    cum_margin_on = np.ones(n, dtype=np.float64)
    subtree_margin = np.ones(n, dtype=np.float64)

    for i in range(n):
        w_above = trans[:, i] * mass                      # [n]
        m_above = float(w_above.sum())
        cum_load_frac[i] = m_above / total_mass
        if m_above > 1e-12:
            com_above = (w_above[:, None] * pos[:, :2]).sum(axis=0) / m_above
            nx, ny, mx, my = _local_margin_2d(com_above, pos[i, :2], half[i], yaw[i])
            cum_lx[i] = np.clip(nx, -3.0, 3.0)
            cum_ly[i] = np.clip(ny, -3.0, 3.0)
            cum_margin_on[i] = min(mx, my)
        else:
            cum_margin_on[i] = 1.0

        # {i} + 压在 i 上方的全部荷载，作为一个整体压在 i 的主支撑块上
        p = int(primary_parent[i])
        if p >= 0:
            w_sub = w_above.copy()
            w_sub[i] += mass[i]
            m_sub = float(w_sub.sum())
            com_sub = (w_sub[:, None] * pos[:, :2]).sum(axis=0) / max(m_sub, 1e-12)
            _, _, mx_s, my_s = _local_margin_2d(com_sub, pos[p, :2], half[p], yaw[p])
            subtree_margin[i] = min(mx_s, my_s)
        else:
            subtree_margin[i] = 1.0

    # 全塔最小累计静力裕度（衡量任意一层是否已经整体重心越界）
    tower_min = float(min(cum_margin_on.min(), subtree_margin.min())) if n > 0 else 1.0
    feats = np.stack([
        cum_load_frac,
        cum_lx,
        cum_ly,
        np.clip(cum_margin_on, -2.0, 2.0),
        np.clip(subtree_margin, -2.0, 2.0),
        np.full(n, np.clip(tower_min, -2.0, 2.0)),
    ], axis=1).astype(np.float32)
    return feats, tower_min


def static_features_v2(spec):
    """每块 40 维放前静态特征（严格零仿真、零设计参数泄露）。

    返回: (static [n, 40], adj [n, n], efeat [n, n, 6], tower_min_cum_margin float)
    """
    blocks = spec['blocks']
    n = len(blocks)
    dims = np.array([b['dimensions_m'] for b in blocks], dtype=np.float64)
    pos = np.array([b['position_m'] for b in blocks], dtype=np.float64)
    edge = dims.min(axis=1)
    tower_edge = float(edge.min()) if n > 0 else 0.05
    mass = np.array(spec['block_mass_kg'], dtype=np.float64)
    prof = spec['physical_profile']
    layers_val = max(1, int(spec.get('layers', max(b['layer'] for b in blocks) + 1)))

    primary_parent, load_weights, adj, efeat, struct8 = _support_graph(spec)
    m_self, m_tower, _ = support_margins(spec)
    cum6, tower_min_cum = cumulative_com_features(spec, primary_parent, load_weights)

    # 塔底参考原点：取底层（layer==0，若无则取最低 z 块）的水平中心 + z=0 地面
    min_layer = min(int(b.get('layer', 0)) for b in blocks)
    base_idx = [i for i, b in enumerate(blocks) if int(b.get('layer', 0)) == min_layer]
    origin_xy = pos[base_idx, :2].mean(axis=0)
    origin = np.array([origin_xy[0], origin_xy[1], 0.0], dtype=np.float64)
    rel_pos = (pos - origin[None]) / max(tower_edge, 1e-6)
    dims_norm_tower = dims / max(tower_edge, 1e-6)

    top_layer = max(int(b.get('layer', 0)) for b in blocks)
    feats = [
        dims / edge[:, None],                                           # 0-2   形状（各自最短边=1）
        np.log10(np.maximum(mass, 1e-9))[:, None] / 3.0,                # 3     质量
        np.full((n, 1), np.log10(prof['density_kg_m3']) / 4.0),         # 4     密度
        np.full((n, 1), prof['block_friction']),                        # 5     块摩擦
        np.full((n, 1), prof['ground_friction']),                       # 6     地摩擦
        np.full((n, 1), spec['gravity_m_s2'] / 9.81),                   # 7     重力倍数
        np.array([[b['layer']] for b in blocks]) / layers_val,          # 8     层号
        np.full((n, 1), layers_val / 9.0),                              # 9     总层数
        np.full((n, 1), n / 9.0),                                       # 10    总块数
        np.full((n, 3), [1.0 if prof['material'] == m else 0.0
                         for m in MATERIALS]),                          # 11-13 材质 one-hot
        np.zeros((n, 1), dtype=np.float64),                             # 14    强制置 0（屏蔽 stress_design_param 泄露）
        np.array([[1.0 if b['layer'] == 0 else 0.0] for b in blocks]),  # 15    是否底层
        struct8,                                                        # 16-23 主支撑几何（局部系 yaw-aware）
        np.log10(np.maximum(edge, 1e-6))[:, None],                      # 24    log10(最短边/米)
        np.clip(m_self, -2.0, 2.0)[:, None],                            # 25    本块单步支撑裕度
        np.full((n, 1), float(np.clip(m_tower, -2.0, 2.0))),            # 26    全塔最小单步裕度
        np.array([[1.0 if b['layer'] == top_layer else 0.0]             # 27    是否顶层（规划候选块位置）
                  for b in blocks]),
        rel_pos,                                                        # 28-30 相对塔底 3D 坐标 / tower_edge
        dims_norm_tower,                                                # 31-33 统一塔尺度尺寸 / tower_edge
        cum6,                                                           # 34-39 累计上覆子树静力特征（6 维）
    ]
    static = np.concatenate(feats, axis=1).astype(np.float32)
    assert static.shape == (n, N_STATIC_V2), f'Unexpected static shape {static.shape}'
    return static, adj, efeat, tower_min_cum


def obs_from_spec_t0(spec):
    """纯静态 t=0 观测特征 [1, n, 15]（完全不依赖 MuJoCo 轨迹）。

    disp=0, vel=0, ang=0, rot6=由各块初始四元数/yaw 算出的精确 3D 姿态。
    """
    blocks = spec['blocks']
    n = len(blocks)
    q = np.zeros((1, n, 4), dtype=np.float64)
    for i, b in enumerate(blocks):
        if 'quat_wxyz' in b:
            q[0, i] = np.asarray(b['quat_wxyz'], dtype=np.float64)
        else:
            q[0, i] = _quat_from_yaw(_yaw_from_block(b))
    R = quat_to_rotmat(q)
    rot6 = rotmat_to_6d(R)                               # [1, n, 6]
    obs = np.zeros((1, n, N_STATE), dtype=np.float32)
    obs[..., 6:12] = rot6.astype(np.float32)
    return obs


def build_v2_dataset(roots, manifest='index.jsonl', pred_start=1, pred_end=37,
                     n_max=None):
    """从原始数据目录构建 v2 放前静态缓存（K=1, H=36, 0.083-3.0 s）。"""
    if isinstance(roots, str):
        roots = [roots]
    rows = []
    seen = set()
    for root in roots:
        with open(os.path.join(root, manifest), encoding='utf-8') as f:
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

    pred_idx = list(range(pred_start, pred_end))
    H = len(pred_idx)
    if n_max is None:
        n_max = max(max((int(r.get('n_blocks') or 0) for r in rows), default=10), 10)

    N = len(rows)
    print(f'[seqdata_v2] {N} 样本, n_max={n_max}, K=1 (t=0 静态), '
          f'H={H} ({pred_start / IMAGE_FPS:.3f}-{pred_idx[-1] / IMAGE_FPS:.2f} s)')

    X_static = np.zeros((N, n_max, N_STATIC_V2), dtype=np.float32)
    X_obs = np.zeros((N, 1, n_max, N_STATE), dtype=np.float32)
    Y = np.zeros((N, H, n_max, 6), dtype=np.float32)
    X_edge = np.zeros((N, n_max, n_max, N_EDGE), dtype=np.float32)
    A = np.zeros((N, n_max, n_max), dtype=bool)
    mask = np.zeros((N, n_max), dtype=bool)
    label = np.zeros((N,), dtype=np.int64)
    cum_min_arr = np.zeros((N,), dtype=np.float32)
    sample_id = []

    for i, row in enumerate(rows):
        folder = os.path.join(row['_root'], 'samples', row['sample_id'])
        with open(os.path.join(folder, 'spec.json'), encoding='utf-8') as f:
            spec = json.load(f)
        with np.load(os.path.join(folder, 'trajectory.npz')) as z:
            qpos = z['qpos_primary'].astype(np.float64)[::FRAMES_PER_IMAGE]   # 73 帧
        n = len(spec['blocks'])
        if n > n_max:
            raise ValueError(f'{row["sample_id"]} 有 {n} 块，超过 n_max={n_max}')
        edge = np.array([min(b['dimensions_m']) for b in spec['blocks']], dtype=np.float64)

        st, adj, efeat, cum_min = static_features_v2(spec)
        X_static[i, :n] = st
        X_edge[i, :n, :n] = efeat
        A[i, :n, :n] = adj
        # 用 t=0 真实姿态（与 obs_from_spec_t0 对齐，零速度零位移）
        X_obs[i, :, :n] = observation_features(qpos[0:1], edge)
        Y[i, :, :n] = future_targets(qpos, edge, 0, pred_idx)
        mask[i, :n] = True
        label[i] = int(row['collapse_by_6s'])
        cum_min_arr[i] = float(cum_min)
        sample_id.append(row['sample_id'])
        if (i + 1) % 2000 == 0 or (i + 1) == N:
            print(f'[seqdata_v2] {i + 1}/{N}', flush=True)

    meta = dict(
        obs_steps=1, obs_start=0, pred_start=pred_start, pred_end=pred_end,
        n_max=n_max, n_static=N_STATIC_V2, n_state=N_STATE, n_edge=N_EDGE,
        n_fourier=N_FOURIER, image_fps=IMAGE_FPS, manifest=manifest,
        static_version='v2_preplacement_40d',
        n_samples=N, collapse_rate=float(label.mean()),
        obs_times=[0.0],
        pred_times=[k / IMAGE_FPS for k in pred_idx],
    )
    return dict(
        static=X_static, obs=X_obs, y=Y, mask=mask, label=label,
        adj=A, edge_feat=X_edge, cum_min_margin=cum_min_arr,
        sample_id=np.array(sample_id), meta=meta,
    )


def attach_teacher_targets(data, teacher_ckpt, teacher_cache, batch_size=256, device='cuda'):
    """用老 teacher（如 g2_s28，K=13）按 sample_id 对齐抽取特权表征 t_logits 与 t_mem。"""
    import torch
    from block_transformer import load_checkpoint

    if device == 'cuda' and not torch.cuda.is_available():
        device = 'cpu'
    model, cfg, _ = load_checkpoint(teacher_ckpt, map_location='cpu')
    model.to(device).eval()

    with np.load(teacher_cache, allow_pickle=False) as z:
        t_sids = [str(s) for s in z['sample_id']]
        sid_to_idx = {s: i for i, s in enumerate(t_sids)}
        target_sids = [str(s) for s in data['sample_id']]
        order = np.array([sid_to_idx[s] for s in target_sids], dtype=np.int64)

        t_static = z['static'][order, :, :cfg.n_static]
        t_obs = z['obs'][order]
        t_mask = z['mask'][order]
        t_adj = z['adj'][order] if 'adj' in z else None
        t_ef = z['edge_feat'][order] if 'edge_feat' in z else None

    N, n_max = t_mask.shape
    d = cfg.d_model
    t_logits = np.zeros((N,), dtype=np.float32)
    t_mem = np.zeros((N, n_max, d), dtype=np.float16)

    with torch.no_grad():
        for lo in range(0, N, batch_size):
            hi = min(N, lo + batch_size)
            st = torch.from_numpy(np.ascontiguousarray(t_static[lo:hi])).float().to(device)
            ob = torch.from_numpy(np.ascontiguousarray(t_obs[lo:hi])).float().to(device)
            mk = torch.from_numpy(np.ascontiguousarray(t_mask[lo:hi])).bool().to(device)
            ad = torch.from_numpy(np.ascontiguousarray(t_adj[lo:hi])).bool().to(device) if t_adj is not None else None
            ef = torch.from_numpy(np.ascontiguousarray(t_ef[lo:hi])).float().to(device) if t_ef is not None else None

            mem = model.encode(st, ob, mk, ad, ef)
            w = mk.unsqueeze(-1).to(mem.dtype)
            pooled = (mem * w).sum(1) / w.sum(1).clamp(min=1.0)
            logits = model.head_cls(pooled).squeeze(-1)

            t_logits[lo:hi] = logits.cpu().numpy()
            t_mem[lo:hi] = mem.cpu().numpy().astype(np.float16)

    acc = float(((t_logits > 0) == (data['label'] > 0)).mean())
    print(f'[seqdata_v2] teacher {os.path.basename(os.path.dirname(teacher_ckpt))} '
          f'提取完成: N={N}, 全库分类准确率={acc * 100:.2f}%')
    data['teacher_logits'] = t_logits
    data['teacher_mem'] = t_mem
    data['meta']['teacher_ckpt'] = teacher_ckpt
    return data


def save_v2_cache(data, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    payload = {k: v for k, v in data.items() if k != 'meta'}
    payload['meta'] = np.array(json.dumps(data['meta'], ensure_ascii=False))
    np.savez_compressed(path, **payload)
    mb = os.path.getsize(path) / (1024 ** 2)
    print(f'[seqdata_v2] 缓存写入 {path} ({mb:.2f} MB)')


def load_v2_cache(path):
    with np.load(path, allow_pickle=False) as z:
        out = {k: z[k] for k in z.files if k != 'meta'}
        out['meta'] = json.loads(str(z['meta']))
        return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', nargs='+', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--pred-start', type=int, default=1)
    ap.add_argument('--pred-end', type=int, default=37)
    ap.add_argument('--teacher-ckpt', default=None)
    ap.add_argument('--teacher-cache', default=None)
    args = ap.parse_args()

    d = build_v2_dataset(args.data, pred_start=args.pred_start, pred_end=args.pred_end)
    if args.teacher_ckpt and args.teacher_cache:
        d = attach_teacher_targets(d, args.teacher_ckpt, args.teacher_cache)
    save_v2_cache(d, args.out)
