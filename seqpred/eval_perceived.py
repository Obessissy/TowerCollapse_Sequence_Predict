"""eval_perceived.py —— 把模型输入换成"感知出来的状态"，跑同一套 pos_err。

口径完全不变：模型的输出仍是 [N,n,H,6]、目标仍是 GT 的 `y`（缓存里那份）、
指标仍是 `eval_model.metrics` + `summarize`。**唯一变的是输入**：

    static / obs / adj / edge_feat  ← 由 perceive_solve 重建出来的几何重新算

三条铁律（见 PLAN_perceived_IO.md §3.2）：
1. `adj` / `edge_feat` 由**感知几何**重算，绝不沿用缓存里 GT 的那份；
2. `obs` 归一化用的 edge 用**感知出来的最短边**；目标 `y` 用 GT 的最短边；
3. `static` 第 14 维（设计偏心度 u）清零 —— 生成器参数，感知器拿不到。

槽位：P-0 是 oracle 检测，seg id 就是 spec 里的块序号，所以**直接按 id-1 放进槽位**
（这就是"完美检测"的含义，报告里必须标注）。P-1 要换成匈牙利匹配。

用法：
    python eval_perceived.py --perc ..\\data\\perc5_v3 --data ..\\data\\v3_scale3 `
        --cache ..\\data\\cache\\v3v4_k13_h24_g2.npz `
        --splits ..\\data\\cache\\splits_v3test.json --ckpt ..\\runs\\g2_s28\\best.pt
"""
import argparse
import copy
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import perc_geom as G
from block_transformer import load_checkpoint
from eval_model import match_static, metrics, model_predict, summarize, to_device
from seqdata import (N_EDGE, N_STATE, N_STATIC, load_cache, observation_features,
                     static_features, structure_features)


def infer_layers(pos, dims):
    """从感知几何推层号：按底面高度聚类。这是几何可推的量，不算作弊。"""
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


def smooth_traj(pos, mode='none'):
    """对每个块的 13 帧位置做时间平滑。pos [T,n,3]。

    **为什么必须要这一步**：模型吃的速度是逐帧差分，而感知的位置误差几乎是**逐帧独立**的，
    差分不但不抵消、还放大两倍。有意思的是"质心法"虽然位置误差更大（0.21×edge），
    但它是一个**近似恒定的偏置**，差分后自动抵消，所以端到端反而更好
    （0.2115 vs 0.2259）。这说明该修的不是位置精度，而是**速度通道**。
    """
    if mode == 'none' or pos.shape[0] < 3:
        return pos
    T = pos.shape[0]
    t = np.arange(T, dtype=np.float64)
    if mode == 'poly2':
        A = np.stack([np.ones(T), t, t * t], 1)
        coef, *_ = np.linalg.lstsq(A, pos.reshape(T, -1), rcond=None)
        return (A @ coef).reshape(pos.shape)
    if mode == 'ema':
        out = pos.copy()
        a = 0.5
        for k in range(1, T):
            out[k] = a * pos[k] + (1 - a) * out[k - 1]
            out[0] = pos[0]
        return out
    raise ValueError(mode)


def perceived_sample(perc_dir, sid, gt_spec, n_max, use_gt_dims=False, use_gt_edge=False,
                     smooth='none', perc_name='perc.npz'):
    """返回 (static [n_max,N_STATIC], obs [T,n_max,N_STATE], adj, efeat, mask)。

    `use_gt_dims` / `use_gt_edge` 是**消融开关**，用来定位感知误差里哪一部分最致命：
    把某一部分换成 GT，代价掉多少，就知道该优先改哪。
    """
    with np.load(os.path.join(perc_dir, 'samples', sid, perc_name)) as z:
        pos, dims, yaw, ids = z['pos'], z['dims'], z['yaw'], z['ids']
        rotvec = z['rotvec'] if 'rotvec' in z.files else None
    T, n = pos.shape[0], len(ids)
    if yaw.ndim == 1:                       # 老格式：yaw 是 [n]，逐帧广播
        yaw = np.repeat(yaw[None], T, axis=0)
    if n > n_max:
        raise ValueError(f'{sid}: {n} 块 > n_max={n_max}')
    pos = smooth_traj(pos, smooth)

    gt_dims = np.array([gt_spec['blocks'][int(i) - 1]['dimensions_m'] for i in ids])
    gt_yaw = np.array([gt_spec['blocks'][int(i) - 1]['yaw_rad'] for i in ids])
    if use_gt_dims:
        dims, yaw = gt_dims, np.repeat(gt_yaw[None], T, axis=0)
    edge = dims.min(axis=1)
    if use_gt_edge:
        edge = gt_dims.min(axis=1)

    quat = np.zeros((T, n, 4))
    if rotvec is not None:
        # P-1 升级版：完整三维朝向（能表示俯仰/翻滚）
        for t in range(T):
            for k in range(n):
                quat[t, k] = G.mat_to_quat(G.rotvec_to_mat(rotvec[t, k]))
    else:
        quat[..., 0] = np.cos(yaw / 2)
        quat[..., 3] = np.sin(yaw / 2)
    qpos12 = np.concatenate([pos, quat], axis=-1)   # [T,n,7]

    layer, n_layers = infer_layers(pos[0], dims)
    spec = copy.deepcopy(gt_spec)
    blocks = []
    for k in range(n):
        gi = int(ids[k]) - 1                     # oracle：seg id - 1 = GT 块序号
        b = dict(gt_spec['blocks'][gi])          # 物理量（密度等）沿用 GT，见 §4
        b['position_m'] = [float(v) for v in pos[0, k]]
        b['dimensions_m'] = [float(v) for v in dims[k]]
        b['yaw_rad'] = float(yaw[0, k])
        b['layer'] = int(layer[k])
        blocks.append(b)
    spec['blocks'] = blocks
    spec['block_mass_kg'] = [gt_spec['block_mass_kg'][int(ids[k]) - 1] for k in range(n)]
    spec['layers'] = int(n_layers)
    spec['stress_design_param'] = 0.0        # 铁律 3：u 只有生成器知道

    obs_p = observation_features(qpos12, edge)                     # [T,n,N_STATE]
    static_p = static_features(spec)                               # [n,N_STATIC]
    _, adj_p, efeat_p = structure_features(spec)

    static = np.zeros((n_max, N_STATIC), np.float32)
    obs = np.zeros((T, n_max, N_STATE), np.float32)
    adj = np.zeros((n_max, n_max), bool)
    efeat = np.zeros((n_max, n_max, N_EDGE), np.float32)
    mask = np.zeros(n_max, bool)
    for k in range(n):
        s = int(ids[k]) - 1                    # oracle 对应关系：seg id - 1 = GT 槽位
        if not (0 <= s < n_max):
            continue
        static[s] = static_p[k]
        obs[:, s] = obs_p[:, k]
        mask[s] = True
    idx = [int(i) - 1 for i in ids if 0 <= int(i) - 1 < n_max]
    adj[np.ix_(idx, idx)] = adj_p[np.ix_(range(n), range(n))]
    efeat[np.ix_(idx, idx)] = efeat_p[np.ix_(range(n), range(n))]
    return static, obs, adj, efeat, mask


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--perc', required=True)
    ap.add_argument('--data', required=True, help='源数据集根（取 GT spec）')
    ap.add_argument('--cache', required=True)
    ap.add_argument('--splits', required=True)
    ap.add_argument('--ckpt', required=True, help='best.pt')
    ap.add_argument('--split', default='test')
    ap.add_argument('--limit', type=int, default=0, help='只跑前 N 个（0=全部可用）')
    ap.add_argument('--out', default=None)
    ap.add_argument('--use-gt-dims', action='store_true', help='消融：尺寸/yaw 用 GT')
    ap.add_argument('--use-gt-edge', action='store_true', help='消融：归一化 edge 用 GT')
    ap.add_argument('--gt-static', action='store_true', help='消融：static 用 GT')
    ap.add_argument('--gt-obs', action='store_true', help='消融：obs 用 GT')
    ap.add_argument('--gt-rot', action='store_true', help='消融：只有朝向通道用 GT')
    ap.add_argument('--perc-name', default='perc.npz', help='逐帧结果文件名（A/B 不同设置）')
    ap.add_argument('--cpu', action='store_true', help='强制 CPU（本机 GPU 被占用时用）')
    ap.add_argument('--smooth', default='none', choices=('none', 'poly2', 'ema'),
                    help='对感知轨迹做时间平滑（修速度通道）')
    args = ap.parse_args()

    import torch

    cache = load_cache(args.cache)
    meta = cache['meta']
    T = int(meta['obs_steps'])
    n_max = int(meta['n_max'])
    sids = [str(s) for s in cache['sample_id']]
    with open(args.splits, encoding='utf-8') as f:
        splits = json.load(f)
    raw = splits[args.split]
    if len(raw) and isinstance(raw[0], str):          # splits 里存的是 sample_id
        pos_of = {s: i for i, s in enumerate(sids)}
        test_idx = np.asarray([pos_of[s] for s in raw if s in pos_of], dtype=int)
    else:
        test_idx = np.asarray(raw, dtype=int).reshape(-1)

    perc = os.path.abspath(args.perc)
    with open(os.path.join(perc, 'manifest.json'), encoding='utf-8') as f:
        have = set(json.load(f)['sample_ids'])

    # 只保留"既在 test 里、又被感知过"的样本
    sel = [(int(i), sids[int(i)]) for i in test_idx if sids[int(i)] in have]
    if args.limit:
        sel = sel[:args.limit]
    print(f'[eval_perceived] test {len(test_idx)} 个，其中已感知 {len(sel)} 个')

    device = 'cpu' if args.cpu else ('cuda' if torch.cuda.is_available() else 'cpu')
    model, cfg, _ = load_checkpoint(args.ckpt, map_location='cpu')
    model.to(device).eval()
    T_gt = match_static(to_device(cache, device), cfg)

    M = len(sel)
    st = np.zeros((M, n_max, T_gt['static'].shape[-1]), np.float32)
    ob = np.zeros((M, T, n_max, N_STATE), np.float32)
    ad = np.zeros((M, n_max, n_max), bool)
    ef = np.zeros((M, n_max, n_max, N_EDGE), np.float32)
    mk = np.zeros((M, n_max), bool)
    rows = []
    for m, (ci, sid) in enumerate(sel):
        gt_spec = json.load(open(os.path.join(args.data, 'samples', sid, 'spec.json'),
                                 encoding='utf-8'))
        s, o, a, e, k = perceived_sample(perc, sid, gt_spec, n_max,
                                         use_gt_dims=args.use_gt_dims,
                                         use_gt_edge=args.use_gt_edge,
                                         smooth=args.smooth,
                                         perc_name=args.perc_name)
        st[m], ob[m], ad[m], ef[m], mk[m] = s, o, a, e, k
        per = dict(sample_id=sid, n_gt=len(gt_spec['blocks']), n_perc=int(k.sum()))

    sel_idx = np.asarray([c for c, _ in sel], dtype=int)
    if args.gt_static:
        st[:, :, :cache['static'].shape[-1]] = cache['static'][sel_idx]
    if args.gt_obs:
        ob[:] = cache['obs'][sel_idx]
    if args.gt_rot:
        # 只把**朝向通道**（rot6 + 角速度，obs[...,6:15]）换回 GT，位置仍是感知的
        ob[..., 6:15] = cache['obs'][sel_idx][..., 6:15]
    T_perc = match_static(dict(
        static=st, obs=ob, adj=ad, edge_feat=ef, mask=mk,
        y=cache['y'][sel_idx],                  # 注意：cache 里 y 是 [N,H,n,6]，
        label=cache['label'][sel_idx]), cfg)    # to_device 会再 permute 成 [N,n,H,6]
    T_perc = to_device(T_perc, device)

    idx_local = np.arange(M)
    pp, pr, _ = model_predict(model, T_perc, idx_local)
    ep_p, er_p = metrics(pp, pr, T_perc, idx_local)

    idx_gt = np.asarray([c for c, _ in sel])
    gp, gr, _ = model_predict(model, T_gt, idx_gt)
    ep_g, er_g = metrics(gp, gr, T_gt, idx_gt)

    lab = T_gt['label'][idx_gt].cpu().numpy()
    nf, fps, ps = T_gt['y'].shape[2], 12, int(meta['pred_start'])
    res_p = summarize(ep_p, er_p, lab, nf, fps, ps)
    res_g = summarize(ep_g, er_g, lab, nf, fps, ps)

    print(f'\n样本数 {M}（倒塌 {int((lab == 1).sum())} / 稳定 {int((lab == 0).sum())}）')
    print(f'{"输入":<10}{"3.0s 全体":>12}{"倒塌":>10}{"稳定":>10}{"1.5s 全体":>12}')
    for name, r in (('GT 几何', res_g), ('感知几何', res_p)):
        a = r['at']
        print(f'{name:<10}{a["3.0s"]["pos_all"]:>12.4f}'
              f'{(a["3.0s"]["pos_collapse"] or float("nan")):>10.4f}'
              f'{(a["3.0s"]["pos_stable"] or float("nan")):>10.4f}'
              f'{a["1.5s"]["pos_all"]:>12.4f}')
    d = res_p['at']['3.0s']['pos_all'] - res_g['at']['3.0s']['pos_all']
    print(f'\n感知带来的代价: {d:+.4f}（{d / max(res_g["at"]["3.0s"]["pos_all"], 1e-9) * 100:+.1f}%）')

    if args.out:
        with open(args.out, 'w', encoding='utf-8') as f:
            json.dump(dict(n=M, gt=res_g, perc=res_p,
                           n_blocks_gt=[r['n_gt'] for r in rows],
                           n_blocks_perc=[r['n_perc'] for r in rows]),
                      f, ensure_ascii=False, indent=1)
        print(f'写入 {args.out}')


if __name__ == '__main__':
    main()
