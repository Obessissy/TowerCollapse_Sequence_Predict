"""外推实验：训练在 1.0 → 3.0 s，直接预测到 6.0 s。

对比三种"往训练时域之外推"的做法：
  1. **Neural ODE**（自治加速度场）：积分到 60 帧就是 6 s —— 架构上合法的外推；
  2. **查询解码器硬外推**：把 t_pred 换成 37..72 帧（模型从没见过这些时间），
     相当于"让网络在没训练过的时间上做插值/外推"；
  3. **persistence**：一直不动（从 1.0 s 的状态冻结）。

用法：
    python ode_extrap.py --cache ../data/cache/v3v4_k13_h24_g.npz \
        --ckpt ../runs/bt_k13_ode/best.pt --query-ckpt ../runs/bt_k13_struct/best.pt \
        --data ../data/v3_scale3 --split-file ../data/cache/splits_v3test.json --out ../runs/bt_k13_ode
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from block_transformer import load_checkpoint, quat_angle_deg
from seqdata import FRAMES_PER_IMAGE, load_cache, quat_normalize

T0_FRAME = 12          # 参考帧 = 1.0 s
T_END = 72             # 6.0 s（数据里有 121 帧可用）


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache', required=True)
    ap.add_argument('--ckpt', required=True, help='ODE 模型')
    ap.add_argument('--query-ckpt', default='', help='查询解码器模型（做硬外推对照）')
    ap.add_argument('--data', required=True)
    ap.add_argument('--split-file', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = ap.parse_args()

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    matplotlib.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
    matplotlib.rcParams['axes.unicode_minus'] = False

    from seqdata import static_features
    meta = load_cache(args.cache)['meta']
    ids = json.load(open(args.split_file, encoding='utf-8'))['test']
    rowmap = {}
    with open(os.path.join(args.data, 'index.jsonl'), encoding='utf-8') as f:
        for line in f:
            r = json.loads(line)
            if r.get('status') == 'ok':
                rowmap[r['sample_id']] = r
    picked = [s for s in ids if s in rowmap]

    # ---- 读 GT 轨迹（到 6 s）与最后一帧观测
    N = len(picked)
    n_max = meta['n_max']
    T = T_END - T0_FRAME                        # 59 帧：13..71 → 1.083..5.92 s
    K = meta['obs_steps']
    gt_p = np.zeros((N, T, n_max, 3), dtype=np.float32)
    gt_rv = np.zeros((N, T, n_max, 3), dtype=np.float32)
    static = np.zeros((N, n_max, meta['n_static']), dtype=np.float32)
    obs = np.zeros((N, K, n_max, meta['n_state']), dtype=np.float32)
    mask = np.zeros((N, n_max), dtype=bool)
    edge = np.ones((N, n_max), dtype=np.float32)
    label = np.zeros(N, dtype=np.int64)

    cache = load_cache(args.cache)
    id2idx = {str(s): i for i, s in enumerate(cache['sample_id'])}

    for j, sid in enumerate(picked):
        folder = os.path.join(args.data, 'samples', sid)
        with open(os.path.join(folder, 'spec.json'), encoding='utf-8') as f:
            spec = json.load(f)
        with np.load(os.path.join(folder, 'trajectory.npz')) as z:
            qp = z['qpos_primary'].astype(np.float32)[::FRAMES_PER_IMAGE]
        n = len(spec['blocks'])
        e = np.array([min(b['dimensions_m']) for b in spec['blocks']], dtype=np.float32)
        p0 = qp[T0_FRAME, :n, :3]
        q0 = quat_normalize(qp[T0_FRAME, :n, 3:7])
        gt_p[j, :, :n] = (qp[T0_FRAME + 1:T_END + 1, :n, :3] - p0[None]) / e[None, :, None]
        dq = (q0[None] * qp[T0_FRAME + 1:T_END + 1, :n, 3:7]).sum(-1)     # 近似角
        gt_rv[j, :, :n] = (qp[T0_FRAME + 1:T_END + 1, :n, 3:7]
                           * np.sign(dq)[..., None])[:, :, :3] * 2.0      # 占位，仅用于尺度检查
        ei = id2idx[sid]
        static[j] = cache['static'][ei]
        obs[j] = cache['obs'][ei]
        mask[j] = cache['mask'][ei]
        edge[j, :n] = e
        label[j] = int(rowmap[sid]['collapse_by_6s'])
        # 真值旋转向量要用精确 log 映射，交给下面的 numpy 版本重算
        gt_rv[j] = 0.0

    # 精确的 GT 相对旋转（rotvec of q0^-1 q_t）
    def rotvec_between_np(qa, qb):
        qa = qa / np.linalg.norm(qa, axis=-1, keepdims=True)
        qb = qb / np.linalg.norm(qb, axis=-1, keepdims=True)
        qr = np.concatenate([
            qa[..., :1] * qb[..., :1] + (qa[..., 1:] * qb[..., 1:]).sum(-1, keepdims=True),
            -qa[..., :1] * qb[..., 1:] + qb[..., :1] * qa[..., 1:]
            - np.cross(qa[..., 1:], qb[..., 1:])], axis=-1)
        qr = np.where(qr[..., :1] < 0, -qr, qr)
        v = qr[..., 1:]
        n = np.linalg.norm(v, axis=-1, keepdims=True)
        return v / np.maximum(n, 1e-9) * (2 * np.arctan2(n, qr[..., :1]))

    for j, sid in enumerate(picked):
        folder = os.path.join(args.data, 'samples', sid)
        with open(os.path.join(folder, 'spec.json'), encoding='utf-8') as f:
            spec = json.load(f)
        with np.load(os.path.join(folder, 'trajectory.npz')) as z:
            qp = z['qpos_primary'].astype(np.float32)[::FRAMES_PER_IMAGE]
        n = len(spec['blocks'])
        q0 = qp[T0_FRAME, :n, 3:7]
        gt_rv[j, :, :n] = rotvec_between_np(np.repeat(q0[None], T, axis=0),
                                            qp[T0_FRAME + 1:T_END + 1, :n, 3:7])

    P = torch.from_numpy(gt_p).to(args.device)
    RV = torch.from_numpy(gt_rv).to(args.device)
    S = torch.from_numpy(static).to(args.device)
    O = torch.from_numpy(obs).to(args.device)
    M = torch.from_numpy(mask).to(args.device)
    E = torch.from_numpy(edge).to(args.device)
    lab = torch.from_numpy(label).to(args.device)

    def errs(pred_p, pred_rv):
        # 模型输出是 [N,n,T,3]，真值是 [N,T,n,3]
        pred_p = pred_p.permute(0, 2, 1, 3)
        pred_rv = pred_rv.permute(0, 2, 1, 3)
        # P 里存的已经是"以块最短边为单位"的位移，不需要再除 E
        ep = (pred_p - P).norm(dim=-1)                          # [N,T,n]
        er = quat_angle_deg(pred_rv, RV)
        w = M.float().unsqueeze(1)                               # [N,1,n]
        return ((ep * w).sum(-1) / w.sum(-1).clamp(min=1)), ((er * w).sum(-1) / w.sum(-1).clamp(min=1))

    out = {}
    model, cfg, extra = load_checkpoint(args.ckpt, map_location=args.device)
    model.to(args.device).eval()
    pp, pr = [], []
    with torch.no_grad():
        for s in range(0, N, args.batch):
            sl = slice(s, s + args.batch)
            o = model(S[sl], O[sl], M[sl], n_frames=T)
            pp.append(o['pos'].cpu()); pr.append(o['rot'].cpu())
    ep, er = errs(torch.cat(pp).to(args.device), torch.cat(pr).to(args.device))
    out['Neural ODE（积分到 6 s）'] = (ep, er)

    if args.query_ckpt:
        qm, qcfg, _ = load_checkpoint(args.query_ckpt, map_location=args.device)
        qm.to(args.device).eval()
        qm.cfg.n_future = T
        qm.t_pred = torch.from_numpy((T0_FRAME + 1 + np.arange(T)) / 12.0).float().to(args.device)
        pp, pr = [], []
        with torch.no_grad():
            for s in range(0, N, args.batch):
                sl = slice(s, s + args.batch)
                o = qm(S[sl], O[sl], M[sl])
                pp.append(o['pos'].cpu()); pr.append(o['rot'].cpu())
        ep, er = errs(torch.cat(pp).to(args.device), torch.cat(pr).to(args.device))
        out['查询解码器硬外推（没训练过的时间）'] = (ep, er)

    # persistence：一直不动 → 误差就是真值位移本身的模长
    ep = P.norm(dim=-1) if False else torch.zeros(N, T, device=args.device)
    ep = torch.zeros(N, T, device=args.device)
    w = M.float().unsqueeze(1)
    ep = (P.norm(dim=-1) * w).sum(-1) / w.sum(-1).clamp(min=1)          # [N,T]
    er = (quat_angle_deg(RV, torch.zeros_like(RV)) * w).sum(-1) / w.sum(-1).clamp(min=1)
    out['persistence（冻结在 1.0 s）'] = (ep, er)

    times = (T0_FRAME + 1 + np.arange(T)) / 12.0
    print(f'\n仅倒塌子集（{int((lab == 1).sum())} 例），位置误差（÷块最短边）：')
    hdr = '  '.join(f'{t:5.1f}s' for t in (1.5, 2.0, 3.0, 4.0, 5.0, 6.0))
    print(f'{"方法":34s} {hdr}')
    table = {}
    for name, (a, b) in out.items():
        row = []
        for t in (1.5, 2.0, 3.0, 4.0, 5.0, 6.0):
            i = int(np.argmin(np.abs(times - t)))
            row.append(float(a[lab == 1, i].mean()))
        table[name] = row
        print(f'{name:34s} ' + '  '.join(f'{v:5.2f}' for v in row))

    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    for name, (a, b) in out.items():
        ax.plot(times, a[lab == 1].mean(0).cpu(), label=name)
    ax.axvline(3.0, color='gray', ls=':', lw=1)
    ax.text(3.02, ax.get_ylim()[1] * 0.92, '训练终点 3 s', fontsize=8, color='gray')
    ax.set_xlabel('未来时刻 (s)')
    ax.set_ylabel('位置误差（÷块最短边，仅倒塌）')
    ax.set_title('外推：训练在 1→3 s，预测到 6 s')
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    p = os.path.join(args.out, 'extrapolate_6s.png')
    fig.savefig(p, dpi=140)
    plt.close(fig)
    with open(os.path.join(args.out, 'extrapolate_6s.json'), 'w', encoding='utf-8') as f:
        json.dump(dict(times=times.tolist(), table=table), f, ensure_ascii=False, indent=1)
    print('saved', p)


if __name__ == '__main__':
    main()
