"""查清"仅稳定"那一列为什么不是 0：稳定样本的 GT 残余运动量。

`persistence` 基线预测"零位移"，所以它在稳定集上的误差**就等于 GT 自己的残余运动量**。
如果这个量不是 0，说明"稳定"只是一个**阈值标签**（6 s 内没跨过倒塌判据），
而不是"块完全不动"。本脚本把这件事量化，并给出报告 §4.1 那张表。

用法：
    python stable_floor.py
    python stable_floor.py --cache ../data/cache/v3v4_k13_h24_g.npz --time 3.0
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from block_transformer import quat_angle_deg
from seqdata import load_cache


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache', default='../data/cache/v3v4_k13_h24_g.npz')
    ap.add_argument('--splits', default='../data/cache/splits_v3test.json')
    ap.add_argument('--split', default='test')
    ap.add_argument('--time', type=float, default=3.0, help='看哪个未来时刻（秒）')
    ap.add_argument('--edge-m', type=float, default=0.25,
                    help='只用于把归一化误差折算成毫米，取块最短边约 0.25 m')
    ap.add_argument('--eps', type=float, default=1e-6, help='"完全静止"的判定阈值')
    ap.add_argument('--with-model', default='',
                    help='给一个 run 目录（如 ../runs/bt_k13_mean），顺便查"仅倒塌"列有没有被'
                         '"还没开始倒"的样本稀释')
    args = ap.parse_args()

    d = load_cache(args.cache)
    meta = d['meta']
    with open(args.splits, encoding='utf-8') as f:
        sp = json.load(f)
    id2idx = {s: i for i, s in enumerate(d['sample_id'])}
    idx = np.array([id2idx[s] for s in sp[args.split]], dtype=int)

    # y: [N,H,n,6]，已经是"相对最后观测帧"的 Δp 与 Δr
    y = torch.from_numpy(d['y'][idx]).permute(0, 2, 1, 3).float()
    mask = torch.from_numpy(d['mask'][idx]).bool()
    lab = d['label'][idx]
    times = np.array([(meta['pred_start'] + h) / meta['image_fps']
                      for h in range(y.shape[2])])
    h = int(np.argmin(np.abs(times - args.time)))

    m = mask.unsqueeze(-1).float()
    nb = m.sum(dim=1).clamp(min=1.0)
    dp = (torch.linalg.norm(y[..., :3], dim=-1) * m).sum(1) / nb      # 每样本 |Δp|
    dr = (quat_angle_deg(y[..., 3:], torch.zeros_like(y[..., 3:])) * m).sum(1) / nb

    print(f'{args.split}: {len(idx)} 例（倒塌 {int(lab.sum())}），看 {times[h]:.2f} s'
          f'（第 {h} 个未来帧）')

    for name, sel in (('倒塌', lab == 1), ('稳定', lab == 0)):
        v = dp[sel, h].numpy()
        r = dr[sel, h].numpy()
        print(f'\n== {name} {int(sel.sum())} 例')
        print(f'   GT |Δp| 均值 {v.mean():.6f}  中位 {np.median(v):.6f}  '
              f'最大 {v.max():.4f}')
        print(f'   GT 旋转 均值 {r.mean():.4f}°  中位 {np.median(r):.4f}°  '
              f'最大 {r.max():.3f}°')
        print(f'   |Δp| < {args.eps:g} 的样本：{int((v < args.eps).sum())} 例 '
              f'（{(v < args.eps).mean():.1%}）')

    v = dp[lab == 0, h].numpy()
    zero, tail = v < args.eps, v >= args.eps
    if tail.any():
        print('\n== 稳定集拆解（报告 §4.1 的表）')
        print(f'   完全静止   {int(zero.sum()):3d} 例 ({zero.mean():5.1%})  '
              f'GT 均值 {v[zero].mean():.2e}（≈float32 地板，就是 0）')
        print(f'   残余运动   {int(tail.sum()):3d} 例 ({tail.mean():5.1%})  '
              f'GT 均值 {v[tail].mean():.6f} 中位 {np.median(v[tail]):.6f} '
              f'最大 {v[tail].max():.4f}')
        print(f'   加权 = {tail.mean():.3f} × {v[tail].mean():.6f} = '
              f'{tail.mean() * v[tail].mean():.6f}  '
              f'（= 表里 persistence 在稳定列的误差）')
        print(f'   折算物理尺寸（最短边≈{args.edge_m} m）：残余组平均 '
              f'{v[tail].mean() * args.edge_m * 1000:.2f} mm，'
              f'最大 {v[tail].max() * args.edge_m * 1000:.1f} mm')

    # ---------------- 附加：'仅倒塌'那一列有没有被'3 s 时还没开始倒'的样本稀释
    if args.with_model:
        from block_transformer import load_checkpoint
        model, cfg, _ = load_checkpoint(os.path.join(args.with_model, 'best.pt'))
        model.eval()
        yH = torch.from_numpy(d['y'][idx]).float()                  # [N,H,n,6]
        yn = yH.permute(0, 2, 1, 3).contiguous()                    # [N,n,H,6]
        st = torch.from_numpy(d['static'][idx][..., :cfg.n_static]).float()
        ob = torch.from_numpy(d['obs'][idx]).float()
        with torch.no_grad():
            pos = torch.cat([model(st[s:s + 128], ob[s:s + 128], mask[s:s + 128])['pos']
                             for s in range(0, len(idx), 128)])
        mn = mask.unsqueeze(-1).float()
        mH = mask.unsqueeze(1).float()
        e_model = ((pos - yn[..., :3]).norm(dim=-1) * mn).sum(1) / mn.sum(1).clamp(min=1)
        e_pers = (yH[..., :3].norm(dim=-1) * mH).sum(2) / mH.sum(2).clamp(min=1)
        co = torch.from_numpy(lab == 1)
        moved = (yH[..., :3].norm(dim=-1) > args.eps).flatten(1).any(1)
        print(f'\n== "仅倒塌"列是否被稀释（{os.path.basename(args.with_model)}）')
        for name, sel in (('全部倒塌', co), ('仅真动过的', co & moved),
                          ('仅还没动的', co & ~moved)):
            a = float(e_model[sel][:, h].mean())
            b = float(e_pers[sel][:, h].mean())
            print(f'   {name:8s} n={int(sel.sum()):3d}  模型 {a:.4f}  '
                  f'persistence {b:.4f}  相对 {1 - a / b if b else float("nan"):+.1%}')


if __name__ == '__main__':
    main()
