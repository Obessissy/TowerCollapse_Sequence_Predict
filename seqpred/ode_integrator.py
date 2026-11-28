"""积分器诊断：**只换积分器/子步，不重训**，看误差里有多少来自离散化。

背景（见 `../参考文献_NGFF_NeuralODE_要点.md` §4.B）：我们的 ODE 是 1 个 Euler 步/帧，
$dt=1/12=0.083$ s；NGFF 用 $dt=0.02$ s。而单步自由落体位移 3.4 cm、倒塌中一个块单步可走
0.76 个最短边 —— 与我们要测的指标同量级。所以必须回答：**"ODE 略差"是场本身不好，
还是积分太粗？**

⚠️ 这个实验**不能代替重训**：训练时优化的是"1 步 Euler 的 24 帧输出"，场可能已经把
Euler 的系统偏差吸收进去了。推理期换积分器有两个方向的可能：
  * 变精细后**更好** → 说明场本来就更接近真 ODE，离散化在拖后腿 → 值得重训（Heun/子步）；
  * 变精细后**更差** → 说明场拟合的是"粗积分器的有效动力学" → 重训也没用，别投。
两个方向都是有意义的结论，所以先跑这个几分钟的实验，再决定要不要花 2–4 h 重训。

用法（CPU 即可）：
    python ode_integrator.py --ckpt ../runs/bt_k13_ode2/best.pt \
        --cache ../data/cache/v3v4_k13_h24_g.npz --out ../runs/ode_integrator
"""
import argparse
import itertools
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from block_transformer import load_checkpoint
from eval_model import match_static, metrics, model_predict, to_device
from seqdata import load_cache

CONFIGS = [('euler', 1), ('euler', 2), ('euler', 4), ('euler', 8),
           ('heun', 1), ('heun', 2), ('rk4', 1)]


def run_cfg(model, T, idx, solver, n_sub):
    """临时改 cfg 里的积分器设置（只影响推理）。"""
    model.cfg.ode_rk4 = False          # 让 _ode_step 读 ode_solver
    model.cfg.ode_solver = solver
    model.cfg.ode_substeps = n_sub
    t0 = time.perf_counter()
    pp, pr, _ = model_predict(model, T, idx)
    dt = time.perf_counter() - t0
    ep, er = metrics(pp, pr, T, idx)   # [B,H]
    lab = T['label'][idx].cpu()
    col, stab = lab > 0.5, lab <= 0.5

    def m(x, sel):
        return float(x[sel].mean()) if bool(sel.any()) else None

    return dict(solver=solver, substeps=n_sub,
                dt_s=1.0 / (model.cfg.image_fps * n_sub),
                pos_end_all=float(ep[:, -1].mean()),
                pos_end_collapse=m(ep[:, -1], col),
                pos_end_stable=m(ep[:, -1], stab),
                pos_15s_collapse=m(ep[:, (ep.shape[1] - 1) // 2], col),
                rot_end_collapse=m(er[:, -1], col),
                seconds=round(dt, 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--cache', required=True)
    ap.add_argument('--out', default='')
    ap.add_argument('--split', default='test', choices=('val', 'test'))
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--configs', default='', help='如 "euler:1,heun:1"（默认跑全部）')
    args = ap.parse_args()

    data = load_cache(args.cache)
    T = to_device(data, args.device)
    id2idx = {sid: i for i, sid in enumerate(data['sample_id'])}
    with open(os.path.join(os.path.dirname(os.path.abspath(args.ckpt)),
                           'splits.json'), encoding='utf-8') as f:
        ids = json.load(f)[args.split]
    idx = np.array([id2idx[s] for s in ids], dtype=int)

    model, cfg, extra = load_checkpoint(args.ckpt, map_location=args.device)
    model.to(args.device).eval()
    T = match_static(T, cfg)
    print(f'{os.path.basename(os.path.dirname(args.ckpt))}: 训练时 '
          f'ode_rk4={cfg.ode_rk4} solver={getattr(cfg, "ode_solver", "?")} '
          f'substeps={getattr(cfg, "ode_substeps", "?")}；{len(idx)} 个测试样本')

    cfgs = CONFIGS
    if args.configs:
        cfgs = [(s, int(n)) for s, n in (p.split(':') for p in args.configs.split(','))]

    rows = []
    with torch.no_grad():
        for solver, n_sub in cfgs:
            r = run_cfg(model, T, idx, solver, n_sub)
            rows.append(r)
            print(f'  {solver:5s} × {n_sub:<2d} (dt={r["dt_s"]*1000:5.1f} ms)  '
                  f'仅倒塌 {r["pos_end_collapse"]:.4f}  全体 {r["pos_end_all"]:.4f}  '
                  f'旋转 {r["rot_end_collapse"]:5.2f}°  {r["seconds"]:5.2f}s')

    base = next((r for r in rows if r['solver'] == 'euler' and r['substeps'] == 1), None)
    if base:
        print(f'\n相对基线（euler×1 = {base["pos_end_collapse"]:.4f}）：')
        for r in rows:
            d = 100 * (r['pos_end_collapse'] / base['pos_end_collapse'] - 1)
            print(f'  {r["solver"]:5s} × {r["substeps"]:<2d}  {d:+6.1f}%  '
                  f'（旋转 {r["rot_end_collapse"]:5.2f}°，'
                  f'{"快" if r["seconds"] <= base["seconds"] else "慢"} '
                  f'{r["seconds"] / base["seconds"]:.1f}×）')

    if args.out:
        os.makedirs(args.out, exist_ok=True)
        payload = dict(ckpt=os.path.abspath(args.ckpt), split=args.split,
                       n_test=int(len(idx)), rows=rows,
                       trained=dict(ode_rk4=cfg.ode_rk4,
                                    ode_solver=getattr(cfg, 'ode_solver', None),
                                    ode_substeps=getattr(cfg, 'ode_substeps', None)))
        with open(os.path.join(args.out, 'ode_integrator.json'), 'w', encoding='utf-8') as f:
            json.dump(payload, f, ensure_ascii=False, indent=1)
        print(f'\n写出 {os.path.join(args.out, "ode_integrator.json")}')


if __name__ == '__main__':
    main()
