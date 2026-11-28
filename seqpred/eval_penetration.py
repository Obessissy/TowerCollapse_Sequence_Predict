"""eval_penetration.py —— 物理合理性：预测出来的塔有没有"穿模"。

为什么值得单独做一个指标：只看位移误差（0.1517）说不出"预测是不是物理上可能"。
互穿率直接回答这个问题，而且它**正好可以和 WAN 这类生成模型对比**——
把"专用学习动力学"和"生成式视频模型"放到同一张表上，比只报误差有说服力得多。

定义（保守，宁可少报也不夸大）：
  * 每块用 `spec` 里的 `dimensions_m` + 预测的旋转向量构造有向长方体，再取它的**轴对齐包围盒**；
  * 对每一对块 (i<j)，算三个方向的重叠长度 (dx,dy,dz) 各自截到 ≥0；
  * `深度` = min(dx,dy,dz) / 最短边  —— 两个盒子在**所有**方向上都有重叠，才算真穿进去；
  * 记 `pen_frac` = 深度 > 0.1 的块对占比，`pen_max` = 最大的那个深度。
包围盒会**高估**重叠（比有向盒宽松），所以这个指标如果都很低，结论就更硬。

对照三条线：GT（物理真值）、模型预测、持久性（未来一律不动）。
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np

import perc_geom as G

ROOT = Path(__file__).resolve().parent.parent


def aabb(corners):
    """[8,3] 角点 -> (lo[3], hi[3])"""
    return corners.min(axis=0), corners.max(axis=0)


def penetration(pos, rotvec, dims, tol=0.1):
    """pos [n,3], rotvec [n,3], dims [n,3] -> (pen_frac, pen_max_depth_ratio)"""
    n = pos.shape[0]
    if n < 2:
        return 0.0, 0.0
    lo = np.empty((n, 3))
    hi = np.empty((n, 3))
    for i in range(n):
        c = G.box_corners_rot(pos[i], dims[i], rotvec[i])
        lo[i], hi[i] = aabb(c)
    edge = float(np.min(dims))
    frac, depth = 0, 0.0
    for i in range(n):
        for j in range(i + 1, n):
            ov = np.minimum(hi[i], hi[j]) - np.maximum(lo[i], lo[j])
            if (ov <= 0).any():
                continue
            # 按**这一对**里较薄的那块归一化。用全塔最短边会失真：
            # 实测块尺寸差一倍（0.136 vs 0.265），大块之间的深度会被算成 >1。
            e_ij = max(float(min(dims[i].min(), dims[j].min())), 1e-9)
            d = float(ov.min()) / e_ij
            depth = max(depth, d)
            if d > tol:
                frac += 1
    return frac / (n * (n - 1) / 2), depth


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default=str(ROOT / 'runs' / 'p7emp_s0' / 'best.pt'))
    ap.add_argument('--root', default=str(ROOT / 'data' / 'v3_scale3'))
    ap.add_argument('--splits', default=str(ROOT / 'data' / 'cache' / 'splits_v3test.json'))
    ap.add_argument('--split', default='test')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--json-out', default=str(ROOT / 'runs' / 'eval_penetration.json'))
    a = ap.parse_args()

    from infer_api import Predictor
    from seqdata import FRAMES_PER_IMAGE

    with open(a.splits, encoding='utf-8') as f:
        sp = json.load(f)
    sids = [str(s) for s in (sp[a.split] if isinstance(sp, dict) else sp)]
    if a.limit:
        sids = sids[:a.limit]
    p = Predictor(a.ckpt)
    print(f'[pen] {len(sids)} 个样本，ckpt={Path(a.ckpt).name}')

    rows = []
    for k, sid in enumerate(sids):
        folder = os.path.join(a.root, 'samples', sid)
        if not os.path.isfile(os.path.join(folder, 'spec.json')):
            continue
        with open(os.path.join(folder, 'spec.json'), encoding='utf-8') as f:
            spec = json.load(f)
        qpos = np.load(os.path.join(folder, 'trajectory.npz'))['qpos_primary']
        n = len(spec['blocks'])
        dims = np.array([b['dimensions_m'] for b in spec['blocks']], float)
        try:
            out = p.predict(spec, qpos)
        except Exception as ex:
            print(f'  [skip] {sid}: {ex}')
            continue

        q = np.asarray(qpos, float)[::FRAMES_PER_IMAGE]
        last = q[12].reshape(n, 7)[:, :3]
        H = out['pos'].shape[0]
        for h in range(H):
            f = 13 + h
            if f >= q.shape[0]:
                break
            gp = q[f].reshape(n, 7)[:, :3]
            # GT 的旋转向量由四元数换算
            gr = np.array([G.mat_to_rotvec(G.quat_to_mat(q[f].reshape(n, 7)[i, 3:7]))
                           for i in range(n)])
            r_gt = penetration(gp, gr, dims)
            r_pd = penetration(out['pos'][h], out['rotvec'][h], dims)
            r_ps = penetration(last, np.zeros((n, 3)), dims)
            # 持久性：位置不动、朝向取最后观测帧
            r_ps = penetration(last, gr * 0.0, dims)
            rows.append((h, r_gt[0], r_pd[0], r_ps[0], r_gt[1], r_pd[1]))
        if (k + 1) % 50 == 0:
            print(f'  {k + 1}/{len(sids)}', flush=True)

    if not rows:
        raise SystemExit('没有可用样本')
    R = np.asarray(rows, float)
    print(f'\n[pen] {len(R)} 个 (样本,帧) 单位，真值 GT 作参照（包围盒会高估重叠）')
    print(f'{"未来帧":>6}{"GT 穿透对占比":>16}{"预测":>10}{"持久性":>10}{"GT最大深度":>13}{"预测最大深度":>14}')
    for h in [0, 5, 11, 17, 23]:
        m = R[:, 0] == h
        if not m.any():
            continue
        print(f'{h:>6}{R[m, 1].mean():>16.4f}{R[m, 2].mean():>10.4f}'
              f'{R[m, 3].mean():>10.4f}{R[m, 4].max():>13.4f}{R[m, 5].max():>14.4f}')
    print(f'\n全时程平均：GT {R[:, 1].mean():.4f}  预测 {R[:, 2].mean():.4f}  '
          f'持久性 {R[:, 3].mean():.4f}')
    print(f'最大穿透深度：GT {R[:, 4].max():.4f}  预测 {R[:, 5].max():.4f}（单位：最短边）')

    out_path = Path(a.json_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    json.dump(dict(ckpt=a.ckpt, n_unit=int(len(R)),
                   frac_gt=float(R[:, 1].mean()), frac_pred=float(R[:, 2].mean()),
                   frac_pers=float(R[:, 3].mean()),
                   depth_gt=float(R[:, 4].max()), depth_pred=float(R[:, 5].max()),
                   per_frame={int(h): dict(
                       frac_gt=float(R[R[:, 0] == h, 1].mean()),
                       frac_pred=float(R[R[:, 0] == h, 2].mean()))
                       for h in sorted(set(R[:, 0].astype(int)))}),
              open(out_path, 'w'), indent=2)
    print(f'[pen] 写入 {out_path}')


if __name__ == '__main__':
    main()
