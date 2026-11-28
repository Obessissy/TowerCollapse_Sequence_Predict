"""perc7_diag.py —— 逐帧量 perc7 的位置/朝向误差，判断「盒子模型只有 yaw」是否还在拖后腿。

背景：几何拟合（`perceive_solve.fit_block`）只有 yaw 一个转动自由度，而倒塌时块会倾斜。
但 perc7 的位置是**三角化长方体中心的投影**（与倾斜无关）、朝向来自四元数头（完整 3D），
所以理论上倾斜可能已经不咬了。这个脚本就是不猜、直接量：

  * 逐帧（0..12）的位置误差 / 最短边、朝向测地误差；
  * 若误差随帧号明显增长 → 倾斜仍在咬，值得上 6 自由度拟合；
  * 若不增长 → 倾斜已经不是瓶颈，力气该花在别处（覆盖率 / 长时程）。

用法：
    python perc7_diag.py --perc ..\\data\\perc5_v3 --data ..\\data\\v3_scale3 --perc-name perc7.npz
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent / 'data'


def rot_angle_deg(rv_a, rv_b):
    """两个旋转向量之间的测地夹角（度）。"""
    from scipy.spatial.transform import Rotation as R
    Ra, Rb = R.from_rotvec(rv_a), R.from_rotvec(rv_b)
    return np.degrees((Ra.inv() * Rb).magnitude())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--perc', default=str(ROOT / 'perc5_v3'))
    ap.add_argument('--data', default=str(ROOT / 'v3_scale3'))
    ap.add_argument('--perc-name', default='perc7.npz')
    ap.add_argument('--splits', default=str(ROOT / 'cache' / 'splits_v3test.json'))
    ap.add_argument('--split', default='test')
    ap.add_argument('--json-out', default=str(ROOT.parent / 'runs' / 'perc7_diag.json'))
    a = ap.parse_args()

    with open(a.splits, encoding='utf-8') as f:
        sp = json.load(f)
    sids = sp[a.split] if isinstance(sp, dict) else sp
    print(f'[diag] {len(sids)} 个样本，读 {a.perc_name}')

    pos_pf, rot_pf, cnt = [], [], []
    T = None
    for sid in sids:
        d = Path(a.perc) / 'samples' / sid
        fz = d / a.perc_name
        if not fz.exists():
            continue
        with np.load(fz) as z:
            pos, rot = z['pos'], z['rotvec']
        with np.load(d / 'labels.npz') as z:
            gp, gr, edge = z['pos'], z['rotvec'], z['edge']
        T = gp.shape[0]
        e = float(np.min(edge))
        pe = np.linalg.norm(pos - gp, axis=-1) / e          # [T, N]
        re = np.array([[rot_angle_deg(rot[t, k], gr[t, k]) for k in range(gr.shape[1])]
                       for t in range(T)])
        pos_pf.append(pe)
        rot_pf.append(re)

    if not pos_pf:
        raise SystemExit('没有可比对的样本')
    P = np.concatenate(pos_pf, axis=1)      # [T, 总块数]
    R = np.concatenate(rot_pf, axis=1)

    print(f'\n帧号  位置误差中位  位置p90   朝向中位(°)  朝向p90(°)')
    for t in range(T):
        p, r = P[t], R[t]
        print(f'{t:>3}   {np.median(p):>10.4f}  {np.percentile(p, 90):>8.4f}'
              f'   {np.median(r):>10.2f}  {np.percentile(r, 90):>9.2f}')
    print(f'\n帧 0 → 帧 {T - 1} 的位置误差中位变化: '
          f'{np.median(P[0]):.4f} → {np.median(P[-1]):.4f} '
          f'({np.median(P[-1]) / max(np.median(P[0]), 1e-9):.2f}×)')
    print(f'帧 0 → 帧 {T - 1} 的朝向误差中位变化: '
          f'{np.median(R[0]):.2f}° → {np.median(R[-1]):.2f}°')

    out = Path(a.json_out)
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(dict(perc_name=a.perc_name, n_sample=len(pos_pf),
                   pos_median=[float(np.median(P[t])) for t in range(T)],
                   pos_p90=[float(np.percentile(P[t], 90)) for t in range(T)],
                   rot_median=[float(np.median(R[t])) for t in range(T)],
                   rot_p90=[float(np.percentile(R[t], 90)) for t in range(T)],
                   ), open(out, 'w'), indent=2)
    print(f'[diag] 写入 {out}')


if __name__ == '__main__':
    main()
