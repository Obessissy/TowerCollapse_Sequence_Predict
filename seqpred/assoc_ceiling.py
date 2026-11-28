"""量「每个 GT 块在几个视角里被检出」的分布 —— 决定关联覆盖率的天花板。

`perc_assoc` 要求至少 2 个视角同时支持才能三角化出一个块。所以：
  * 天花板(≥2 视角) = 这个算法在当前检测下**可能**达到的覆盖率上限；
  * 实际覆盖率与天花板之差 = 纯算法损失（还能改进的部分）；
  * 1 - 天花板 = 检测/遮挡造成的不可恢复部分（要改进得靠别的办法，比如单视角+堆叠先验）。
把这两块分开，才知道力气该往哪使。
"""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

import perc_assoc as A

ROOT = Path(__file__).resolve().parent.parent / 'data'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pred', default=str(ROOT / 'det_pred.npz'))
    ap.add_argument('--perc', default=str(ROOT / 'perc5_v3'))
    ap.add_argument('--conf', type=float, default=0.45)
    ap.add_argument('--frames', default='0')
    ap.add_argument('--thr', type=float, default=0.5)
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()

    dets = A.load_dets(a.pred, a.conf)
    frames = {int(x) for x in a.frames.split(',')}
    keys = sorted(k for k in dets if k[1] in frames)
    if a.limit:
        keys = keys[:a.limit]

    hist = Counter()
    per_frame = defaultdict(list)
    for (sid, fr) in keys:
        gt = np.load(Path(a.perc) / 'samples' / sid / 'seg.npz')['obj'][fr]
        masks = A.rasterize_frame(dets[(sid, fr)], gt.shape[1:])
        n_gt = int(gt.max())
        for j in range(1, n_gt + 1):
            hit = 0
            for v in range(gt.shape[0]):
                g = (gt[v] == j).astype(np.uint8)
                if g.sum() == 0:
                    continue
                best = 0.0
                for m in masks[v]:
                    best = max(best, A._iou_small(m, g, 1))
                if best >= a.thr:
                    hit += 1
            hist[hit] += 1
            per_frame[(sid, fr)].append(hit)

    n = sum(hist.values())
    if n == 0:
        raise SystemExit('没有块')
    print(f'\n[ceiling] {len(keys)} 帧，GT 块 {n} 个，检出 IoU 门槛 {a.thr}')
    print(f'{"视角数":<8}{"块数":>8}{"占比":>10}')
    for k in range(6):
        print(f'{k:<8}{hist[k]:>8}{hist[k] / n * 100:>9.1f}%')
    ge2 = sum(v for k, v in hist.items() if k >= 2)
    ge1 = sum(v for k, v in hist.items() if k >= 1)
    print(f'\n检出 ≥1 视角: {ge1 / n * 100:5.1f}%   （检测器的块级覆盖率）')
    print(f'检出 ≥2 视角: {ge2 / n * 100:5.1f}%   **<-- 当前关联算法能覆盖的天花板**')
    print(f'只被检出 1 视角: {hist[1] / n * 100:5.1f}%  （三角化不了，必须靠单视角+堆叠先验）')
    print(f'完全没检出: {hist[0] / n * 100:5.1f}%')


if __name__ == '__main__':
    main()
