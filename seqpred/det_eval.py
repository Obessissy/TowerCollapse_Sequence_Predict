"""本地评估 YOLOv8-seg 的检测质量：把 det_pred.npz 的多边形对 GT 实例图算 IoU。

三类指标分开报，因为它们的含义完全不同：
  1. **并集 IoU**：前景分割好不好（不关心分不分得开个体）
  2. **实例 IoU**（匈牙利匹配后）：个体分得开不开
  3. **块数一致率 / 漏检率**：检测器能不能数对块数

后两者才是 perceive_solve 真正吃的东西——几何拟合按"一个实例一条轮廓"喂进去。
"""
import argparse
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent / 'data'


def raster(poly, shape):
    """多边形 -> 0/1 掩模。poly 为 float 像素坐标，超出画面会被裁掉。"""
    m = np.zeros(shape, np.uint8)
    if poly is None or len(poly) < 3:
        return m
    cv2.fillPoly(m, [np.round(poly).astype(np.int32)], 1)
    return m


def iou_mat(preds, gts):
    """[P,G] IoU 矩阵。preds/gts 都是 0/1 掩模列表。"""
    P, G = len(preds), len(gts)
    out = np.zeros((P, G), np.float32)
    for i, p in enumerate(preds):
        for j, g in enumerate(gts):
            inter = np.logical_and(p, g).sum()
            if inter == 0:
                continue
            union = np.logical_or(p, g).sum()
            out[i, j] = inter / max(union, 1)
    return out


def greedy_match(M, thr):
    """贪心一对一匹配（IoU 降序），返回 (匹配对列表, 未匹配 pred, 未匹配 gt)。

    数据集里块数 <= 10，贪心和匈牙利的结果差异可以忽略，但前者简单确定。
    """
    used_p, used_g, pairs = set(), set(), []
    if M.size:
        for idx in np.argsort(-M, axis=None):
            i, j = np.unravel_index(idx, M.shape)
            if M[i, j] < thr or i in used_p or j in used_g:
                continue
            used_p.add(i); used_g.add(j); pairs.append((i, j, float(M[i, j])))
    up = [i for i in range(M.shape[0]) if i not in used_p] if M.size else []
    ug = [j for j in range(M.shape[1]) if j not in used_g] if M.size else []
    return pairs, up, ug


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pred', default=str(ROOT / 'det_pred.npz'))
    ap.add_argument('--seg-dir', default=str(ROOT / 'perc5_v3' / 'samples'))
    ap.add_argument('--thr', type=float, default=0.5, help='算「检出」的 IoU 门槛')
    ap.add_argument('--conf', type=float, default=0.25, help='只保留高于此置信度的检测')
    ap.add_argument('--json-out', default=str(ROOT.parent / 'runs' / 'det_eval.json'))
    a = ap.parse_args()

    z = np.load(a.pred, allow_pickle=True)
    sid = z['sid']; frame = z['frame']; view = z['view']; poly = z['poly']; conf = z['conf']
    print(f'[eval] 检测实例 {len(poly)} 个，样本 {len(set(sid.tolist()))} 个，conf>={a.conf}')

    # 按 (sid, frame, view) 分组（先按 conf 过滤）
    buckets = defaultdict(list)
    for s, f, v, p, c in zip(sid, frame, view, poly, conf):
        if c >= a.conf:
            buckets[(str(s), int(f), int(v))].append(p)

    seg_dir = Path(a.seg_dir)
    # 只评估「预测里真的出现过的帧」，否则没跑过的帧会被当成 0 分，把中位数拉到 0
    frames_seen = sorted(set(int(f) for f in frame))
    print(f'[eval] 预测覆盖的帧号 {frames_seen}')
    rows = []
    for s in sorted(set(str(x) for x in sid)):
        fz = seg_dir / s / 'seg.npz'
        if not fz.exists():
            continue
        obj = np.load(fz)['obj']                     # [T,5,320,320] int16
        T, V, H, W = obj.shape
        for f in frames_seen:
            if f >= T:
                continue
            for v in range(V):
                gt_inst = obj[f, v]
                n_g = int(gt_inst.max())
                if n_g == 0:
                    continue
                gts = [(gt_inst == b).astype(np.uint8) for b in range(1, n_g + 1)]
                preds = [raster(p, (H, W)) for p in buckets.get((s, f, v), [])]

                # ① 并集 IoU（前景）
                gm = (gt_inst > 0).astype(np.uint8)
                pm = np.zeros((H, W), np.uint8)
                for p in preds:
                    pm |= p
                uni = np.logical_or(gm, pm).sum()
                iou_union = np.logical_and(gm, pm).sum() / max(uni, 1)

                # ② 实例 IoU
                M = iou_mat(preds, gts)
                pairs, up, ug = greedy_match(M, a.thr)

                # ③ 质心误差：比 IoU 更能预测下游位置误差（几何拟合吃的是轮廓位置）
                cen_err = []
                for i, j, _ in pairs:
                    ys, xs = np.nonzero(preds[i])
                    yg, xg = np.nonzero(gts[j])
                    if len(xs) == 0 or len(xg) == 0:
                        continue
                    cen_err.append(float(np.hypot(xs.mean() - xg.mean(),
                                                  ys.mean() - yg.mean())))

                rows.append(dict(
                    sid=s, frame=f, view=v, n_gt=n_g, n_pred=len(preds),
                    iou_union=float(iou_union),
                    matched=len(pairs), missed=len(ug), fp=len(up),
                    iou_matched=float(np.mean([m for _, _, m in pairs])) if pairs else 0.0,
                    cen_err=float(np.mean(cen_err)) if cen_err else np.nan,
                    gt_hit=[j for _, j, _ in pairs],   # GT 块号（跨视角一致）
                ))

    n = len(rows)
    if n == 0:
        raise SystemExit('没有可比对的帧/视角，检查 --pred 与 --seg-dir 是否对应')

    iou_u = np.array([r['iou_union'] for r in rows])
    iou_m = np.array([r['iou_matched'] for r in rows])
    miss = np.array([r['missed'] for r in rows])
    fp = np.array([r['fp'] for r in rows])
    ngt = np.array([r['n_gt'] for r in rows])
    cnt_ok = np.array([abs(r['n_pred'] - r['n_gt']) == 0 for r in rows])

    print(f'\n[eval] {n} 个 (样本,帧,视角) 组合，GT 实例合计 {ngt.sum()}')
    print(f'{"并集 IoU(前景)":<22}{iou_u.mean():.4f}   中位 {np.median(iou_u):.4f}')
    print(f'{"实例 IoU(匹配后)":<22}{iou_m.mean():.4f}   中位 {np.median(iou_m):.4f}')
    print(f'{"块数完全一致率":<22}{cnt_ok.mean() * 100:.1f}%')
    print(f'{"漏检率(实例级)":<22}{miss.sum() / ngt.sum() * 100:.1f}%   '
          f'(每视角平均漏 {miss.mean():.2f} 个)')
    print(f'{"误检率(实例级)":<22}{fp.sum() / ngt.sum() * 100:.1f}%   '
          f'(每视角平均误 {fp.mean():.2f} 个)')
    ce = np.array([r['cen_err'] for r in rows])
    ce = ce[~np.isnan(ce)]
    if len(ce):
        print(f'{"质心误差(px)":<22}均值 {ce.mean():.2f}   中位 {np.median(ce):.2f}   '
              f'p90 {np.percentile(ce, 90):.2f}')

    # ④ 跨视角块级覆盖率：一个块只要在 5 个视角里被检出一次就算「看见」。
    #    这才是管线真正吃到的数——被遮挡的块在别的视角可见，逐视角漏检率会高估损失。
    cov = defaultdict(set)
    for r in rows:
        cov[(r['sid'], r['frame'])].update(r['gt_hit'])
    n_block = sum(max(r['n_gt'] for r in rows
                      if r['sid'] == s and r['frame'] == f)
                  for (s, f) in cov)
    n_seen = sum(len(v) for v in cov.values())
    print(f'{"块级覆盖率(5视角)":<22}{n_seen / max(n_block, 1) * 100:.1f}%   '
          f'({n_seen}/{n_block} 个块至少被一个视角检出)')

    out = Path(a.json_out)
    out.parent.mkdir(parents=True, exist_ok=True)
    import json
    json.dump(dict(
        n_combo=n, mean_iou_union=float(iou_u.mean()), median_iou_union=float(np.median(iou_u)),
        mean_iou_matched=float(iou_m.mean()), median_iou_matched=float(np.median(iou_m)),
        count_match=float(cnt_ok.mean()),
        miss_rate=float(miss.sum() / ngt.sum()), fp_rate=float(fp.sum() / ngt.sum()),
        cen_err_mean=float(ce.mean()) if len(ce) else None,
        cen_err_median=float(np.median(ce)) if len(ce) else None,
        thr=a.thr, conf=a.conf,
    ), open(out, 'w'), indent=2)
    print(f'[eval] 写入 {out}')


if __name__ == '__main__':
    main()
