"""assoc_to_perc.py —— 把「检测 + 跨视角/跨帧重建」的结果写成 perc5 同格式的 perc6.npz。

下游 `eval_perceived.py` 有 `--percip-name`，所以只要在每个样本目录里多写一个
`perc6.npz`，就能用完全相同的口径评估真实感知的端到端代价，不用改任何评估代码。

**这里的 oracle 边界（必须写清楚）**：
  * 检测、跨视角对应、跨帧串号全部来自像素 —— 没有 oracle。
  * 但**块的身份**（哪一行对应 GT 的哪个块）是靠帧 0 位置匈牙利匹配定的。
    任何真实系统也需要一个"首帧给物体编号"的步骤，而且我们的主干是置换等变的，
    所以这不算信息泄漏；只是它确实用到了 GT 的块顺序。
  * **从未被恢复出来的块**（覆盖率缺口）默认用 GT 回填 —— 这是货真价实的 oracle。
    所以同时输出 `--mask-missing` 版本和覆盖率统计，报告里必须分开讲。

用法：
    python assoc_to_perc.py --pred ..\\data\\det_pred_all.npz --out-name perc6 --fill gt
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

import perc_geom as G
import perc_assoc as A

ROOT = Path(__file__).resolve().parent.parent / 'data'


def match_to_gt(blocks, gt_pos0, gt_edge):
    """把恢复出来的块（任意编号）对到 GT 的块序号上：帧 0 块心匈牙利匹配。"""
    from scipy.optimize import linear_sum_assignment
    if not blocks or gt_pos0 is None or len(gt_pos0) == 0:
        return {}
    P = np.stack([b['pos'] for b in blocks])
    Gm = np.asarray(gt_pos0, float)
    D = np.linalg.norm(P[:, None, :] - Gm[None, :, :], axis=-1)
    ri, ci = linear_sum_assignment(D)
    lim = 0.6 * float(np.min(gt_edge))      # 太远的匹配不可信，宁可不认
    return {blocks[r]['gid']: int(c) for r, c in zip(ri, ci) if D[r, c] <= lim}


def build_sample(task):
    sid = task
    perc, rig, res = _W['perc'], _W['rig'], _W['res']
    seg_dir = Path(perc) / 'samples' / sid
    lab = np.load(seg_dir / 'labels.npz')
    gt_pos, gt_rot, gt_edge, gt_ids = lab['pos'], lab['rotvec'], lab['edge'], lab['ids']
    T, N = gt_pos.shape[0], gt_pos.shape[1]

    frames = sorted(f for (s, f) in _W['dets'] if s == sid)
    if not frames:
        return None
    masks_seq = [A.rasterize_frame(_W['dets'].get((sid, f), [[]] * 5), (res, res))
                 for f in frames]
    objs, blocks_seq = A.assoc_sequence(
        masks_seq, rig, res, thr_iou=_W['thr_iou'], min_views=_W['min_views'],
        refine=_W['refine'])

    # 每条 gid 的轨迹；帧号映射回原始的 13 帧索引
    traj = defaultdict(dict)                 # gid -> {frame: (pos, dims, yaw)}
    for f, blocks in zip(frames, blocks_seq):
        for b in blocks:
            traj[b['gid']][f] = (b['pos'], b['dims'], b['yaw'])
    blocks0 = blocks_seq[0] if blocks_seq else []
    m = match_to_gt(blocks0, gt_pos[frames[0]] if frames else None, gt_edge)

    pos = np.full((T, N, 3), np.nan)
    rot = np.full((T, N, 3), np.nan)
    yaw = np.full((T, N), np.nan)
    dims = np.zeros((N, 3))
    hit = np.zeros(N, bool)
    n_missing = 0

    for gid, path in traj.items():
        if gid not in m:
            continue
        j = m[gid]
        hit[j] = True
        dims[j] = np.median(np.stack([v[1] for v in path.values()]), axis=0)
        fs = sorted(path)
        hold = path[fs[0]]                  # 首次出现之前用它自己的第一帧
        for f in range(T):
            if f in path:
                hold = path[f]              # 恢复出来了就用本帧
            p, y = hold[0], hold[2]         # 否则沿用上一帧（滑行）
            pos[f, j], yaw[f, j] = p, y
            rot[f, j, 2] = y
    # 从未恢复出来的块：只有 fill=gt 时才用 GT 回填（这是 oracle，必须标注）
    for j in range(N):
        if not hit[j]:
            n_missing += 1
            if _W['fill'] == 'gt':
                pos[:, j], rot[:, j] = gt_pos[:, j], gt_rot[:, j]
                yaw[:, j] = np.arctan2(gt_rot[:, j, 1], gt_rot[:, j, 0])
            dims[j] = gt_edge[j]

    missing_rows = [f for f in range(T) if not np.all(np.isfinite(pos[f]))]
    np.savez(seg_dir / f'{_W["out_name"]}.npz',
             pos=pos, rotvec=rot.astype(np.float32), yaw=yaw.astype(np.float32),
             dims=dims, ids=gt_ids)
    return dict(sid=sid, n_block=N, n_hit=int(hit.sum()), n_missing=n_missing,
                n_bad_frame=len(missing_rows))


_W = {}


def _init(pred, perc, conf, opts):
    _W['rig'] = G.load_rig(perc)
    _W['res'] = int(_W['rig']['res'])
    _W['dets'] = A.load_dets(pred, conf)
    _W['perc'] = perc
    _W.update(opts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pred', default=str(ROOT / 'det_pred_all.npz'))
    ap.add_argument('--perc', default=str(ROOT / 'perc5_v3'))
    ap.add_argument('--conf', type=float, default=0.45)
    ap.add_argument('--thr-iou', type=float, default=0.45)
    ap.add_argument('--min-views', type=int, default=2)
    ap.add_argument('--out-name', default='perc6')
    ap.add_argument('--fill', default='gt', choices=['gt', 'nan'],
                    help='从未恢复的块：gt=用 GT 回填（含 oracle，需标注）｜nan=留空')
    ap.add_argument('--workers', type=int, default=48)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--json-out', default=str(ROOT.parent / 'runs' / 'assoc_to_perc.json'))
    a = ap.parse_args()

    perc = str(Path(a.perc))
    rig = G.load_rig(perc)
    dets = A.load_dets(a.pred, a.conf)
    sids = sorted({s for (s, f) in dets})
    if a.limit:
        sids = sids[:a.limit]
    opts = dict(thr_iou=a.thr_iou, min_views=a.min_views, refine=True,
                fill=a.fill, out_name=a.out_name)
    print(f'[perc6] {len(sids)} 样本，fill={a.fill}，workers={a.workers}')

    import multiprocessing as mp
    ctx = mp.get_context('spawn')
    res = []
    with ctx.Pool(a.workers, initializer=_init,
                  initargs=(a.pred, perc, a.conf, opts)) as pool:
        for i, r in enumerate(pool.imap_unordered(build_sample, sids, chunksize=1)):
            if r:
                res.append(r)
            if (i + 1) % 25 == 0:
                print(f'  {i + 1}/{len(sids)}', flush=True)

    n_blk = sum(r['n_block'] for r in res)
    n_hit = sum(r['n_hit'] for r in res)
    n_bad = sum(r['n_bad_frame'] for r in res)
    print(f'\n[perc6] {len(res)} 个样本，块 {n_blk}，恢复出定位 {n_hit} '
          f'({n_hit / max(n_blk, 1) * 100:.1f}%)，从未恢复 {n_blk - n_hit}，'
          f'含空行的帧 {n_bad}')
    out = Path(a.json_out)
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(dict(n_sample=len(res), n_block=n_blk, n_hit=n_hit,
                   hit_rate=n_hit / max(n_blk, 1),
                   n_missing=n_blk - n_hit, n_bad_frame=n_bad,
                   fill=a.fill, conf=a.conf, thr_iou=a.thr_iou), open(out, 'w'), indent=2)
    print(f'[perc6] 写入 {out}')


if __name__ == '__main__':
    main()
