"""assoc_perc7.py —— 在**检测掩模**上跑外观头，产出 perc7.npz（位置 + 三维朝向）。

动机（§7.13.7 的消融）：真实检测的端到端代价 0.2700（GT 0.1183），而 `--gt-obs`
一换回 GT 观测轨迹就掉到 0.1277，说明代价几乎全在观测轨迹（位移/速度/角速度）上。
平滑无效 → 不是高频噪声，是**逐帧独立拟合的系统性偏差**。

现成的解药是 §7.11d 的外观头：它在 oracle 掩模下把位置误差从 0.119 压到 0.0227（5 倍）、
朝向 p90 从 75.8° 压到 8.5°。这里只是把 crop 的掩模从 GT 换成**检测重建的掩模**。

与 `perc_head.py apply` 的唯一区别：
  * `obj` 的来源是 `perc_assoc.assoc_sequence`（跨视角对应 + 跨帧串号），不是 MuJoCo 实例 ID。
  * `dims` 用几何路线的感知值（消融显示尺寸误差对结果无影响，所以不重训）。
  * 输出按 GT 的块序号排列（帧 0 位置匈牙利匹配），与 perc5 同格式，评估代码零改动。

`--match center` 时掩模匹配改用"投影中心的像素距离"（见 `perc_assoc._match_masks`），
这是为了修 §7.13.10 量到的「后期朝向 p90 爆到 117°」——那是倾斜导致轮廓匹配挑错掩模。

oracle 边界同 `assoc_to_perc.py`：从未恢复出来的块用 GT 回填（会报数）。
"""
import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

import perc_geom as G
import perc_assoc as A
import perc_head as H
from assoc_to_perc import match_to_gt

ROOT = Path(__file__).resolve().parent.parent / 'data'


def build_sample(sid):
    import torch

    perc, rig, res = _W['perc'], _W['rig'], _W['res']
    sd = Path(perc) / 'samples' / sid
    lab = np.load(sd / 'labels.npz')
    gt_pos, gt_rot, gt_edge, gt_ids = lab['pos'], lab['rotvec'], lab['edge'], lab['ids']
    T, N = gt_pos.shape[0], gt_pos.shape[1]

    frames = sorted(f for (s, f) in _W['dets'] if s == sid)
    if not frames:
        return None
    masks_seq = [A.rasterize_frame(_W['dets'].get((sid, f), [[]] * 5), (res, res))
                 for f in frames]
    objs, blocks_seq = A.assoc_sequence(
        masks_seq, rig, res, thr_iou=_W['thr_iou'], min_views=_W['min_views'],
        refine=True, match=_W['match'], thr_center=_W['thr_center'],
        track_only=_W['track_only'])

    # 参与外观推理的块：在**第一帧**里被恢复出来的那些（身份由帧 0 定）
    blocks0 = blocks_seq[0] if blocks_seq else []
    m = match_to_gt(blocks0, gt_pos[frames[0]], gt_edge)
    gids = list(m)                              # 保序
    n_used = len(gids)
    if n_used == 0:
        return None

    with np.load(sd / 'views.npz') as z:
        img = z['img']

    # 几何路线的感知值与尺寸（uv 三角化不足 2 视角时回退，尺寸直接沿用感知值）
    gpos, gdims = {}, defaultdict(list)
    for ti, blocks in enumerate(blocks_seq):
        for b in blocks:
            gpos[(ti, b['gid'])] = b['pos']
            gdims[b['gid']].append(b['dims'])

    # ---- 裁 crop（掩模来自检测重建的 obj）
    V = len(masks_seq[0])
    E = len(frames) * n_used
    C = np.zeros((E, V, 4, H.CROP, H.CROP), np.float32)
    M = np.zeros((E, V * 5), np.float32)
    for ti, f in enumerate(frames):
        for k, gid in enumerate(gids):
            e = ti * n_used + k
            for v in range(V):
                c, mm = H.crop_block(img[f, v], objs[ti][v] == gid)
                C[e, v] = c
                M[e, v * 5:(v + 1) * 5] = mm

    rv = np.zeros((E, 3), np.float32)
    uv = np.zeros((E, V, 2), np.float32)
    dev = _W['device']
    with torch.no_grad():
        for j in range(0, E, 1024):
            qp, up = _W['net'](torch.from_numpy(C[j:j + 1024]).to(dev),
                               torch.from_numpy(M[j:j + 1024]).to(dev))
            qp = qp.cpu().numpy()
            uv[j:j + 1024] = up.cpu().numpy()
            for e in range(len(qp)):
                rv[j + e] = G.mat_to_rotvec(G.quat_to_mat(qp[e]))
    rv = rv.reshape(len(frames), n_used, 3)
    uv = uv.reshape(len(frames), n_used, V, 2)

    # ---- 位置：三角化「长方体中心的投影」，替代被遮挡带偏的掩模质心
    from perceive_solve import ray_of_pixel, triangulate
    pos = np.zeros((len(frames), n_used, 3), np.float32)
    for ti in range(len(frames)):
        for k in range(n_used):
            e = ti * n_used + k
            o, d = [], []
            for v in range(V):
                if M[e, v * 5 + 4] * res * res < H.MIN_AREA:
                    continue
                u, vv = uv[ti, k, v] * res
                d.append(ray_of_pixel(u, vv, rig, v))
                o.append(rig['pos'][v])
            pos[ti, k] = (triangulate(o, d) if len(o) >= 2
                          else gpos.get((ti, gids[k]), gt_pos[frames[ti], m[gids[k]]]))

    # ---- 按 GT 块序号排列
    P = np.full((T, N, 3), np.nan)
    R = np.full((T, N, 3), np.nan)
    dims = np.zeros((N, 3))
    hit = np.zeros(N, bool)
    for k, gid in enumerate(gids):
        j = m[gid]
        hit[j] = True
        dims[j] = (np.median(np.stack(gdims[gid]), axis=0) if gdims[gid] else gt_edge[j])
        for ti, f in enumerate(frames):
            P[f, j], R[f, j] = pos[ti, k], rv[ti, k]
    n_missing = 0
    for j in range(N):
        if not hit[j]:
            n_missing += 1
            P[:, j], R[:, j] = gt_pos[:, j], gt_rot[:, j]
            dims[j] = gt_edge[j]
    # 恢复出来但某些帧缺的：沿时间滑行补齐（不留 NaN）
    for j in range(N):
        ok = np.isfinite(P[:, j, 0])
        if ok.all() or not ok.any():
            continue
        idx = np.where(ok)[0]
        for f in range(T):
            if not ok[f]:
                src = idx[np.argmin(np.abs(idx - f))]
                P[f, j], R[f, j] = P[src, j], R[src, j]

    yaw = np.arctan2(R[..., 1], R[..., 0]).astype(np.float32)
    np.savez_compressed(sd / f'{_W["out_name"]}.npz', pos=P, rotvec=R.astype(np.float32),
                        yaw=yaw, dims=dims, ids=gt_ids)
    return dict(sid=sid, n_block=N, n_hit=int(hit.sum()), n_missing=n_missing)


_W = {}


def _init(pred, perc, conf, ckpt, opts):
    import torch
    import torch.nn as nn
    _W['rig'] = G.load_rig(perc)
    _W['res'] = int(_W['rig']['res'])
    _W['dets'] = A.load_dets(pred, conf)
    _W['perc'] = perc
    _W['device'] = 'cuda' if torch.cuda.is_available() else 'cpu'
    blob = torch.load(ckpt, map_location=_W['device'])
    net = H.build_model(torch, nn, blob.get('dim', 96)).to(_W['device'])
    net.load_state_dict(blob['state_dict'])
    net.eval()
    _W['net'] = net
    _W.update(opts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pred', default=str(ROOT / 'det_pred_all.npz'))
    ap.add_argument('--perc', default=str(ROOT / 'perc5_v3'))
    ap.add_argument('--ckpt', default=str(ROOT.parent / 'runs' / 'perc_head_uv.pt'))
    ap.add_argument('--conf', type=float, default=0.45)
    ap.add_argument('--thr-iou', type=float, default=0.45)
    ap.add_argument('--min-views', type=int, default=2)
    ap.add_argument('--out-name', default='perc7')
    ap.add_argument('--match', default='iou', choices=('iou', 'center'),
                    help='掩模匹配判据：iou=整体轮廓｜center=投影中心像素距离')
    ap.add_argument('--thr-center', type=float, default=1.2)
    ap.add_argument('--track-only', action='store_true',
                    help='帧 0 定身份后禁止重新关联，只做纯跟踪（见 §7.13.11）')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--json-out', default=str(ROOT.parent / 'runs' / 'perc7_build.json'))
    a = ap.parse_args()

    perc = str(Path(a.perc))
    dets = A.load_dets(a.pred, a.conf)
    sids = sorted({s for (s, f) in dets})
    if a.limit:
        sids = sids[:a.limit]
    opts = dict(thr_iou=a.thr_iou, min_views=a.min_views, out_name=a.out_name,
                match=a.match, thr_center=a.thr_center, track_only=a.track_only)
    print(f'[perc7] {len(sids)} 样本，match={a.match}，track_only={a.track_only}，'
          f'ckpt={a.ckpt}，workers={a.workers}')

    import multiprocessing as mp
    ctx = mp.get_context('spawn')
    res, t0 = [], time.perf_counter()
    with ctx.Pool(a.workers, initializer=_init,
                  initargs=(a.pred, perc, a.conf, a.ckpt, opts)) as pool:
        for i, r in enumerate(pool.imap_unordered(build_sample, sids, chunksize=1)):
            if r:
                res.append(r)
            if (i + 1) % 25 == 0:
                el = time.perf_counter() - t0
                print(f'  {i + 1}/{len(sids)} {el:.0f}s', flush=True)

    n_blk = sum(r['n_block'] for r in res)
    n_hit = sum(r['n_hit'] for r in res)
    print(f'\n[{a.out_name}] {len(res)} 样本，块 {n_blk}，外观头处理 {n_hit} '
          f'({n_hit / max(n_blk, 1) * 100:.1f}%)，GT 回填 {n_blk - n_hit}')
    out = Path(a.json_out)
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(dict(n_sample=len(res), n_block=n_blk, n_hit=n_hit,
                   hit_rate=n_hit / max(n_blk, 1), n_missing=n_blk - n_hit,
                   conf=a.conf, thr_iou=a.thr_iou, match=a.match,
                   out_name=a.out_name), open(out, 'w'), indent=2)
    print(f'[{a.out_name}] {time.perf_counter() - t0:.0f}s → {out}')


if __name__ == '__main__':
    main()
