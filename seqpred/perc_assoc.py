"""perc_assoc.py —— 用几何一致性把 5 视角的独立检测拼成「块编号一致的 obj」。

**为什么需要这一步**：YOLO 只输出"这里有个块"，不输出"这是第几块"。而下游
（`perceive_solve.fit_block` / `collect_obs`）吃的是 `obj [V,H,W] int16` 编号图，
同一块在 5 个视角必须是同一个编号。过去这条对应关系是 MuJoCo 实例 ID 免费送的，
换成真检测之后必须自己重建。

**为什么颜色没用**：实测同一座塔里所有块的中位 RGB 几乎完全相同
（`[188,140,89]` vs `[188,140,89]`），外观给不了对应关系。所以只能靠几何。

算法（拟合-验证 + 贪心剥层）：
  1. 候选生成：任取两个视角的两条检测掩模，用它们质心的视线**三角化**得到 3D 点，
     面积估出尺度，当作一个立方体的初值。
  2. 验证：把这个立方体投影到全部 5 个视角，逐视角找 IoU 最好的那条检测掩模。
     —— 这里同时完成了「求位姿」和「建对应」：谁被选中，谁就属于这条假设。
  3. 打分：支持视角数 + 最好几视角的平均 IoU。光照不到/被挡的视角不参与惩罚。
  4. 贪心：取得分最高的假设，用它的掩模做一次真正的 `fit_block` 精修，
     再用精修后的盒子**重新验证一遍**（补上第一轮没匹配上的视角），标记掩模已用。
  5. 重复直到没有合格假设。

**额外红利**：没有任何几何支持的检测（误检）在剥层中永远凑不够支持视角，
会被自动丢掉。几何一致性天然抑制误检。
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

import perc_geom as G
import perceive_solve as S

ROOT = Path(__file__).resolve().parent.parent / 'data'


# ------------------------------------------------------------------ 输入
def raster_poly(poly, shape):
    m = np.zeros(shape, np.uint8)
    if poly is None or len(poly) < 3:
        return m
    cv2.fillPoly(m, [np.round(poly).astype(np.int32)], 1)
    return m


def load_dets(pred_npz, conf):
    """det_pred.npz -> {(sid, frame): [per-view list of 多边形]}

    **只存多边形，不存掩模**：全 13 帧有 116 469 个实例，每个光栅化成 320² uint8
    就是 11.9 GB，直接爆内存。实际光栅化放在用到的那一帧里做。
    """
    z = np.load(pred_npz, allow_pickle=True)
    sid, frame, view, poly, c = z['sid'], z['frame'], z['view'], z['poly'], z['conf']
    out = defaultdict(lambda: [[] for _ in range(5)])
    for s, f, v, p, cf in zip(sid, frame, view, poly, c):
        if cf < conf:
            continue
        out[(str(s), int(f))][int(v)].append(p)
    return dict(out)


def rasterize_frame(polys, shape):
    """一个帧的 [per-view polygon list] -> [per-view list of 0/1 掩模]"""
    return [[raster_poly(p, shape) for p in view_list] for view_list in polys]


def mask_centroid(m):
    ys, xs = np.nonzero(m)
    return float(xs.mean()), float(ys.mean())


def _iou_small(a, b, k):
    """在降采样网格上算 IoU（只用于候选打分，快 4 倍以上）。"""
    aa, bb = a[::k, ::k], b[::k, ::k]
    inter = np.logical_and(aa, bb).sum()
    if inter == 0:
        return 0.0
    return float(inter / max(np.logical_or(aa, bb).sum(), 1))


# ------------------------------------------------------------------ 对应关系
def _peel_once(masks, rig, res, thr_iou=0.45, thr_gen=None, min_views=2, n_top=3,
               max_hyp=4000, refine=True, k=2, scales=(1.0,), prune=True,
               match='iou', thr_center=1.2):
    """单轮贪心剥层：见 `assoc_frame` 的说明。这一层只管剥，不做多轮、不分配全局编号。

    `thr_gen`：**生成阶段**的门槛，默认与 `thr_iou` 相同（=不放松）。
    曾经试过"生成用宽门槛、精修后再严格验收"（thr_gen=0.7*thr_iou），
    动机是初值立方体粗糙、真块初值 IoU 常在 0.3 上下。**实测是负收益**：
    覆盖率 89.1%→90.4%（+1.3），但纯度 90.8%→85.9%（−4.9）、
    块数一致率 79.2%→71.1%（−8.1）、位置误差 0.1295→0.1364。
    多恢复出来的块大量是"抢了邻居掩模"的假块，所以默认关掉。
    """
    if thr_gen is None:
        thr_gen = thr_iou
    V = len(masks)
    uni = {}
    for v in range(V):
        u = np.zeros((res, res), np.uint8)
        for m in masks[v]:
            u |= m.astype(np.uint8)
        uni[v] = u.astype(bool)

    mpp = float(1.0 / G.px_per_m(2.6, rig))

    # ---- 1/2/3: 两视角三角化生成候选，再在全部视角上验证
    hyps = []
    for a in range(V):
        for b in range(a + 1, V):
            for i, ma in enumerate(masks[a]):
                ua, va = mask_centroid(ma)
                ra = S.ray_of_pixel(ua, va, rig, a)
                for j, mb in enumerate(masks[b]):
                    ub, vb = mask_centroid(mb)
                    rb = S.ray_of_pixel(ub, vb, rig, b)
                    p0 = S.triangulate([rig['pos'][a], rig['pos'][b]], [ra, rb])
                    if not np.all(np.isfinite(p0)):
                        continue
                    if not (-0.6 < p0[0] < 0.6 and -0.6 < p0[1] < 0.6 and -0.05 < p0[2] < 3.0):
                        continue          # 塔就在原点附近，明显跑飞的候选直接丢
                    s = float(np.sqrt(np.median([ma.sum(), mb.sum()]))) * mpp
                    if not (0.02 < s < 0.6):
                        continue
                    for mult in scales:
                        s_m = s * mult
                        dims0 = np.array([s_m, s_m, s_m])
                        ious, picks = [], []
                        for v in range(V):
                            if not masks[v]:
                                ious.append(0.0); picks.append(-1); continue
                            pm = S.box_silhouette(p0, dims0, 0.0, rig, v, res)
                            best, bi = 0.0, -1
                            for t, m in enumerate(masks[v]):
                                q = _iou_small(pm, m, k)
                                if q > best:
                                    best, bi = q, t
                            ious.append(best); picks.append(bi)
                        ious = np.asarray(ious)
                        support = int((ious >= thr_gen).sum())
                        if support < min_views:
                            continue
                        top = np.sort(ious)[-min(n_top, V):]
                        hyps.append(dict(p0=p0, dims0=dims0, ious=ious, picks=picks,
                                         support=support, score=float(top.mean())))
                        if len(hyps) >= max_hyp:
                            break
                    if len(hyps) >= max_hyp:
                        break
                if len(hyps) >= max_hyp:
                    break
            if len(hyps) >= max_hyp:
                break

    # 同一组掩模只留最高分的那条假设（不同视角对会长出一模一样的签名）
    best_by_sig = {}
    for h in hyps:
        sig = tuple(h['picks'])
        if sig not in best_by_sig or h['score'] > best_by_sig[sig]['score']:
            best_by_sig[sig] = h
    cand = sorted(best_by_sig.values(), key=lambda h: (-h['support'], -h['score']))

    # ---- 4/5: 贪心剥层
    # 注意：候选的签名（当初的 argmax 掩模）**不能**用来判冲突。一个块的候选在它
    # 自己被遮挡的那个视角上经常"抢"到别人的掩模，签名就被污染；按签名丢弃会把
    # 它整条假设误杀（实测覆盖率只有 61.8%，全是这个原因）。正确做法是剥层时
    # 只在**尚未使用**的掩模里重新匹配一遍。
    def best_free(pos, dims, yaw, thr=None):
        return _match_masks(masks, used, pos, dims, yaw, rig, res,
                            thr_iou if thr is None else thr, k, match)

    used = [set() for _ in range(V)]
    obj = np.zeros((V, res, res), np.int16)
    blocks, bid, n_reject = [], 0, 0
    while cand:
        h = cand.pop(0)
        obs_idx = best_free(h['p0'], h['dims0'], 0.0, thr_gen)
        if len(obs_idx) < min_views:
            n_reject += 1
            continue

        pos, dims, yaw = h['p0'], h['dims0'], 0.0
        info = dict(loss=-1.0, n_views=len(obs_idx), nfev=0, success=False)
        if refine:
            obs_m = {v: masks[v][t].astype(bool) for v, t in obs_idx.items()}
            try:
                pos, dims, yaw, info = S.fit_block(obs_m, uni, rig, res)
            except Exception:                      # 拟合退化就退回候选初值
                pos, dims, yaw = h['p0'], h['dims0'], 0.0
            # 用精修后的盒子重新验证，补上第一轮没匹配上的视角
            extra = {v: t for v, t in best_free(pos, dims, yaw, thr_gen).items()
                     if v not in obs_idx}
            if extra:
                obs_idx.update(extra)
                obs_m = {v: masks[v][t].astype(bool) for v, t in obs_idx.items()}
                try:
                    pos, dims, yaw, info = S.fit_block(obs_m, uni, rig, res)
                except Exception:
                    pass

        # **精修后再剪一遍视角**：盒子定下来之后，与它明显不一致的那个视角，
        # 十有八九是"抢"了相邻块的掩模（叠起来的块轮廓几乎一样，逐视角挑最优
        # 必然会串）。摘掉它们：提纯度，而且把掩模还回池子提覆盖率。
        # 摘完不足 min_views 就整条假设丢弃，不消耗任何掩模。
        if prune:
            keep = {}
            for v, t in obs_idx.items():
                pm = S.box_silhouette(pos, dims, yaw, rig, v, res)
                if _iou_small(pm, masks[v][t], k) >= thr_iou:
                    keep[v] = t
            if len(keep) < min_views:
                continue
            obs_idx = keep

        bid += 1
        for v, t in obs_idx.items():
            obj[v][masks[v][t].astype(bool)] = bid
            used[v].add(t)
        blocks.append(dict(id=bid, pos=np.asarray(pos, float),
                           dims=np.asarray(dims, float), yaw=float(yaw),
                           idx=dict(obs_idx), views=sorted(obs_idx), info=info))

    n_det = sum(len(m) for m in masks)
    stats = dict(n_det=n_det, n_block=len(blocks), n_unused=n_det - sum(len(b['views']) for b in blocks),
                 n_hyp=len(best_by_sig), n_reject=n_reject)
    return obj, blocks, stats


def _match_masks(masks, used, pos, dims, yaw, rig, res, thr_iou, k, mode,
                 thr_center=1.2):
    """给一个 3D 盒子在**尚未使用**的掩模里挑出每个视角那一条。

    两种判据：
      * `iou`：整体轮廓 IoU（旧路子）。块倾斜时轮廓被拉长，而我们的盒子只有 yaw，
        轮廓匹配会漂——实测朝向 p90 在后期从 4° 爆到 117°，主要就是这里挑错掩模。
      * `center`：**投影中心的像素距离**。中心点对遮挡、对倾斜都鲁棒得多：
        被挡掉一半的掩模质心会偏，但它离"正确的那条"仍然最近，而离别的块更远。
        距离按投影后块的半径归一化（`thr_center` 就是"几个块半径"）。
    """
    V = len(masks)
    ids = {}
    if mode == 'center':
        uv, z = G.project(np.asarray(pos, float)[None, :], rig, 0)
        for v in range(V):
            if not masks[v]:
                continue
            uv, z = G.project(np.asarray(pos, float)[None, :], rig, v)
            if z[0] <= 0 or not np.all(np.isfinite(uv[0])):
                continue
            r_px = float(G.px_per_m(max(float(z[0]), 0.3), rig)) * float(np.max(dims)) * 0.5
            u0, v0 = float(uv[0][0]), float(uv[0][1])
            best, bi = 1e9, -1
            for t, m in enumerate(masks[v]):
                if t in used[v]:
                    continue
                cu, cv = mask_centroid(m)
                d = float(np.hypot(cu - u0, cv - v0)) / max(r_px, 1e-6)
                if d < best:
                    best, bi = d, t
            if bi >= 0 and best <= thr_center:
                ids[v] = bi
        return ids
    for v in range(V):
        if not masks[v]:
            continue
        pm = S.box_silhouette(pos, dims, yaw, rig, v, res)
        best, bi = 0.0, -1
        for t, m in enumerate(masks[v]):
            if t in used[v]:
                continue
            q = _iou_small(pm, m, k)
            if q > best:
                best, bi = q, t
        if bi >= 0 and best >= thr_iou:
            ids[v] = bi
    return ids


def assoc_frame(masks, rig, res, rounds=3, **kw):
    """masks: [V][D] 0/1 掩模 -> (obj [V,H,W] int16, blocks, stats)

    **为什么要多轮**：`_peel_once` 是顺序相关的贪心——先被接受的假设会占走掩模，
    被它"借"走掩模的那个块自己再来凑时就不足 min_views，于是整块丢掉。
    实测单轮覆盖率只有 87.1%，而「同一块在 ≥2 视角被检出」的块占 **100%**
    （94% 的块在 4–5 个视角都可见），所以那 13% 完全是贪心的算法损失，不是遮挡。
    把已用掉的掩模剔掉、在**剩余掩模上再剥一轮**，等于让被挤掉的块重新拿到干净赛场，
    是直接对着这个损失下药。

    单轮剥离的顺序是分数降序，所以第二轮最先恢复的也是剩余里最可信的那批。

    `n_top`：打分只看最好的 3 个视角，避免"被挡住"直接判死。
    `min_views`：至少要几个视角同时支持才算一个真块（2 = 能三角化）。
    """
    V = len(masks)
    remaining = [[t for t in range(len(masks[v]))] for v in range(V)]
    blocks_all = []
    for _ in range(max(1, rounds)):
        sub = [[masks[v][t] for t in remaining[v]] for v in range(V)]
        if sum(len(s) for s in sub) == 0:
            break
        _, bl, _ = _peel_once(sub, rig, res, **kw)
        if not bl:
            break
        # 把「子集里的下标」翻回「原始 masks 里的下标」
        fresh, used_now = [], set()
        for b in bl:
            b['idx'] = {v: remaining[v][t] for v, t in b['idx'].items()}
            b['views'] = sorted(b['idx'])
            # 这些掩模无论这条假设是否被采纳都已判归它，必须消耗掉，
            # 否则重复假设会在下一轮被反复"发现"，白白吃掉轮数
            used_now |= {(v, t) for v, t in b['idx'].items()}
            # 跨轮去重：同一块在多轮里被重复恢复会虚增块数（宁可丢，不要重）
            dup = False
            for ob in blocks_all + fresh:
                if np.linalg.norm(b['pos'] - ob['pos']) < 0.5 * float(min(
                        b['dims'].min(), ob['dims'].min())):
                    dup = True
                    break
            if not dup:
                fresh.append(b)
        if not fresh:
            break
        for b in fresh:
            b['id'] = len(blocks_all) + 1
            blocks_all.append(b)
        for v in range(V):
            remaining[v] = [t for t in remaining[v] if (v, t) not in used_now]

    obj = np.zeros((V, res, res), np.int16)
    for b in blocks_all:
        for v, t in b['idx'].items():
            obj[v][masks[v][t].astype(bool)] = b['id']
    n_det = sum(len(m) for m in masks)
    n_used = sum(len(b['idx']) for b in blocks_all)
    stats = dict(n_det=n_det, n_block=len(blocks_all), n_unused=n_det - n_used,
                 n_hyp=0, n_reject=0)
    return obj, blocks_all, stats


# ------------------------------------------------------------------ 时间维度
def _seeded_peel(masks, seeds, rig, res, thr_iou=0.45, min_views=2, k=2,
                 refine=True, prune=True, used=None, max_blocks=10, scales=None,
                 allow_single=False, match='iou', thr_center=1.2):
    """用上一帧的盒子当假设，在当前帧找掩模并精修。

    时间维度的先验价值：相邻两帧之间块只移动约 1 cm（观测窗口总位移 0.65×边，
    摊到 12 个帧间隔），所以**每个块都已经有一个几乎正确的位姿先验**，
    完全不必枚举视角对做三角化，把盒子投影下去挑掩模就行。

    `allow_single`：**有先验时，单个视角的支持就够了**——听起来很合理（时间先验替代
    缺失的第二个视角），但**实测是净负收益，所以默认关闭**：
    覆盖率 88.0%→89.5%（+1.5），但块数一致率 67.6%→63.1%、
    位置误差 p90 0.4233→0.5000、跨帧编号稳定性 99.4%→95.6%，
    并且虚增了 1364 个假块。单视角是欠定的，先验再好也压不住。
    """
    V = len(masks)
    uni = {}
    for v in range(V):
        u = np.zeros((res, res), np.uint8)
        for m in masks[v]:
            u |= m.astype(np.uint8)
        uni[v] = u.astype(bool)
    if used is None:
        used = [set() for _ in range(V)]

    def best_free(pos, dims, yaw, thr):
        return _match_masks(masks, used, pos, dims, yaw, rig, res, thr, k,
                            match, thr_center)

    out = []
    for s in seeds:
        if len(out) >= max_blocks:
            break
        obs_idx = best_free(s['pos'], s['dims'], s['yaw'], thr_iou)
        if len(obs_idx) < min_views:
            # 有先验时可以只靠 1 个视角贴住；欠定所以不精修，直接沿用先验位姿
            if not (allow_single and len(obs_idx) >= 1):
                continue
            for v, t in obs_idx.items():
                used[v].add(t)
            out.append(dict(pos=s['pos'], dims=s['dims'], yaw=s['yaw'],
                            gid=s['gid'], idx=dict(obs_idx), n_views_pre=1))
            continue
        pos, dims, yaw = s['pos'], s['dims'], s['yaw']
        if refine:
            obs_m = {v: masks[v][t].astype(bool) for v, t in obs_idx.items()}
            try:
                pos, dims, yaw, _ = S.fit_block(obs_m, uni, rig, res)
            except Exception:                      # 拟合失败就用先验位姿
                pos, dims, yaw = s['pos'], s['dims'], s['yaw']
        if prune:
            keep = {}
            for v, t in obs_idx.items():
                pm = S.box_silhouette(pos, dims, yaw, rig, v, res)
                if _iou_small(pm, masks[v][t], k) >= thr_iou:
                    keep[v] = t
            if len(keep) < min_views:
                continue
            obs_idx = keep
        for v, t in obs_idx.items():
            used[v].add(t)
        out.append(dict(pos=np.asarray(pos, float), dims=np.asarray(dims, float),
                        yaw=float(yaw), gid=s['gid'], idx=dict(obs_idx)))
    return out, used


def _track_frame(masks, prev, rig, res, thr_iou=0.45, min_views=2, k=2,
                 refine=True, prune=True, match='iou', thr_center=1.2):
    """**纯跟踪**：身份已在帧 0 定死，这一帧只让每个块按住自己那一条掩模。

    与 `_seeded_peel` 的关键区别：**不产生新块、不丢弃块**。块找不到足够掩模时
    沿用上一帧的位姿（纯滑行），而不是消失。这样：
      * 身份不可能变（没有重新分配的自由度）；
      * 不可能凭空出现假块（没有候选生成）；
      * 块数恒定 = 帧 0 的块数。
    动机见 §7.13.11：用 GT 掩模时朝向 p90 只从 2.8° 平缓长到 28°，
    换检测掩模就爆到 117°，责任全在"逐帧重新关联"允许拿错掩模。
    """
    V = len(masks)
    uni = {}
    for v in range(V):
        u = np.zeros((res, res), np.uint8)
        for m in masks[v]:
            u |= m.astype(np.uint8)
        uni[v] = u.astype(bool)
    used = [set() for _ in range(V)]
    out = []
    for b in prev:
        obs_idx = _match_masks(masks, used, b['pos'], b['dims'], b['yaw'],
                               rig, res, thr_iou, k, match, thr_center)
        pos, dims, yaw = b['pos'], b['dims'], b['yaw']
        if len(obs_idx) >= min_views and refine:
            obs_m = {v: masks[v][t].astype(bool) for v, t in obs_idx.items()}
            try:
                pos, dims, yaw, _ = S.fit_block(obs_m, uni, rig, res)
            except Exception:                  # 拟合退化就用上一帧位姿
                pos, dims, yaw = b['pos'], b['dims'], b['yaw']
            if prune:
                keep = {v: t for v, t in obs_idx.items()
                        if _iou_small(S.box_silhouette(pos, dims, yaw, rig, v, res),
                                      masks[v][t], k) >= thr_iou}
                if len(keep) >= min_views:
                    obs_idx = keep
        for v, t in obs_idx.items():
            used[v].add(t)
        out.append(dict(pos=np.asarray(pos, float), dims=np.asarray(dims, float),
                        yaw=float(yaw), gid=b['gid'], idx=dict(obs_idx)))
    return out


def assoc_sequence(masks_seq, rig, res, max_blocks=10, track_only=False, **kw):
    """逐帧恢复 + 跨帧串号，返回 (objs, blocks_seq)。

    **为什么必须串号**：`assoc_frame` 每帧独立运行，出来的 id 是任意的——第 1 帧的
    2 号块和下一帧的 2 号块可能完全无关。而下游吃的是 obs 序列 `[T,块,通道]`，
    同一块在 13 帧里必须是同一个序号，否则模型看到的是每帧被随机打乱的块序
    （等价于给每帧换了一次标签，速度通道直接变成噪声）。

    **注意塔在这段时间里并不静止**：实测帧 12 相对帧 0 的位移中位数是
    **0.648×最短边**（60 个样本里 31 个 >0.05，55% 是倒塌样本、按定义位移就超 0.5 边）。
    所以「锚定帧 0」是错的，必须逐帧链式；好在摊到每两个相邻帧之间只有约 1 cm，
    上一帧的盒子仍然是很好的当前帧先验。

    流程：第 0 帧走常规多轮剥层；之后每帧**先**用上一帧的盒子当种子（`_seeded_peel`），
    **再**在剩余掩模上走常规剥层接住新出现的块。种子法既提覆盖率又免费给出跨帧编号。
    """
    V = len(masks_seq[0]) if masks_seq else 5
    objs, blocks_seq = [], []
    prev, next_id = [], 1
    for masks in masks_seq:
        cur, used = [], [set() for _ in range(V)]
        if prev and track_only:
            # 纯跟踪：身份锁死、不产生新块、不丢块
            cur = _track_frame(masks, prev, rig, res, **kw)
            obj = np.zeros((V, res, res), np.int16)
            for b in cur:
                for v, t in b['idx'].items():
                    obj[v][masks[v][t].astype(bool)] = b['gid']
            objs.append(obj)
            blocks_seq.append(cur)
            prev = cur
            continue
        if prev:
            seeds = [dict(pos=b['pos'], dims=b['dims'], yaw=b['yaw'], gid=b['gid'])
                     for b in prev]
            tr, used = _seeded_peel(masks, seeds, rig, res, used=used,
                                    max_blocks=max_blocks, **kw)
            cur += tr

        # 剩余掩模走常规剥层，接住种子法没覆盖到的块（新出现的、或上一帧漏掉的）
        rem_idx = [[t for t in range(len(masks[v])) if t not in used[v]]
                   for v in range(V)]
        if sum(len(r) for r in rem_idx) >= 2:
            rem = [[masks[v][t] for t in rem_idx[v]] for v in range(V)]
            _, extra, _ = assoc_frame(rem, rig, res, **kw)
            for b in extra:
                if len(cur) >= max_blocks:
                    break
                b['idx'] = {v: rem_idx[v][t] for v, t in b['idx'].items()}
                b['views'] = sorted(b['idx'])
                # 别和已接受的块重复（同一块被种子法和常规法各恢复一次）
                if any(np.linalg.norm(b['pos'] - c['pos'])
                       < 0.5 * float(min(b['dims'].min(), c['dims'].min()))
                       for c in cur):
                    continue
                b['gid'] = next_id
                next_id += 1
                cur.append(b)

        for b in cur:
            if 'gid' not in b:
                b['gid'] = next_id
                next_id += 1

        obj = np.zeros((V, res, res), np.int16)
        for b in cur:
            for v, t in b['idx'].items():
                obj[v][masks[v][t].astype(bool)] = b['gid']
        objs.append(obj)
        blocks_seq.append(cur)
        prev = cur
    return objs, blocks_seq


# ------------------------------------------------------------------ 评估
def assign_gt(masks, idx, gt_obj, thr=0.5):
    """这条恢复出来的块，在各视角上对到哪些 GT 块号。返回 (GT 号集合, 各视角最佳 IoU)"""
    ids, ious = set(), []
    n_gt = int(gt_obj.max())
    for v, t in idx.items():
        m = masks[v][t].astype(np.uint8)
        best, bj = 0.0, -1
        for j in range(1, n_gt + 1):
            g = (gt_obj[v] == j).astype(np.uint8)
            q = _iou_small(m, g, 1)
            if q > best:
                best, bj = q, j
        ious.append(best)
        if bj > 0 and best >= thr:
            ids.add(bj)
    return ids, ious


def match_positions(pred, gt_pos, gt_edge):
    """预测块心 -> GT 块心，匈牙利最小距离；返回归一化到最短边的距离列表。"""
    from scipy.optimize import linear_sum_assignment
    if not pred:
        return np.array([]), 0
    P = np.stack([b['pos'] for b in pred])
    Gm = np.asarray(gt_pos, float)
    D = np.linalg.norm(P[:, None, :] - Gm[None, :, :], axis=-1)
    ri, ci = linear_sum_assignment(D)
    edge = float(np.min(gt_edge))
    d = np.array([D[r, c] / edge for r, c in zip(ri, ci)])
    return d, len(ci)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pred', default=str(ROOT / 'det_pred.npz'))
    ap.add_argument('--perc', default=str(ROOT / 'perc5_v3'))
    ap.add_argument('--conf', type=float, default=0.45)
    ap.add_argument('--frames', default='0')
    ap.add_argument('--thr-iou', type=float, default=0.45)
    ap.add_argument('--min-views', type=int, default=2)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--no-refine', action='store_true')
    ap.add_argument('--solve', action='store_true', help='顺带跑 solve_frame 算位置误差')
    ap.add_argument('--stack', action='store_true', help='solve_frame 用堆叠装配')
    ap.add_argument('--seq', action='store_true',
                    help='整段序列处理（跨帧串号 + 用上一帧盒子当种子）')
    ap.add_argument('--workers', type=int, default=1, help='并行进程数（每样本一个任务）')
    ap.add_argument('--scales', default='1.0', help='立方体初值的尺度倍数，逗号分隔，如 1.0,1.35,1.8')
    ap.add_argument('--match', default='iou', choices=('iou', 'center'),
                    help='掩模匹配判据：iou=整体轮廓（旧）｜center=投影中心像素距离')
    ap.add_argument('--thr-center', type=float, default=1.2,
                    help='center 判据的距离门槛，单位是「投影后块的半径」')
    ap.add_argument('--json-out', default=str(ROOT.parent / 'runs' / 'assoc_eval.json'))
    a = ap.parse_args()

    perc = Path(a.perc)
    rig = G.load_rig(str(perc))
    res = int(rig['res'])
    dets = load_dets(a.pred, a.conf)
    frames = {int(x) for x in a.frames.split(',')} if a.frames != 'all' else None

    # 任务按样本切：一个样本的多帧共享一次 seg.npz / labels.npz 读盘
    by_sid = defaultdict(list)
    for (sid, fr) in dets:
        if frames is not None and fr not in frames:
            continue
        by_sid[sid].append(fr)
    sids = sorted(by_sid)
    if a.limit:
        sids = sids[:a.limit]
    print(f'[assoc] {len(sids)} 个样本 / {sum(len(by_sid[s]) for s in sids)} 帧，'
          f'conf>={a.conf}，thr_iou={a.thr_iou}，workers={a.workers}')

    opts = dict(thr_iou=a.thr_iou, min_views=a.min_views, refine=not a.no_refine,
                solve=a.solve, stack=a.stack, res=res,
                scales=tuple(float(x) for x in a.scales.split(',')),
                match=a.match, thr_center=a.thr_center)
    tasks = [(s, sorted(by_sid[s])) for s in sids]

    all_rows, all_pos, all_seq = [], [], []
    fn = _work_sample_seq if a.seq else _work_sample
    if a.workers > 1:
        import multiprocessing as mp
        ctx = mp.get_context('spawn')
        with ctx.Pool(a.workers, initializer=_init_worker,
                      initargs=(a.pred, str(perc), a.conf, opts)) as pool:
            for i, (rows, pe, sq) in enumerate(pool.imap_unordered(fn, tasks,
                                                                   chunksize=1)):
                all_rows += rows
                all_pos += pe
                all_seq += sq
                if (i + 1) % 25 == 0:
                    print(f'  {i + 1}/{len(tasks)} 样本', flush=True)
    else:
        _init_worker(a.pred, str(perc), a.conf, opts)
        for i, t in enumerate(tasks):
            rows, pe, sq = fn(t)
            all_rows += rows
            all_pos += pe
            all_seq += sq
            if (i + 1) % 25 == 0:
                print(f'  {i + 1}/{len(tasks)} 样本', flush=True)

    rows, pos_errs = all_rows, all_pos
    if not rows:
        raise SystemExit('没有可比对的样本')

    n_gt_tot = sum(r['n_gt'] for r in rows)
    n_pred_tot = sum(r['n_pred'] for r in rows)
    pure_tot = sum(r['pure'] for r in rows)
    cov_tot = sum(r['covered'] for r in rows)
    union_tot = sum(r['union_ids'] for r in rows)
    print(f'\n[assoc] {len(rows)} 帧，GT 块 {n_gt_tot}，恢复 {n_pred_tot}')
    print(f'{"块数完全一致率":<24}{sum(r["n_gt"] == r["n_pred"] for r in rows) / len(rows) * 100:.1f}%')
    print(f'{"对应纯度 (纯块占比)":<24}{pure_tot / max(n_pred_tot, 1) * 100:.1f}%   '
          f'({pure_tot}/{n_pred_tot})')
    print(f'{"块级覆盖率":<24}{cov_tot / max(n_gt_tot, 1) * 100:.1f}%   ({cov_tot}/{n_gt_tot})')
    print(f'{"每个恢复块平均占几个GT号":<24}{union_tot / max(n_pred_tot, 1):.2f}  (理想=1.00)')
    print(f'{"未被用上的检测":<24}{sum(r["n_unused"] for r in rows)} 个 '
          f'（几何上凑不够支持视角的通常就是误检）')
    if pos_errs:
        p = np.array(pos_errs)
        print(f'{"位置误差/最短边":<24}中位 {np.median(p):.4f}   '
              f'p90 {np.percentile(p, 90):.4f}   均值 {p.mean():.4f}')
    if all_seq:
        n_gid = sum(s['n_gid'] for s in all_seq)
        n_st = sum(s['n_stable'] for s in all_seq)
        print(f'{"跨帧编号稳定性":<24}{n_st / max(n_gid, 1) * 100:.1f}%   '
              f'({n_st}/{n_gid} 个编号在整段里对到的 GT 号始终不变)')

    out = Path(a.json_out)
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(dict(
        n_frame=len(rows), n_gt=n_gt_tot, n_pred=n_pred_tot,
        count_match=float(sum(r['n_gt'] == r['n_pred'] for r in rows) / len(rows)),
        purity=float(pure_tot / max(n_pred_tot, 1)),
        coverage=float(cov_tot / max(n_gt_tot, 1)),
        ids_per_block=float(union_tot / max(n_pred_tot, 1)),
        conf=a.conf, thr_iou=a.thr_iou, min_views=a.min_views, refine=not a.no_refine,
        pos_err_median=float(np.median(pos_errs)) if pos_errs else None,
        pos_err_p90=float(np.percentile(pos_errs, 90)) if pos_errs else None,
    ), open(out, 'w'), indent=2)
    print(f'[assoc] 写入 {out}')


# ------------------------------------------------------------------ 并行
_W = {}


def _init_worker(pred_npz, perc_dir, conf, opts):
    """每个子进程只读一次共享数据（Windows 是 spawn，全局变量不会继承）。"""
    _W['rig'] = G.load_rig(perc_dir)
    _W['res'] = int(_W['rig']['res'])
    _W['dets'] = load_dets(pred_npz, conf)
    _W['perc'] = perc_dir
    _W.update(opts)


def _work_sample(task):
    """一个样本的所有帧：**逐帧独立**恢复 + 对 GT 评估（+ 可选位置误差）。"""
    sid, frames = task
    perc, rig, res = _W['perc'], _W['rig'], _W['res']
    rows, pos_errs = [], []
    seg = np.load(Path(perc) / 'samples' / sid / 'seg.npz')['obj']
    lab = None
    for fr in frames:
        if fr >= seg.shape[0]:
            continue
        masks = rasterize_frame(_W['dets'].get((sid, fr), [[]] * 5), (res, res))
        if sum(len(m) for m in masks) == 0:
            continue
        obj, blocks, st = assoc_frame(masks, rig, res, **_opts_assoc())
        gt = seg[fr]
        n_gt = int(gt.max())
        pure, covered, n_ids = 0, set(), []
        for b in blocks:
            ids, _ = assign_gt(masks, b['idx'], gt)
            n_ids.append(len(ids))
            if len(ids) == 1:
                pure += 1
                covered |= ids
        rows.append(dict(sid=sid, frame=fr, n_gt=n_gt, n_pred=len(blocks),
                         pure=pure, union_ids=sum(n_ids), covered=len(covered),
                         n_det=st['n_det'], n_unused=st['n_unused']))
        if _W.get('solve') and blocks:
            sol = S.solve_frame(obj, rig, res, stack=_W.get('stack', False))
            if lab is None:
                lab = np.load(Path(perc) / 'samples' / sid / 'labels.npz')
            d, _ = match_positions(sol, lab['pos'][fr], lab['edge'])
            pos_errs.extend(d.tolist())
    return rows, pos_errs, []


def _work_sample_seq(task):
    """一个样本的**整段序列**：跨帧串号恢复 + 评估（含跨帧编号稳定性）。"""
    sid, frames = task
    perc, rig, res = _W['perc'], _W['rig'], _W['res']
    seg = np.load(Path(perc) / 'samples' / sid / 'seg.npz')['obj']
    frames = [f for f in frames if f < seg.shape[0]]
    if not frames:
        return [], [], []
    masks_seq = [rasterize_frame(_W['dets'].get((sid, f), [[]] * 5), (res, res))
                 for f in frames]
    objs, blocks_seq = assoc_sequence(masks_seq, rig, res, **_opts_assoc())

    rows, pos_errs, gid_gt, lab = [], [], defaultdict(set), None
    for fr, masks, blocks, obj in zip(frames, masks_seq, blocks_seq, objs):
        gt = seg[fr]
        n_gt = int(gt.max())
        pure, covered, n_ids = 0, set(), []
        for b in blocks:
            ids, _ = assign_gt(masks, b['idx'], gt)
            n_ids.append(len(ids))
            if len(ids) == 1:
                pure += 1
                covered |= ids
                gid_gt[b['gid']].add(next(iter(ids)))
        n_det = sum(len(m) for m in masks)
        rows.append(dict(sid=sid, frame=fr, n_gt=n_gt, n_pred=len(blocks),
                         pure=pure, union_ids=sum(n_ids), covered=len(covered),
                         n_det=n_det,
                         n_unused=n_det - sum(len(b['idx']) for b in blocks)))
        if _W.get('solve') and blocks:
            sol = S.solve_frame(obj, rig, res, stack=_W.get('stack', False))
            if lab is None:
                lab = np.load(Path(perc) / 'samples' / sid / 'labels.npz')
            d, _ = match_positions(sol, lab['pos'][fr], lab['edge'])
            pos_errs.extend(d.tolist())

    # 跨帧稳定性：一个全局编号在它出现过的各帧里，对到的 GT 号应当始终是同一个
    seqstat = dict(n_gid=len(gid_gt),
                   n_stable=sum(1 for v in gid_gt.values() if len(v) == 1),
                   n_block_frame=sum(len(b) for b in blocks_seq))
    return rows, pos_errs, [seqstat]


def _opts_assoc():
    return dict(thr_iou=_W['thr_iou'], min_views=_W['min_views'],
                refine=_W['refine'], scales=_W.get('scales', (1.0,)),
                match=_W.get('match', 'iou'), thr_center=_W.get('thr_center', 1.2))


if __name__ == '__main__':
    main()
