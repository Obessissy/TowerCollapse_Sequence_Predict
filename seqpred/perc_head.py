"""perc_head.py —— 真 P-1：用**外观（RGB 纹理）**估每块的三维朝向。

## 为什么要有它

几何拟合（`perceive_solve.py`）只吃剪影，剪影对 tilt（俯仰/翻滚）几乎不含信息：
把朝向扩到 3 自由度也是零收益（`PLAN_perceived_IO.md` §7.10）。
而块表面有棋盘纹理，**纹理会随块一起转**，所以外观里确实有 tilt 的信息。
这个脚本就是去验证"外观能不能把 tilt 估出来"。

## 输入 / 输出

每个训练样本是一个 (帧, 块)：该块在 5 个视角下的 **crop**（按掩模 bbox 扩 15% 取正方形、
缩放到 32×32，4 通道 = RGB + 掩模）+ 每视角的几何元信息（掩模质心、bbox 尺寸、面积）。
输出：该块的**四元数朝向**（4 维）。

**检测仍用 oracle 实例掩模**（这是消融，报告里必须标注）：本实验只回答
"有了外观、朝向能不能估准"，检测留给后面。

## 三个模式

    python perc_head.py labels --perc ..\\data\\perc5_train --data ..\\data\\v3_scale3
    python perc_head.py train  --perc ..\\data\\perc5_train --out ..\\runs\\perc_head_s0
    python perc_head.py eval   --perc ..\\data\\perc5_v3 --ckpt ..\\runs\\perc_head_s0\\best.pt
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import perc_geom as G

CROP = 32
PAD = 0.15            # 掩模 bbox 外扩比例
MIN_AREA = 25         # 掩模小于这个像素数视作"没看到"


# ------------------------------------------------------------------ 标签
def rotvec_of(qpos):
    """qpos [...,7] → 旋转向量 [...,3]（我们自己实现的，避免依赖 scipy）。"""
    out = np.zeros(qpos.shape[:-1] + (3,), np.float64)
    for idx in np.ndindex(qpos.shape[:-1]):
        q = qpos[idx][3:7]
        out[idx] = G.mat_to_rotvec(G.quat_to_mat(q))
    return out


def cmd_labels(args):
    """把 GT 的逐帧朝向写成 labels.npz（和 views.npz / seg.npz 放一起，方便整目录上传）。"""
    with open(os.path.join(args.perc, 'manifest.json'), encoding='utf-8') as f:
        man = json.load(f)
    t0 = time.perf_counter()
    for i, sid in enumerate(man['sample_ids']):
        folder = os.path.join(args.data, 'samples', sid)
        with np.load(os.path.join(folder, 'trajectory.npz')) as z:
            q = z['qpos_primary'].astype(np.float64)[::5][:13]
        with np.load(os.path.join(args.perc, 'samples', sid, 'seg.npz')) as z:
            ids = np.unique(z['obj'][0])
            ids = ids[ids > 0].astype(np.int16)
        rv = np.stack([[G.mat_to_rotvec(G.quat_to_mat(q[t, int(b) - 1, 3:7]))
                        for t in range(q.shape[0])] for b in ids])   # [n,T,3]
        pos = np.stack([q[:, int(b) - 1, :3] for b in ids])           # [n,T,3]
        with open(os.path.join(args.data, 'samples', sid, 'spec.json'), encoding='utf-8') as f:
            spec = json.load(f)
        edge = np.array([min(spec['blocks'][int(b) - 1]['dimensions_m']) for b in ids])
        np.savez_compressed(os.path.join(args.perc, 'samples', sid, 'labels.npz'),
                            rotvec=rv.transpose(1, 0, 2).astype(np.float32),   # [T,n,3]
                            pos=pos.transpose(1, 0, 2).astype(np.float32),     # [T,n,3]
                            edge=edge.astype(np.float32), ids=ids)
        if (i + 1) % 200 == 0:
            el = time.perf_counter() - t0
            print(f'[labels] {i + 1}/{len(man["sample_ids"])} {el:.0f}s '
                  f'eta={el / (i + 1) * (len(man["sample_ids"]) - i - 1):.0f}s', flush=True)
    print(f'[labels] done in {time.perf_counter() - t0:.0f}s')


# ------------------------------------------------------------------ 数据
def crop_block(img, mask, pad=PAD, out=CROP):
    """按 mask 的 bbox 扩一圈取正方形 crop → (float32 [4,out,out], meta[5])。"""
    import cv2

    ys, xs = np.nonzero(mask)
    H, W = mask.shape
    if len(xs) < MIN_AREA:
        return np.zeros((4, out, out), np.float32), np.zeros(5, np.float32)
    x0, x1 = xs.min(), xs.max()
    y0, y1 = ys.min(), ys.max()
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    side = max(x1 - x0 + 1, y1 - y0 + 1) * (1.0 + 2 * pad)
    half = side / 2.0
    X0, Y0 = int(np.floor(cx - half)), int(np.floor(cy - half))
    X1, Y1 = int(np.ceil(cx + half)), int(np.ceil(cy + half))
    patch = np.zeros((Y1 - Y0, X1 - X0, 3), np.uint8)
    pm = np.zeros((Y1 - Y0, X1 - X0), np.uint8)
    sx0, sy0 = max(X0, 0), max(Y0, 0)
    sx1, sy1 = min(X1, W), min(Y1, H)
    if sx1 > sx0 and sy1 > sy0:
        patch[sy0 - Y0:sy1 - Y0, sx0 - X0:sx1 - X0] = img[sy0:sy1, sx0:sx1]
        pm[sy0 - Y0:sy1 - Y0, sx0 - X0:sx1 - X0] = (mask[sy0:sy1, sx0:sx1] * 255).astype(np.uint8)
    patch = cv2.resize(patch, (out, out), interpolation=cv2.INTER_AREA)
    pm = cv2.resize(pm, (out, out), interpolation=cv2.INTER_AREA)
    arr = np.concatenate([patch.transpose(2, 0, 1).astype(np.float32) / 255.0,
                          pm.astype(np.float32)[None] / 255.0], 0)   # [4,out,out]
    meta = np.array([cx / W, cy / H, (x1 - x0 + 1) / W, (y1 - y0 + 1) / H,
                     float(len(xs)) / (W * H)], np.float32)
    return arr, meta


def sample_examples(perc, sid, rig=None):
    """一个样本 → 所有 (帧, 块) 的训练样例。

    返回 (crops [N,5,4,32,32], meta [N,25], quat [N,4], uv [N,5,2], vis [N,5], ids)。
    `uv` 是**该块长方体中心在 5 个视角上的投影像素坐标（归一化到 [0,1]）**——它是
    位置支线的监督信号：可见像素的质心被遮挡带偏，而真实投影中心不会，所以让网络
    直接回归投影中心、再三角化，就能把"质心偏差"这件事学到并修掉。
    """
    with np.load(os.path.join(perc, 'samples', sid, 'views.npz')) as z:
        img = z['img']                                   # [T,5,H,W,3]
    with np.load(os.path.join(perc, 'samples', sid, 'seg.npz')) as z:
        obj = z['obj']                                   # [T,5,H,W]
    with np.load(os.path.join(perc, 'samples', sid, 'labels.npz')) as z:
        rv, ids, pos = z['rotvec'], z['ids'], z['pos']
    T, V = obj.shape[0], obj.shape[1]
    n = len(ids)
    res = obj.shape[-1]
    crops = np.zeros((T * n, V, 4, CROP, CROP), np.float32)
    meta = np.zeros((T * n, V * 5), np.float32)
    quat = np.zeros((T * n, 4), np.float32)
    uv = np.zeros((T * n, V, 2), np.float32)
    vis = np.zeros((T * n, V), np.float32)
    for t in range(T):
        for k, bid in enumerate(ids):
            e = t * n + k
            for v in range(V):
                c, m = crop_block(img[t, v], obj[t, v] == bid)
                crops[e, v] = c
                meta[e, v * 5:(v + 1) * 5] = m
                if rig is not None and (m[4] * res * res) >= MIN_AREA:
                    p, _ = G.project(pos[t, k][None], rig, v)
                    uv[e, v] = p[0] / res
                    vis[e, v] = 1.0
            quat[e] = G.mat_to_quat(G.rotvec_to_mat(rv[t, k]))
    return crops, meta, quat, uv, vis, ids


# ------------------------------------------------------------------ 预处理（crop 缓存）
def cmd_prep(args):
    """把全部 crop 预先算好写进 memmap：crop 提取是 CPU 瓶颈（0.24 s/样本），
    每次 epoch 重新算等于白烧 6 分钟；预打一次（~6 分钟）之后每个 epoch 只要几十秒。"""
    import cv2  # noqa: F401  （提前报错比中途报错好）

    with open(os.path.join(args.perc, 'manifest.json'), encoding='utf-8') as f:
        sids = json.load(f)['sample_ids']
    if args.limit:
        sids = sids[:args.limit]
    os.makedirs(args.out, exist_ok=True)

    counts = []
    for sid in sids:
        with np.load(os.path.join(args.perc, 'samples', sid, 'labels.npz')) as z:
            counts.append(int(len(z['ids'])) * 13)
    N = int(sum(counts))
    print(f'[prep] {len(sids)} 样本 → {N} 个 (帧,块) 样例')

    crops = np.lib.format.open_memmap(os.path.join(args.out, 'crops.npy'), mode='w+',
                                      dtype=np.uint8, shape=(N, 5, 4, CROP, CROP))
    meta = np.lib.format.open_memmap(os.path.join(args.out, 'meta.npy'), mode='w+',
                                     dtype=np.float16, shape=(N, 25))
    quat = np.lib.format.open_memmap(os.path.join(args.out, 'quat.npy'), mode='w+',
                                     dtype=np.float32, shape=(N, 4))
    uvp = np.lib.format.open_memmap(os.path.join(args.out, 'uv.npy'), mode='w+',
                                    dtype=np.float32, shape=(N, 5, 2))
    vis = np.lib.format.open_memmap(os.path.join(args.out, 'vis.npy'), mode='w+',
                                    dtype=np.float32, shape=(N, 5))
    sample_of = np.zeros(N, np.int32)
    block_of = np.zeros(N, np.int16)
    rig = G.load_rig(args.perc)
    t0 = time.perf_counter()
    o = 0
    for si, sid in enumerate(sids):
        c, m, q, u, vi, ids = sample_examples(args.perc, sid, rig)
        k = len(c)
        crops[o:o + k] = (c * 255.0).clip(0, 255).astype(np.uint8)
        meta[o:o + k] = m.astype(np.float16)
        quat[o:o + k] = q
        uvp[o:o + k] = u
        vis[o:o + k] = vi
        sample_of[o:o + k] = si
        block_of[o:o + k] = np.tile(np.arange(len(ids)), 13)
        o += k
        if (si + 1) % 100 == 0:
            el = time.perf_counter() - t0
            print(f'[prep] {si + 1}/{len(sids)} {el:.0f}s '
                  f'eta={el / (si + 1) * (len(sids) - si - 1):.0f}s', flush=True)
    crops.flush(); meta.flush(); quat.flush(); uvp.flush(); vis.flush()
    np.save(os.path.join(args.out, 'sample_of.npy'), sample_of)
    np.save(os.path.join(args.out, 'block_of.npy'), block_of)
    with open(os.path.join(args.out, 'sids.json'), 'w') as f:
        json.dump(sids, f)
    print(f'[prep] done in {time.perf_counter() - t0:.0f}s，{o} 个样例，'
          f'磁盘 {N * 5 * 4 * CROP * CROP / 1e9:.2f} GB')


def cmd_prep_uv(args):
    """只补算 uv/vis 两个小数组（不重算 crop）：82k×5×2 float32 ≈ 3 MB，直接传过去即可。"""
    with open(os.path.join(args.perc, 'manifest.json'), encoding='utf-8') as f:
        sids = json.load(f)['sample_ids']
    if args.limit:
        sids = sids[:args.limit]
    rig = G.load_rig(args.perc)
    counts = []
    for sid in sids:
        with np.load(os.path.join(args.perc, 'samples', sid, 'labels.npz')) as z:
            counts.append(int(len(z['ids'])) * 13)
    N = int(sum(counts))
    uvp = np.zeros((N, 5, 2), np.float32)
    vis = np.zeros((N, 5), np.float32)
    o = 0
    for si, sid in enumerate(sids):
        with np.load(os.path.join(args.perc, 'samples', sid, 'seg.npz')) as z:
            obj = z['obj']
        with np.load(os.path.join(args.perc, 'samples', sid, 'labels.npz')) as z:
            pos, ids = z['pos'], z['ids']
        T, V, res = obj.shape[0], obj.shape[1], obj.shape[-1]
        for t in range(T):
            for k, bid in enumerate(ids):
                for v in range(V):
                    area = float((obj[t, v] == bid).sum())
                    if area < MIN_AREA:
                        continue
                    p, _ = G.project(pos[t, k][None], rig, v)
                    uvp[o, v] = p[0] / res
                    vis[o, v] = 1.0
                o += 1
        if (si + 1) % 300 == 0:
            print(f'[prep-uv] {si + 1}/{len(sids)}', flush=True)
    np.save(os.path.join(args.out, 'uv.npy'), uvp)
    np.save(os.path.join(args.out, 'vis.npy'), vis)
    print(f'[prep-uv] done: {N} 样例，可见率 {vis.mean():.3f}')


# ------------------------------------------------------------------ 训练（memmap）
def cmd_train_memmap(args):
    import torch
    import torch.nn as nn

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    with open(os.path.join(args.out, 'sids.json')) as f:
        sids = json.load(f)
    sample_of = np.load(os.path.join(args.out, 'sample_of.npy'))
    crops = np.load(os.path.join(args.out, 'crops.npy'), mmap_mode='r')
    meta = np.load(os.path.join(args.out, 'meta.npy'), mmap_mode='r')
    quat = np.load(os.path.join(args.out, 'quat.npy'), mmap_mode='r')
    has_uv = os.path.exists(os.path.join(args.out, 'uv.npy'))
    uvp = np.load(os.path.join(args.out, 'uv.npy'), mmap_mode='r') if has_uv else None
    vis = np.load(os.path.join(args.out, 'vis.npy'), mmap_mode='r') if has_uv else None
    N = len(sample_of)

    rng = np.random.default_rng(0)
    perm = rng.permutation(len(sids))
    n_val = min(max(4, int(len(sids) * 0.08)), max(1, len(sids) // 4))
    val_s = set(perm[:n_val].tolist())
    tr_idx = np.nonzero(~np.isin(sample_of, list(val_s)))[0]
    va_idx = np.nonzero(np.isin(sample_of, list(val_s)))[0]
    print(f'[perc_head] train {len(tr_idx)} / val {len(va_idx)} 样例，device {device}')

    net = build_model(torch, nn, args.dim).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs,
                                                       eta_min=args.lr * 0.01)
    best, best_ep, bad = 1e9, -1, 0
    hist = []

    def batches(idx):
        p = rng.permutation(len(idx))
        for j in range(0, len(p), args.examples_per_step):
            sel = np.sort(idx[p[j:j + args.examples_per_step]])
            yield (torch.from_numpy(crops[sel].astype(np.float32) / 255.0).to(device),
                   torch.from_numpy(meta[sel].astype(np.float32)).to(device),
                   torch.from_numpy(quat[sel].astype(np.float32)).to(device),
                   (torch.from_numpy(uvp[sel].astype(np.float32)).to(device) if has_uv else None),
                   (torch.from_numpy(vis[sel].astype(np.float32)).to(device) if has_uv else None))

    for ep in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        net.train()
        tr, nb = 0.0, 0
        for xb, mb, qb, ub, vb in batches(tr_idx):
            qp, up = net(xb, mb)
            loss = quat_cos_loss(qp, qb)
            if ub is not None:
                loss = loss + uv_loss(up, ub, vb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tr += float(loss)
            nb += 1
        sched.step()
        net.eval()
        vt, vd, vc = 0.0, 0.0, 0
        vuv, vn = 0.0, 0
        with torch.no_grad():
            for xb, mb, qb, ub, vb in batches(va_idx):
                qp, up = net(xb, mb)
                d = (qp * qb).sum(-1).abs().clamp(max=1.0)
                vt += float((1.0 - d).sum())
                vd += float(torch.rad2deg(2.0 * torch.arccos(d)).sum())
                vc += len(d)
                if ub is not None:
                    e = (up - ub).abs().sum(-1) * vb
                    vuv += float(e.sum())
                    vn += float(vb.sum())
        v_loss, v_deg = vt / max(vc, 1), vd / max(vc, 1)
        v_uv = vuv / max(vn, 1)
        el = time.perf_counter() - t0
        star = ''
        if v_loss < best:
            best, best_ep, bad = v_loss, ep, 0
            torch.save(dict(state_dict=net.state_dict(), dim=args.dim, epoch=ep,
                            val_deg=v_deg), os.path.join(args.out, 'best.pt'))
            star = ' *'
        else:
            bad += 1
        hist.append(dict(epoch=ep, train=tr / max(nb, 1), val=v_loss, val_deg=v_deg,
                         val_uv=v_uv, sec=el))
        print(f'ep {ep:3d} | lr {sched.get_last_lr()[0]:.2e} | train {tr / max(nb, 1):.4f} '
              f'| val {v_loss:.4f} ({v_deg:.2f}° 测地, uv {v_uv:.4f}) | {el:.0f}s{star}',
              flush=True)
        with open(os.path.join(args.out, 'history.json'), 'w') as f:
            json.dump(hist, f)
        if bad >= args.patience:
            print(f'[perc_head] 早停 ep {ep}（best ep {best_ep}, val {best:.4f}）')
            break
    print(f'[perc_head] 完成，best ep {best_ep}')


def cmd_apply(args):
    """把外观网络的朝向写进逐帧结果（位置/尺寸沿用几何路线那份），产出 perc4.npz。

    最终 P-1 管线 = **几何给位置/尺寸**（已知 0.12×edge）+ **外观给三维朝向**（本文件）。
    """
    import torch
    import torch.nn as nn

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    blob = torch.load(args.ckpt, map_location=device)
    net = build_model(torch, nn, blob.get('dim', 96)).to(device)
    net.load_state_dict(blob['state_dict'])
    net.eval()
    with open(os.path.join(args.perc, 'manifest.json'), encoding='utf-8') as f:
        sids = json.load(f)['sample_ids']
    if args.limit:
        sids = sids[:args.limit]
    rig = G.load_rig(args.perc)
    t0 = time.perf_counter()
    for si, sid in enumerate(sids):
        with np.load(os.path.join(args.perc, 'samples', sid, 'views.npz')) as z:
            img = z['img']
        with np.load(os.path.join(args.perc, 'samples', sid, 'seg.npz')) as z:
            obj = z['obj']
        with np.load(os.path.join(args.perc, 'samples', sid, args.base_name)) as z:
            pos, dims, ids = z['pos'], z['dims'], z['ids']
        T, V = obj.shape[0], obj.shape[1]

        C = np.zeros((T * len(ids), V, 4, CROP, CROP), np.float32)
        M = np.zeros((T * len(ids), V * 5), np.float32)
        for t in range(T):
            for k, bid in enumerate(ids):
                e = t * len(ids) + k
                for v in range(V):
                    c, m = crop_block(img[t, v], obj[t, v] == bid)
                    C[e, v] = c
                    M[e, v * 5:(v + 1) * 5] = m
        rv = np.zeros((T * len(ids), 3), np.float32)
        uv_pred = np.zeros((T * len(ids), V, 2), np.float32)
        with torch.no_grad():
            for j in range(0, len(C), 1024):
                qp, up = net(torch.from_numpy(C[j:j + 1024]).to(device),
                             torch.from_numpy(M[j:j + 1024]).to(device))
                qp = qp.cpu().numpy()
                uv_pred[j:j + 1024] = up.cpu().numpy()
                for e in range(len(qp)):
                    rv[j + e] = G.mat_to_rotvec(G.quat_to_mat(qp[e]))
        rv = rv.reshape(T, len(ids), 3)

        # ---- 位置：把预测的"长方体中心投影"三角化，替代被遮挡带偏的掩模质心
        from perceive_solve import ray_of_pixel, triangulate
        res = img.shape[-2]   # 注意是宽，不是通道数
        pos_new = pos.copy()
        for t in range(T):
            for k in range(len(ids)):
                e = t * len(ids) + k
                origins, dirs = [], []
                for v in range(V):
                    if M[e, v * 5 + 4] * res * res < MIN_AREA:     # 该视角没看到
                        continue
                    u, vv = uv_pred[e, v] * res
                    dirs.append(ray_of_pixel(u, vv, rig, v))
                    origins.append(rig['pos'][v])
                if len(origins) >= 2:
                    pos_new[t, k] = triangulate(origins, dirs)

        np.savez_compressed(os.path.join(args.perc, 'samples', sid, args.perc_name),
                            pos=pos_new, rotvec=rv, yaw=rv[..., 2], dims=dims, ids=ids)
        if (si + 1) % 20 == 0:
            el = time.perf_counter() - t0
            print(f'[apply] {si + 1}/{len(sids)} {el:.0f}s '
                  f'eta={el / (si + 1) * (len(sids) - si - 1):.0f}s', flush=True)
    print(f'[apply] done in {time.perf_counter() - t0:.0f}s → {args.perc_name}')


# ------------------------------------------------------------------ 模型
def build_model(torch, nn, d=96):
    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.enc = nn.Sequential(
                nn.Conv2d(4, 16, 3, 2, 1), nn.BatchNorm2d(16), nn.ReLU(inplace=True),
                nn.Conv2d(16, 32, 3, 2, 1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
                nn.Conv2d(32, 48, 3, 2, 1), nn.BatchNorm2d(48), nn.ReLU(inplace=True),
                nn.AdaptiveAvgPool2d(2))
            self.emb = nn.Linear(48 * 4, d)
            self.fuse = nn.Sequential(nn.Linear(5 * d + 25, 192), nn.ReLU(inplace=True),
                                      nn.Dropout(0.1),
                                      nn.Linear(192, 96), nn.ReLU(inplace=True),
                                      nn.Linear(96, 4 + 10))     # 4=四元数, 10=5视角×2 的 uv 偏移
            for m in self.modules():
                if isinstance(m, nn.Conv2d):
                    nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')

        def forward(self, crops, meta):
            B, V = crops.shape[0], crops.shape[1]
            x = crops.reshape(B * V, 4, CROP, CROP)
            x = self.emb(self.enc(x).flatten(1)).reshape(B, V * d)
            out = self.fuse(torch.cat([x, meta], 1))
            q = out[:, :4]
            q = q / q.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            # uv 预测 = 掩模质心 + 学到的偏移（回归"长方体中心的投影"而不是质心）
            idx = [i for v in range(V) for i in (v * 5, v * 5 + 1)]   # 交错取 (u,v)
            base = meta[:, idx].reshape(B, V, 2)
            uv = base + out[:, 4:].reshape(B, V, 2)
            return q, uv

    return Net()


def quat_cos_loss(qp, qg):
    """1 − |<qp, qg>|：测地余弦损失，天然处理四元数的双覆盖。"""
    return (1.0 - (qp * qg).sum(-1).abs()).mean()


def uv_loss(uv_p, uv_g, vis, w=0.5):
    """UV_W：只对"该视角真的看得见"的样例算 L1。"""
    d = (uv_p - uv_g).abs().sum(-1)                     # [B,V]
    return w * (d * vis).sum() / vis.sum().clamp(min=1.0)


# ------------------------------------------------------------------ 训练
def cmd_train(args):
    import torch
    import torch.nn as nn

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    with open(os.path.join(args.perc, 'manifest.json'), encoding='utf-8') as f:
        sids = json.load(f)['sample_ids']
    if args.limit:
        sids = sids[:args.limit]
    rng = np.random.default_rng(0)
    rng.shuffle(sids)
    n_val = min(max(4, int(len(sids) * 0.08)), max(1, len(sids) // 4))
    val_sids, train_sids = sids[:n_val], sids[n_val:]
    print(f'[perc_head] train {len(train_sids)} / val {len(val_sids)}  device {device}')

    net = build_model(torch, nn, args.dim).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs,
                                                       eta_min=args.lr * 0.01)
    best, best_ep, bad = 1e9, -1, 0
    os.makedirs(args.out, exist_ok=True)
    hist = []
    for ep in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        net.train()
        order = list(train_sids)
        rng.shuffle(order)
        tr_loss, nb = 0.0, 0
        for si in range(0, len(order), args.samples_per_batch):
            batch = order[si:si + args.samples_per_batch]
            C, M, Q = [], [], []
            for sid in batch:
                c, m, q, _u, _v, _ = sample_examples(args.perc, sid)
                C.append(c)
                M.append(m)
                Q.append(q)
            crops = torch.from_numpy(np.concatenate(C)).to(device)
            meta = torch.from_numpy(np.concatenate(M)).to(device)
            qg = torch.from_numpy(np.concatenate(Q)).to(device)
            for j in range(0, len(crops), args.examples_per_step):
                qp, _up = net(crops[j:j + args.examples_per_step],
                              meta[j:j + args.examples_per_step])
                loss = quat_cos_loss(qp, qg[j:j + args.examples_per_step])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                tr_loss += float(loss)
                nb += 1
        sched.step()
        v_loss, v_deg = evaluate_quat(net, args.perc, val_sids, device, torch)
        el = time.perf_counter() - t0
        star = ''
        if v_loss < best:
            best, best_ep, bad = v_loss, ep, 0
            torch.save(dict(state_dict=net.state_dict(), dim=args.dim,
                            epoch=ep, val_deg=v_deg), os.path.join(args.out, 'best.pt'))
            star = ' *'
        else:
            bad += 1
        hist.append(dict(epoch=ep, train=tr_loss / max(nb, 1), val=v_loss,
                         val_deg=v_deg, sec=el))
        print(f'ep {ep:3d} | lr {sched.get_last_lr()[0]:.2e} | train {tr_loss / max(nb, 1):.4f} '
              f'| val {v_loss:.4f} ({v_deg:.2f}° 测地) | {el:.0f}s{star}', flush=True)
        with open(os.path.join(args.out, 'history.json'), 'w') as f:
            json.dump(hist, f)
        if bad >= args.patience:
            print(f'[perc_head] 早停于 ep {ep}（best ep {best_ep}, val {best:.4f}）')
            break
    print(f'[perc_head] 完成，best ep {best_ep}，best.pt 在 {args.out}')


def evaluate_quat(net, perc, sids, device, torch):
    """返回 (平均余弦损失, 平均测地误差°)。"""
    net.eval()
    tot, deg, cnt = 0.0, 0.0, 0
    with torch.no_grad():
        for sid in sids:
            c, m, q, _u, _v, _ = sample_examples(perc, sid)
            qp, _up = net(torch.from_numpy(c).to(device), torch.from_numpy(m).to(device))
            qg = torch.from_numpy(q).to(device)
            d = (qp * qg).sum(-1).abs().clamp(max=1.0)
            tot += float((1.0 - d).sum())
            deg += float(torch.rad2deg(2.0 * torch.arccos(d)).sum())
            cnt += len(d)
    return tot / max(cnt, 1), deg / max(cnt, 1)


def cmd_eval(args):
    import torch
    import torch.nn as nn

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    blob = torch.load(args.ckpt, map_location=device)
    net = build_model(torch, nn, blob.get('dim', 96)).to(device)
    net.load_state_dict(blob['state_dict'])
    net.eval()
    with open(os.path.join(args.perc, 'manifest.json'), encoding='utf-8') as f:
        sids = json.load(f)['sample_ids'][:args.limit or None]

    def geodesic(qa, qb):
        d = np.abs(np.sum(qa * qb, -1)).clip(0, 1)
        return np.degrees(2 * np.arccos(d))

    errs, base, areas = [], [], []
    pos_err, pos_base = [], []
    from perceive_solve import ray_of_pixel, triangulate
    rig = G.load_rig(args.perc)
    with torch.no_grad():
        for sid in sids:
            with np.load(os.path.join(args.perc, 'samples', sid, 'views.npz')) as z:
                img = z['img']
            with np.load(os.path.join(args.perc, 'samples', sid, 'seg.npz')) as z:
                obj = z['obj']
            with np.load(os.path.join(args.perc, 'samples', sid, 'labels.npz')) as z:
                rv, ids, gpos = z['rotvec'], z['ids'], z['pos']
            T, V, n = obj.shape[0], obj.shape[1], len(ids)
            res = img.shape[-2]   # 注意是宽，不是通道数
            for t in range(T):
                for k, bid in enumerate(ids):
                    C, M = [], []
                    for v in range(V):
                        c, m = crop_block(img[t, v], obj[t, v] == bid)
                        C.append(c)
                        M.append(m)
                    qp, up = net(torch.from_numpy(np.stack(C)[None]).to(device),
                                 torch.from_numpy(np.concatenate(M)[None]).to(device))
                    qp, up = qp[0].cpu().numpy(), up[0].cpu().numpy()
                    qg = G.mat_to_quat(G.rotvec_to_mat(rv[t, k]))
                    errs.append(geodesic(qp, qg))
                    # 纯 yaw 基线：只保留真值的 yaw（= 我们的几何路线的上限）
                    yaw = rv[t, k][2]
                    base.append(geodesic(G.mat_to_quat(G.rotvec_to_mat(G.yaw_to_rotvec(yaw))), qg))
                    areas.append(float((obj[t, 0] == bid).sum()))
                    # ---- 位置：预测 uv → 三角化，对比质心三角化
                    e = gpos[t, k].min()
                    for tag, uvsel in (('pred', 'pred'), ('centroid', 'cent')):
                        origins, dirs = [], []
                        for v in range(V):
                            if M[v][4] * res * res < MIN_AREA:
                                continue
                            if uvsel == 'pred':
                                u, vv = up[v] * res
                            else:
                                ys, xs = np.nonzero(obj[t, v] == bid)
                                u, vv = xs.mean(), ys.mean()
                            dirs.append(ray_of_pixel(u, vv, rig, v))
                            origins.append(rig['pos'][v])
                        if len(origins) >= 2:
                            p = triangulate(origins, dirs)
                            d = float(np.linalg.norm(p - gpos[t, k]) / e)
                            (pos_err if tag == 'pred' else pos_base).append(d)
    errs, base = np.array(errs), np.array(base)
    print(f'样例 {len(errs)}（来自 {len(sids)} 个样本）')
    for name, a in (('纯 yaw 基线（只有 yaw 是真值）', base), ('外观网络', errs)):
        print(f'  {name}: 中位 {np.median(a):.2f}°  p90 {np.percentile(a, 90):.2f}°  '
              f'p99 {np.percentile(a, 99):.2f}°  最大 {a.max():.1f}°')
    # 按"是否真的在转"分桶
    big = base > 15.0
    if big.any():
        print(f'  其中"真的在转"的样例（纯 yaw 误差 >15°）{int(big.sum())} 个：')
        print(f'    纯 yaw 中位 {np.median(base[big]):.1f}° → 外观网络 {np.median(errs[big]):.1f}°')
    ok = ~big
    print(f'  其中基本不转的 {int(ok.sum())} 个：纯 yaw {np.median(base[ok]):.2f}° → '
          f'外观 {np.median(errs[ok]):.2f}°')
    if pos_err:
        pe, pb = np.array(pos_err), np.array(pos_base)
        print(f'位置误差 / 最短边（{len(pe)} 块次）：')
        print(f'  掩模质心三角化 : 中位 {np.median(pb):.4f}  p90 {np.percentile(pb, 90):.4f}')
        print(f'  外观网络投影中心: 中位 {np.median(pe):.4f}  p90 {np.percentile(pe, 90):.4f}')


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='mode', required=True)

    p1 = sub.add_parser('labels')
    p1.add_argument('--perc', required=True)
    p1.add_argument('--data', required=True)

    p2 = sub.add_parser('prep')
    p2.add_argument('--perc', required=True)
    p2.add_argument('--out', required=True)
    p2.add_argument('--limit', type=int, default=0)

    p3 = sub.add_parser('fit')
    p3.add_argument('--out', required=True, help='prep 的输出目录（含 memmap）')
    p3.add_argument('--epochs', type=int, default=60)
    p3.add_argument('--patience', type=int, default=12)
    p3.add_argument('--lr', type=float, default=1e-3)
    p3.add_argument('--dim', type=int, default=96)
    p3.add_argument('--seed', type=int, default=0)
    p3.add_argument('--examples-per-step', type=int, default=512)

    p4 = sub.add_parser('train')
    p4.add_argument('--perc', required=True)
    p4.add_argument('--out', required=True)
    p4.add_argument('--epochs', type=int, default=40)
    p4.add_argument('--patience', type=int, default=8)
    p4.add_argument('--lr', type=float, default=1e-3)
    p4.add_argument('--dim', type=int, default=96)
    p4.add_argument('--seed', type=int, default=0)
    p4.add_argument('--limit', type=int, default=0, help='只用前 N 个样本（冒烟测试）')
    p4.add_argument('--samples-per-batch', type=int, default=6)
    p4.add_argument('--examples-per-step', type=int, default=256)

    p5 = sub.add_parser('eval')
    p5.add_argument('--perc', required=True)
    p5.add_argument('--ckpt', required=True)
    p5.add_argument('--limit', type=int, default=60)

    p6 = sub.add_parser('apply')
    p6.add_argument('--perc', required=True)
    p6.add_argument('--ckpt', required=True)
    p6.add_argument('--perc-name', default='perc4.npz')
    p6.add_argument('--base-name', default='perc2.npz',
                    help='位置/尺寸来自这份（几何路线的最佳版本）')
    p6.add_argument('--limit', type=int, default=0)

    p7 = sub.add_parser('prep-uv')
    p7.add_argument('--perc', required=True)
    p7.add_argument('--out', required=True, help='与 prep 相同的输出目录（只写 uv.npy/vis.npy）')
    p7.add_argument('--limit', type=int, default=0)

    args = ap.parse_args()
    if args.mode == 'labels':
        cmd_labels(args)
    elif args.mode == 'prep':
        cmd_prep(args)
    elif args.mode == 'prep-uv':
        cmd_prep_uv(args)
    elif args.mode == 'fit':
        cmd_train_memmap(args)
    elif args.mode == 'train':
        cmd_train(args)
    elif args.mode == 'apply':
        cmd_apply(args)
    else:
        cmd_eval(args)


if __name__ == '__main__':
    main()
