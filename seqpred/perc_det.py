"""perc_det.py —— 真检测器（第一版）：从 RGB 直接出**实例掩模 + 每块位置**。

## 为什么这样设计

检测的难点是"哪块像素属于哪一块"（= 实例化 + 跨视角/跨帧对应），不是前景分割。
所以不预测"槽位编号"（编号跨样本没有意义），而是让网络对**每个像素**回归
**它所属块的三维中心 (X,Y,Z)**：

    RGB → [fg_logit, X, Y, Z]

好处是**对应关系是免费的**：同一个块在 5 个视角、13 帧里的像素，预测出来的三维中心
本来就落在同一个点附近，所以"聚类 = 实例化 + 跨视角匹配"一步做完，不需要匈牙利匹配，
也不需要追踪器（帧间用最近邻连一下就行）。这是"实例中心回归"那一族做法。

## 训练标签从哪来

`seg.npz` 里每个像素的块编号 + `labels.npz` 里每块的 GT 位置 → 查表就得到每像素的中心。
**训练时用 oracle 掩模当标签是正当的**（这就是合成数据的意义）；推理时完全不碰它。

## 三个模式

    python perc_det.py train  --perc <训练集目录> --out <run 目录>
    python perc_det.py predict --perc <测试集目录> --ckpt <run>/best.pt --seg-name seg_det.npz
    python perc_det.py eval   --perc <测试集目录> --seg-name seg_det.npz
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

RES = 160             # 网络工作分辨率（原图 320，降一半）
FRAMES = (0, 3, 6, 9, 12)   # 训练只用这 5 帧（13 帧全用太贵，位置在帧间是连续的）
Z_REF = 1.5           # z 归一化尺度（米），现有数据最高塔 1.53 m
NBINS = 16            # z 分成多少 bin（**分类**目标，不是回归）
FG_THR = 0.5
CLUSTER_TAU = 0.035   # 3D 中心聚类阈值（米）


# ------------------------------------------------------------------ 数据
def load_sample(perc, sid, frames=None):
    with np.load(os.path.join(perc, 'samples', sid, 'views.npz')) as z:
        img = z['img']                       # [T,5,H,W,3]
    with np.load(os.path.join(perc, 'samples', sid, 'seg.npz')) as z:
        obj = z['obj']                       # [T,5,H,W] 块编号（训练标签）
    with np.load(os.path.join(perc, 'samples', sid, 'labels.npz')) as z:
        pos, ids = z['pos'], z['ids']        # [T,n,3], [n]
    if frames is not None:
        img, obj, pos = img[list(frames)], obj[list(frames)], pos[list(frames)]
    return img, obj, pos, ids


def to_target(obj_tv, pos_t, ids, res=RES):
    """[5,H,W] 编号 + [n,3] 位置 → [5,2,res,res] 目标 (fg, z_norm)。

    **只回归 z（块中心高度）而不是三维 XYZ**：实测 XYZ 那一版学不动（xyz L1 卡在 0.13 m，
    预测基本贴着均值），原因是"从一张图回归绝对世界坐标"动态范围太大、又有 3 个耦合通道；
    而我们这些塔是**竖直堆叠**的，实例之间的主要区分量就是高度。
    z_norm = z / Z_REF，Z_REF 取 1.5 m（现有数据最高塔 1.53 m）。
    """
    import cv2

    V, H, W = obj_tv.shape
    out = np.zeros((V, 2, res, res), np.float32)
    lut = np.zeros((256,), np.float32)
    for k, bid in enumerate(ids):
        if 0 < int(bid) < 256:
            # z → bin 索引。**分类而不是回归**：L1 回归会被平滑成"区域均值"，
            # 实测 z L1 卡在 0.10（≈0.15 m）就是被这样糊住的。
            lut[int(bid)] = min(NBINS - 1, int(np.clip(pos_t[k][2] / Z_REF, 0, 0.999) * NBINS))
    for v in range(V):
        o = obj_tv[v]
        fg = (o > 0).astype(np.float32)
        z = lut[np.clip(o, 0, 255)] * fg
        base = np.stack([fg, z], 0)
        small = np.stack([cv2.resize(base[c], (res, res), interpolation=cv2.INTER_AREA)
                          for c in range(2)], 0)
        small[0] = (small[0] > 0.5).astype(np.float32)
        out[v] = small
    return out


def to_input(img_tv, res=RES):
    """[5,H,W,3] uint8 → [5,3,res,res] float。"""
    import cv2

    V = img_tv.shape[0]
    out = np.zeros((V, 3, res, res), np.float32)
    for v in range(V):
        out[v] = cv2.resize(img_tv[v], (res, res), interpolation=cv2.INTER_AREA).transpose(2, 0, 1)
    return out / 255.0


# ------------------------------------------------------------------ 模型
def build_model(torch, nn, base=24):
    def blk(i, o):
        return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                             nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True))

    class UNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.e1 = blk(3, base)                  # res
            self.e2 = blk(base, base * 2)           # res/2
            self.e3 = blk(base * 2, base * 4)       # res/4（瓶颈 40×40，别更小：
            self.pool = nn.MaxPool2d(2)             # 再降一层 0.1 m 的块就只剩 0.6 像素）
            self.up3 = nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2)
            self.d3 = blk(base * 4, base * 2)
            self.up2 = nn.ConvTranspose2d(base * 2, base, 2, stride=2)
            self.d2 = blk(base * 2, base)
            self.head = nn.Conv2d(base, 1 + NBINS, 1)

        def forward(self, x):
            e1 = self.e1(x)
            e2 = self.e2(self.pool(e1))
            e3 = self.e3(self.pool(e2))
            d3 = self.d3(torch.cat([self.up3(e3), e2], 1))
            d2 = self.d2(torch.cat([self.up2(d3), e1], 1))
            return self.head(d2)                       # [B,1+NBINS,H,W]

    return UNet()


def loss_fn(torch, out, tgt, pos_weight=8.0):
    """fg 用 BCE(pos_weight)+Dice；z 用**交叉熵**（把 z 分成 NBINS 个 bin）。

    前景只占 ~3.5% 像素，纯 BCE 会塌成"全背景"（实测 fg IoU = 0），必须加权 + Dice。
    z 用分类而不是 L1 回归：L1 回归会被 CNN 平滑成"区域均值"，实测卡在 0.10 降不下去。
    """
    F = torch.nn.functional
    fg_logit = out[:, 0]
    fg = tgt[:, 0]
    bce = F.binary_cross_entropy_with_logits(
        fg_logit, fg, pos_weight=torch.as_tensor(pos_weight, device=fg.device))
    p = torch.sigmoid(fg_logit)
    dice = 1.0 - (2 * (p * fg).sum() + 1.0) / (p.sum() + fg.sum() + 1.0)
    w = fg.clamp(min=0)
    logp = F.log_softmax(out[:, 1:], dim=1)                    # [B,NBINS,H,W]
    idx = tgt[:, 1:2].long().clamp(0, NBINS - 1)               # [B,1,H,W]
    ce = -(logp.gather(1, idx).squeeze(1) * w).sum() / w.sum().clamp(min=1.0)
    return bce + dice + 2.0 * ce


# ------------------------------------------------------------------ 训练
def cmd_train(args):
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, IterableDataset

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    with open(os.path.join(args.perc, 'manifest.json'), encoding='utf-8') as f:
        sids = json.load(f)['sample_ids']
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(sids))
    n_val = max(6, int(len(sids) * 0.08))
    val_sids = [sids[i] for i in perm[:n_val]]
    train_sids = [sids[i] for i in perm[n_val:]]
    print(f'[perc_det] train {len(train_sids)} / val {len(val_sids)} 样本，'
          f'{len(FRAMES)} 帧 × 5 视角，{RES}px，device {device}')

    class DS(IterableDataset):
        def __init__(self, ids_, shuffle, seed):
            self.ids = list(ids_)
            self.shuffle = shuffle
            self.seed = seed

        def __iter__(self):
            order = list(self.ids)
            if self.shuffle:
                np.random.default_rng(self.seed).shuffle(order)
            for sid in order:
                try:
                    img, obj, pos, ids = load_sample(args.perc, sid, FRAMES)
                except Exception as e:
                    print(f'[skip] {sid}: {e}', flush=True)
                    continue
                for t in range(len(FRAMES)):
                    tgt = to_target(obj[t], pos[t], ids)
                    inp = to_input(img[t])
                    for v in range(5):
                        yield (torch.from_numpy(inp[v]),
                               torch.from_numpy(tgt[v]))

    net = build_model(torch, nn, args.base).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr, weight_decay=1e-4)
    tr_dl = DataLoader(DS(train_sids, True, args.seed), batch_size=args.batch,
                       num_workers=args.workers, drop_last=True, persistent_workers=args.workers > 0)
    va_dl = DataLoader(DS(val_sids, False, 0), batch_size=args.batch,
                       num_workers=max(1, args.workers // 2))
    steps_per_ep = args.steps or len(tr_dl)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs * steps_per_ep,
                                                       eta_min=args.lr * 0.02)
    os.makedirs(args.out, exist_ok=True)
    best, best_ep, bad = 1e9, -1, 0
    hist = []
    for ep in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        net.train()
        tr, nb = 0.0, 0
        it = iter(tr_dl)
        for _ in range(steps_per_ep):
            try:
                xb, tb = next(it)
            except StopIteration:
                it = iter(tr_dl)
                xb, tb = next(it)
            xb, tb = xb.to(device), tb.to(device)
            out = net(xb)
            loss = loss_fn(torch, out, tb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tr += float(loss)
            nb += 1
        net.eval()
        vt, vn, v_xyz, v_iou, vnb = 0.0, 0, 0.0, 0.0, 0
        with torch.no_grad():
            for xb, tb in va_dl:
                xb, tb = xb.to(device), tb.to(device)
                out = net(xb)
                vt += float(loss_fn(torch, out, tb)) * len(xb)
                vn += len(xb)
                w = tb[:, 0].clamp(min=0)
                v_xyz += float((-torch.nn.functional.log_softmax(out[:, 1:], 1).gather(
                    1, tb[:, 1:2].long().clamp(0, NBINS - 1)).squeeze(1) * w).sum()
                    / w.sum().clamp(min=1.0))
                pf = (out[:, 0] > 0).float()
                v_iou += float(((pf * tb[:, 0]).sum() / (pf + tb[:, 0] - pf * tb[:, 0]).sum().clamp(min=1.0)))
                vnb += 1
        v_loss = vt / max(vn, 1)
        el = time.perf_counter() - t0
        star = ''
        if v_loss < best:
            best, best_ep, bad = v_loss, ep, 0
            torch.save(dict(state_dict=net.state_dict(), base=args.base, epoch=ep,
                            res=RES), os.path.join(args.out, 'best.pt'))
            star = ' *'
        else:
            bad += 1
        hist.append(dict(epoch=ep, train=tr / max(nb, 1), val=v_loss, sec=el))
        print(f'ep {ep:3d} | train {tr / max(nb, 1):.4f} | val {v_loss:.4f} '
              f'| fg IoU {v_iou / max(vnb, 1):.3f} | xyz L1 {v_xyz / max(vnb, 1):.4f} '
              f'| {el:.0f}s{star}', flush=True)
        with open(os.path.join(args.out, 'history.json'), 'w') as f:
            json.dump(hist, f)
        if bad >= args.patience:
            print(f'[perc_det] 早停 ep {ep}（best ep {best_ep}, val {best:.4f}）')
            break
    print(f'[perc_det] 完成，best ep {best_ep}')


# ------------------------------------------------------------------ 推理
def predict_view(net, torch, img_v, res=RES):
    """单张图 → (fg 概率 [res,res], 中心 [3,res,res])。"""
    x = torch.from_numpy(to_input(img_v[None], res))
    with torch.no_grad():
        out = net(x)
    out = out[0].cpu().numpy()
    fg = 1.0 / (1.0 + np.exp(-out[0]))
    return fg, out[1:]


def cluster_centers(centers, tau=CLUSTER_TAU, max_k=16):
    """一帧内所有视角的 fg 像素，按预测的三维中心做"种子+吸收"聚类。"""
    order = np.argsort(-centers[:, 3])
    centers = centers[order]
    used = np.zeros(len(centers), bool)
    assign = np.full(len(centers), -1, np.int16)
    k = 0
    for i in range(len(centers)):
        if used[i] or k >= max_k:
            continue
        d = np.linalg.norm(centers[:, :3] - centers[i, :3], axis=1)
        sel = (~used) & (d < tau)
        if sel.sum() < 30:            # 太小的簇不要（多半是噪声）
            used[i] = True
            continue
        assign[sel] = k
        used |= sel
        k += 1
    return assign, centers


def cmd_predict(args):
    import torch
    import torch.nn as nn
    import cv2

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    blob = torch.load(args.ckpt, map_location=device)
    net = build_model(torch, nn, blob.get('base', 24)).to(device).eval()
    net.load_state_dict(blob['state_dict'])
    with open(os.path.join(args.perc, 'manifest.json'), encoding='utf-8') as f:
        sids = json.load(f)['sample_ids']
    if args.limit:
        sids = sids[:args.limit]
    t0 = time.perf_counter()
    tot_blocks, tot_gt = 0, 0
    for si, sid in enumerate(sids):
        with np.load(os.path.join(args.perc, 'samples', sid, 'views.npz')) as z:
            img = z['img']
        T, V, H, W = img.shape[0], img.shape[1], img.shape[2], img.shape[3]
        out_ids = np.zeros((T, V, H, W), np.int16)
        for t in range(T):
            rows = []
            for v in range(V):
                fg, ctr = predict_view(net, torch, img[t, v])
                ys, xs = np.nonzero(fg > FG_THR)
                if len(xs) == 0:
                    continue
                c = np.stack([ctr[0][ys, xs], ctr[1][ys, xs], ctr[2][ys, xs], fg[ys, xs]], 1)
                rows.append((v, xs, ys, c))
            if not rows:
                continue
            allc = np.concatenate([r[3] for r in rows])
            assign, cen_sorted = cluster_centers(allc, args.tau)
            off = 0
            for (v, xs, ys, c) in rows:
                a = assign[off:off + len(c)]
                off += len(c)
                m = np.zeros((RES, RES), np.int16)
                ok = a >= 0
                m[ys[ok], xs[ok]] = (a[ok] + 1).astype(np.int16)
                lab = cv2.resize(m.astype(np.float32), (W, H), interpolation=cv2.INTER_NEAREST)
                out_ids[t, v] = lab.astype(np.int16)
        np.savez_compressed(os.path.join(args.perc, 'samples', sid, args.seg_name), obj=out_ids)
        with np.load(os.path.join(args.perc, 'samples', sid, 'labels.npz')) as z:
            tot_gt += len(z['ids'])
        tot_blocks += int(out_ids[0].max())
        if (si + 1) % 20 == 0:
            el = time.perf_counter() - t0
            print(f'[predict] {si + 1}/{len(sids)} {el:.0f}s '
                  f'eta={el / (si + 1) * (len(sids) - si - 1):.0f}s', flush=True)
    print(f'[predict] done in {time.perf_counter() - t0:.0f}s → {args.seg_name}；'
          f'frame0 检出块数合计 {tot_blocks} / GT {tot_gt}')


# ------------------------------------------------------------------ 评测
def cmd_eval(args):
    """只看检测环节：块数对不对 + 实例掩模 IoU。"""
    from scipy.optimize import linear_sum_assignment

    with open(os.path.join(args.perc, 'manifest.json'), encoding='utf-8') as f:
        sids = json.load(f)['sample_ids']
    if args.limit:
        sids = sids[:args.limit]
    n_gt, n_det, ious = [], [], []
    for sid in sids:
        with np.load(os.path.join(args.perc, 'samples', sid, 'seg.npz')) as z:
            gt = z['obj']
        with np.load(os.path.join(args.perc, 'samples', sid, args.seg_name)) as z:
            det = z['obj']
        with np.load(os.path.join(args.perc, 'samples', sid, 'labels.npz')) as z:
            ids = z['ids']
        for t in (0, len(gt) - 1):
            labs = [int(x) for x in np.unique(det[t]) if x > 0]
            n_gt.append(len(ids))
            n_det.append(len(labs))
            if not labs:
                ious.extend([0.0] * len(ids))
                continue
            # 代价 = 1 − 在 5 个视角上取并集的 IoU
            C = np.zeros((len(ids), len(labs)))
            for i, bid in enumerate(ids):
                for j, lab in enumerate(labs):
                    inter = union = 0
                    for v in range(gt.shape[1]):
                        a = gt[t, v] == bid
                        b = det[t, v] == lab
                        inter += int((a & b).sum())
                        union += int((a | b).sum())
                    C[i, j] = 1.0 - inter / max(union, 1)
            ri, ci = linear_sum_assignment(C)
            ious.extend([1.0 - C[r, c] for r, c in zip(ri, ci)])
    n_gt, n_det = np.array(n_gt), np.array(n_det)
    ious = np.array(ious) if ious else np.array([0.0])
    print(f'样本 {len(sids)}（帧 0 与末帧各算一次，共 {len(n_gt)} 次）')
    print(f'  块数：GT 平均 {n_gt.mean():.2f}，检出平均 {n_det.mean():.2f}，'
          f'完全一致 {(n_gt == n_det).mean() * 100:.1f}%')
    print(f'  实例 IoU：中位 {np.median(ious):.3f}  p10 {np.percentile(ious, 10):.3f}  '
          f'完全没匹配上(<0.1) 的比例 {(ious < 0.1).mean() * 100:.1f}%')


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='mode', required=True)
    p1 = sub.add_parser('train')
    p1.add_argument('--perc', required=True)
    p1.add_argument('--out', required=True)
    p1.add_argument('--epochs', type=int, default=25)
    p1.add_argument('--patience', type=int, default=6)
    p1.add_argument('--batch', type=int, default=16)
    p1.add_argument('--lr', type=float, default=1e-3)
    p1.add_argument('--base', type=int, default=24)
    p1.add_argument('--seed', type=int, default=0)
    p1.add_argument('--steps', type=int, default=0, help='每 epoch 步数（0=按数据量）')
    p1.add_argument('--workers', type=int, default=6)
    p2 = sub.add_parser('predict')
    p2.add_argument('--perc', required=True)
    p2.add_argument('--ckpt', required=True)
    p2.add_argument('--seg-name', default='seg_det.npz')
    p2.add_argument('--tau', type=float, default=CLUSTER_TAU)
    p2.add_argument('--limit', type=int, default=0)
    p3 = sub.add_parser('eval')
    p3.add_argument('--perc', required=True)
    p3.add_argument('--seg-name', default='seg_det.npz')
    p3.add_argument('--limit', type=int, default=60)
    args = ap.parse_args()
    if args.mode == 'train':
        cmd_train(args)
    elif args.mode == 'predict':
        cmd_predict(args)
    else:
        cmd_eval(args)


if __name__ == '__main__':
    main()
