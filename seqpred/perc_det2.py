"""perc_det2.py —— 真检测器 v2（路线 A）：**每块一个 query 的多视角实例分割**。

v1 的教训（见 `PLAN_perceived_IO.md` §7.12）：让每个像素回归"我属于哪一块"的标签值
（XYZ / z）学不动，因为回归目标会被 CNN 平滑成"区域均值"。于是换成目标检测/分割那一族：

    K 个 query（K=12 ≥ 最大块数）
      每个 query 在**5 个视角的联合特征**上做 cross-attention
      → 输出一个 objectness 分数 + **每个视角一张 mask**

关键好处：**query 编号就是实例编号，而且天生跨视角一致**——对应关系不再需要匈牙利匹配，
因为所有视角共用同一批 query。帧与帧之间用可见掩模的最邻近位置连一下即可。

训练：Hungarian 把 K 个 query 和该帧的 n 个 GT 块对上（只看"在该视角真的可见"的部分），
mask 用 BCE、objectness 用 CE。GT 掩模来自 MuJoCo（合成数据的意义），推理时完全不碰。
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

RES = 192             # 网络输入分辨率（128 太小：0.1 m 的块只占 ~30 px）
STRIDE = 4            # 特征图 stride
NQ = 12               # query 数（= 最大块数）
FRAMES = (0, 4, 8, 12)
VIS_PX = 30           # 在 RES 分辨率下，块至少占这么多像素才算"这个视角看得见"


# ------------------------------------------------------------------ 数据
def load_sample(perc, sid, frames=None):
    with np.load(os.path.join(perc, 'samples', sid, 'views.npz')) as z:
        img = z['img']                       # [T,5,H,W,3]
    with np.load(os.path.join(perc, 'samples', sid, 'seg.npz')) as z:
        obj = z['obj']                       # [T,5,H,W]
    T = img.shape[0]
    if frames is not None:
        fr = [f for f in frames if f < T] or [0]
        img, obj = img[fr], obj[fr]
    return img, obj


def to_input(img_tv, res=RES):
    import cv2
    V = img_tv.shape[0]
    out = np.zeros((V, 3, res, res), np.float32)
    for v in range(V):
        out[v] = cv2.resize(img_tv[v], (res, res), interpolation=cv2.INTER_AREA).transpose(2, 0, 1)
    return out / 255.0


def to_gt(obj_tv, res=RES, stride=STRIDE):
    """[5,H,W] 编号 → (实例掩模 [5,K,H/s,W/s] float, 可见性 [5,K] bool, n)"""
    import cv2
    V, H, W = obj_tv.shape
    hs, ws = res // stride, res // stride
    ids = [int(x) for x in np.unique(obj_tv) if x > 0]
    ids.sort()
    n = min(len(ids), NQ)
    masks = np.zeros((V, NQ, hs, ws), np.float32)
    vis = np.zeros((V, NQ), bool)
    for v in range(V):
        o = obj_tv[v]
        for k, bid in enumerate(ids[:n]):
            m = (o == bid).astype(np.float32)
            small = cv2.resize(m, (res, res), interpolation=cv2.INTER_AREA)
            small = cv2.resize(small, (ws, hs), interpolation=cv2.INTER_AREA)
            masks[v, k] = (small > 0.5).astype(np.float32)
            vis[v, k] = masks[v, k].sum() >= VIS_PX / (stride * stride)
    return masks, vis, n


# ------------------------------------------------------------------ 模型
def build_model(torch, nn, dim=128, nq=NQ):
    import math

    def conv_bn(i, o, k=3, s=1):
        return nn.Sequential(nn.Conv2d(i, o, k, s, k // 2), nn.BatchNorm2d(o), nn.ReLU(inplace=True))

    class Det(nn.Module):
        def __init__(self):
            super().__init__()
            self.stem = nn.Sequential(conv_bn(3, 32, 3, 2),      # /2
                                      conv_bn(32, 64),            # /2
                                      conv_bn(64, 64, 3, 2),      # /4
                                      conv_bn(64, dim))
            self.pos = nn.Parameter(torch.randn(1, dim, 1, 1) * 0.02)
            self.query = nn.Parameter(torch.randn(nq, dim) * 0.02)
            self.attn1 = nn.MultiheadAttention(dim, 4, batch_first=True)
            self.ff = nn.Sequential(nn.Linear(dim, dim * 2), nn.ReLU(inplace=True),
                                    nn.Linear(dim * 2, dim))
            self.norm1 = nn.LayerNorm(dim)
            self.norm2 = nn.LayerNorm(dim)
            self.score = nn.Linear(dim, 1)
            self.fg_head = nn.Conv2d(dim, 1, 1)      # 辅助头：前景分割（v1 证明这个很容易学）

        def forward(self, x):
            """x [B,V,3,H,W] → (mask_logits, scores, fg_logit [B,V,h,w])"""
            B, V = x.shape[0], x.shape[1]
            f = self.stem(x.reshape(B * V, *x.shape[2:])) + self.pos      # [B*V,dim,h,w]
            _, d, h, w = f.shape
            tokens = f.flatten(2).transpose(1, 2)                          # [B*V,hw,d]
            q = self.query.unsqueeze(0).expand(B * V, -1, -1)              # [B*V,K,d]
            a, _ = self.attn1(q, tokens, tokens)
            q = self.norm1(q + a)
            q = self.norm2(q + self.ff(q))                                 # [B*V,K,d]
            q = q.reshape(B, V, nq, d)
            # query 在 5 个视角上取平均 → 一个"三维对象"表示，跨视角一致
            q3 = q.mean(1)                                                 # [B,K,d]
            masks = torch.einsum('bkd,bvdhw->bvkhw', q3, f.reshape(B, V, d, h, w))
            scores = self.score(q3).squeeze(-1)                            # [B,K]
            fg = self.fg_head(f).reshape(B, V, h, w)
            return masks, scores, fg

    return Det()


# ------------------------------------------------------------------ 训练
def match_queries(torch, masks_log, scores, gt_masks, vis, n):
    """匈牙利匹配：代价 = 1 − 平均 IoU（只看可见视角）。返回 (行索引, 列索引)。"""
    from scipy.optimize import linear_sum_assignment

    p = torch.sigmoid(masks_log[0]).detach().cpu().numpy()      # [V,K,h,w]
    g = gt_masks[0]
    vs = vis[0]
    K = p.shape[1]
    C = np.zeros((n, K), np.float32)
    for i in range(n):
        sel = vs[:, i]
        if not sel.any():
            C[i] = 0.5
            continue
        for k in range(K):
            inter = np.minimum(p[sel, k], g[sel, i]).sum()
            union = np.maximum(p[sel, k], g[sel, i]).sum()
            C[i, k] = 1.0 - inter / max(union, 1e-6)
    ri, ci = linear_sum_assignment(C)
    return np.asarray(ri), np.asarray(ci)


def loss_fn(torch, masks_log, scores, gt_masks, vis, n, match, fg_log=None, gt_union=None,
            w_mask=5.0, w_score=2.0, w_fg=2.0):
    """mask BCE（只在可见视角、只在匹配上的 query）+ objectness CE。

    `match`：长度为 B 的列表，每项是 (ri, ci) —— 第 b 个样本的 (GT 块索引, query 索引)。
    """
    F = torch.nn.functional
    B, V, K, h, w = masks_log.shape
    tot_m, tot_n = 0.0, 0.0
    tgt_score = torch.zeros_like(scores)
    for b in range(B):
        ri, ci = match[b]
        for i, k in zip(ri, ci):
            if i < 0:
                continue
            tgt_score[b, int(k)] = 1.0
            sel = vis[b, :, int(i)]
            if not sel.any():
                continue
            lg = masks_log[b][sel, int(k)]                     # [Vsel,h,w]
            tg = gt_masks[b][sel, int(i)]
            tot_m = tot_m + F.binary_cross_entropy_with_logits(lg, tg, reduction='sum')
            tot_n += tg.numel()
    l_mask = tot_m / max(tot_n, 1.0)
    l_score = F.binary_cross_entropy_with_logits(scores, tgt_score)
    l_fg = 0.0
    if fg_log is not None and gt_union is not None:
        # 前景辅助头：目标 = 所有实例掩模的并集（这一项 v1 证明很容易学，能稳住 backbone）
        p = torch.sigmoid(fg_log)
        l_fg = 1.0 - (2 * (p * gt_union).sum() + 1.0) / (p.sum() + gt_union.sum() + 1.0)
    return (w_mask * l_mask + w_score * l_score + w_fg * l_fg,
            float(l_mask), float(l_score))


def detect_quality(torch, masks_log, scores, gt_masks, vis, ns, match, score_thr=0.5):
    """一个 batch 的检测质量：返回 (每对匹配的 IoU 列表, 块数命中的样本数, 样本数)。

    **这是用来早停的指标**。总损失被 objectness BCE 主导，会奖励"很小很保守的掩模"，
    实测按总损失早停选出来的模型 IoU 只有 0.027（而按 mIoU 选的是 0.394）。
    """
    p = (torch.sigmoid(masks_log) > 0.5).cpu().numpy()      # [B,V,K,h,w]
    sc = torch.sigmoid(scores).cpu().numpy()               # [B,K]
    gt_masks = gt_masks.cpu().numpy() if hasattr(gt_masks, 'cpu') else gt_masks
    vis = vis.cpu().numpy() if hasattr(vis, 'cpu') else vis
    ious, ok, cnt = [], 0, 0
    for b in range(len(ns)):
        ri, ci = match[b]
        for i, k in zip(ri, ci):
            if i < 0:
                continue
            sel = vis[b][:, int(i)]
            if not sel.any():
                continue
            inter = np.minimum(p[b][sel, int(k)], gt_masks[b][sel, int(i)]).sum()
            union = np.maximum(p[b][sel, int(k)], gt_masks[b][sel, int(i)]).sum()
            ious.append(inter / max(union, 1e-6))
        ndet = int(sum(1 for k in range(p.shape[2])
                       if sc[b, k] > score_thr and p[b][:, k].sum() > 0))
        ok += int(ndet == int(ns[b]))
        cnt += 1
    return ious, ok, cnt


def cmd_train(args):
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, IterableDataset

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    global RES
    if getattr(args, 'res', 0):
        RES = args.res
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    with open(os.path.join(args.perc, 'manifest.json'), encoding='utf-8') as f:
        sids = json.load(f)['sample_ids']
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(sids))
    n_val = max(6, int(len(sids) * 0.06))
    val_sids = [sids[i] for i in perm[:n_val]]
    train_sids = [sids[i] for i in perm[n_val:]]
    print(f'[det2] train {len(train_sids)} / val {len(val_sids)} 样本，{len(FRAMES)} 帧 × 5 视角，'
          f'{RES}px，K={NQ}，device {device}', flush=True)

    class DS(IterableDataset):
        def __init__(self, ids_, shuffle, seed):
            self.ids, self.shuffle, self.seed = list(ids_), shuffle, seed

        def __iter__(self):
            order = list(self.ids)
            if self.shuffle:
                np.random.default_rng(self.seed).shuffle(order)
            for sid in order:
                try:
                    img, obj = load_sample(args.perc, sid, FRAMES)
                except Exception as e:
                    print(f'[skip] {sid}: {e}', flush=True)
                    continue
                for t in range(img.shape[0]):        # 按**实际渲染了几帧**来（新样本只有 4 帧，
                    m, v, n = to_gt(obj[t])          # FRAMES 只是候选，别拿它的长度当帧数）
                    if n == 0:
                        continue
                    yield (torch.from_numpy(to_input(img[t])),
                           torch.from_numpy(m), torch.from_numpy(v), n)

    def collate(batch):
        xs = torch.stack([b[0] for b in batch])
        ms = torch.stack([b[1] for b in batch])
        vs = torch.stack([b[2] for b in batch])
        ns = [b[3] for b in batch]
        return xs, ms, vs, ns

    net = build_model(torch, nn, args.dim).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr, weight_decay=1e-4)
    tr_dl = DataLoader(DS(train_sids, True, args.seed), batch_size=args.batch,
                       num_workers=args.workers, collate_fn=collate, drop_last=True)
    va_dl = DataLoader(DS(val_sids, False, 0), batch_size=args.batch,
                       num_workers=max(1, args.workers // 2), collate_fn=collate)
    steps = args.steps
    total = args.epochs * steps
    warm = max(1, int(total * 0.08))

    def lr_lambda(it):
        if it < warm:
            return (it + 1) / warm
        p = (it - warm) / max(total - warm, 1)
        return 0.02 + 0.98 * 0.5 * (1 + np.cos(np.pi * p))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    os.makedirs(args.out, exist_ok=True)
    best, best_ep, bad = -1.0, -1, 0   # best = val mIoU（越大越好）
    hist = []
    for ep in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        net.train()
        it = iter(tr_dl)
        tr, nb = 0.0, 0
        for _ in range(steps):
            try:
                xs, ms, vs, ns = next(it)
            except StopIteration:
                it = iter(tr_dl)
                xs, ms, vs, ns = next(it)
            xs, ms, vs = xs.to(device), ms.to(device), vs.to(device)
            masks_log, scores, fg_log = net(xs)
            match = [(np.array([-1]), np.array([-1]))] * len(ns)
            match = []
            for b in range(len(ns)):
                match.append(match_queries(torch,
                                           masks_log[b:b + 1], scores[b:b + 1],
                                           ms[b:b + 1].cpu().numpy(), vs[b:b + 1].cpu().numpy(), ns[b]))
            mu = ms.sum(2).clamp(0, 1)   # 实例轴=2，压成前景并集 [B,V,h,w]
            loss, lm, ls = loss_fn(torch, masks_log, scores, ms, vs, ns, match,
                                   fg_log if args.w_fg > 0 else None,
                                   mu if args.w_fg > 0 else None, w_fg=args.w_fg)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            sched.step()
            tr += float(loss)
            nb += 1
        net.eval()
        vt, vn = 0.0, 0
        v_ious, v_ok, v_cnt = [], 0, 0
        with torch.no_grad():
            for xs, ms, vs, ns in va_dl:
                xs, ms, vs = xs.to(device), ms.to(device), vs.to(device)
                masks_log, scores, fg_log = net(xs)
                match = [match_queries(torch, masks_log[b:b + 1], scores[b:b + 1],
                                       ms[b:b + 1].cpu().numpy(), vs[b:b + 1].cpu().numpy(), ns[b])
                         for b in range(len(ns))]
                mu = ms.sum(2).clamp(0, 1)   # 实例轴=2，压成前景并集 [B,V,h,w]
                loss, lm, ls = loss_fn(torch, masks_log, scores, ms, vs, ns, match,
                                   fg_log if args.w_fg > 0 else None,
                                   mu if args.w_fg > 0 else None, w_fg=args.w_fg)
                vt += float(loss) * len(ns)
                vn += len(ns)
                # ---- **检测质量**指标（这才是该拿来早停的东西）
                iou_b, ok_b, cnt_b = detect_quality(torch, masks_log, scores, ms, vs, ns, match)
                v_ious.extend(iou_b)
                v_ok += ok_b
                v_cnt += cnt_b
        v = vt / max(vn, 1)
        v_miou = float(np.mean(v_ious)) if v_ious else 0.0
        v_acc = v_ok / max(v_cnt, 1)
        el = time.perf_counter() - t0
        star = ''
        # 早停/选模型一律按 val mIoU（总损失被 objectness BCE 主导，会挑出"最保守"的模型）
        if v_miou > best:
            best, best_ep, bad = v_miou, ep, 0
            torch.save(dict(state_dict=net.state_dict(), dim=args.dim, res=RES,
                            stride=STRIDE, nq=NQ, epoch=ep, val_miou=v_miou), os.path.join(args.out, 'best.pt'))
            star = ' *'
        else:
            bad += 1
        hist.append(dict(epoch=ep, train=tr / max(nb, 1), val=v, val_miou=v_miou,
                         count_acc=v_acc, sec=el))
        print(f'ep {ep:3d} | train {tr / max(nb, 1):.4f} | val {v:.4f} | '
              f'**mIoU {v_miou:.3f}** | 块数一致 {v_acc * 100:.1f}% | {el:.0f}s{star}', flush=True)
        with open(os.path.join(args.out, 'history.json'), 'w') as f:
            json.dump(hist, f)
        if bad >= args.patience:
            print(f'[det2] 早停 ep {ep}（best ep {best_ep}, mIoU {best:.3f}）', flush=True)
            break
    print(f'[det2] 完成，best ep {best_ep}', flush=True)


# ------------------------------------------------------------------ 推理
def cmd_predict(args):
    """把 query 掩模写回 seg 格式（`seg_q.npz`，和 seg.npz 完全同构）：
    像素值 = **query 编号 + 1**，因此跨视角编号天然一致，下游可直接复用。"""
    import cv2
    import torch
    import torch.nn as nn

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    blob = torch.load(args.ckpt, map_location=device)
    net = build_model(torch, nn, blob.get('dim', 128)).to(device).eval()
    net.load_state_dict(blob['state_dict'])
    with open(os.path.join(args.perc, 'manifest.json'), encoding='utf-8') as f:
        sids = json.load(f)['sample_ids']
    if args.limit:
        sids = sids[:args.limit]
    t0 = time.perf_counter()
    for si, sid in enumerate(sids):
        with np.load(os.path.join(args.perc, 'samples', sid, 'views.npz')) as z:
            img = z['img']
        T, V, H, W = img.shape[0], img.shape[1], img.shape[2], img.shape[3]
        out_ids = np.zeros((T, V, H, W), np.int16)
        for t in range(T):
            x = torch.from_numpy(to_input(img[t])[None]).to(device)
            with torch.no_grad():
                ml, sc, _fg = net(x)
            p = torch.sigmoid(ml)[0].cpu().numpy()                # [V,K,h,w]
            s = torch.sigmoid(sc)[0].cpu().numpy()                # [K]
            keep = [k for k in range(NQ) if s[k] > args.score_thr]
            for j, k in enumerate(keep):
                m = cv2.resize(p[k].transpose(1, 2, 0)[:, :, 0], (W, H),
                               interpolation=cv2.INTER_LINEAR) > 0.5
                out_ids[t][m] = j + 1
        np.savez_compressed(os.path.join(args.perc, 'samples', sid, args.seg_name), obj=out_ids)
        if (si + 1) % 10 == 0:
            el = time.perf_counter() - t0
            print(f'[predict] {si + 1}/{len(sids)} {el:.0f}s '
                  f'eta={el / (si + 1) * (len(sids) - si - 1):.0f}s', flush=True)
    print(f'[predict] done in {time.perf_counter() - t0:.0f}s → {args.seg_name}', flush=True)


def cmd_eval(args):
    """只评检测质量：query 命中率 + 掩模 IoU（每帧、跨视角合并后算）。"""
    import torch
    import torch.nn as nn
    from scipy.optimize import linear_sum_assignment

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    blob = torch.load(args.ckpt, map_location=device)
    net = build_model(torch, nn, blob.get('dim', 128)).to(device).eval()
    net.load_state_dict(blob['state_dict'])
    with open(os.path.join(args.perc, 'manifest.json'), encoding='utf-8') as f:
        sids = json.load(f)['sample_ids']
    if args.limit:
        sids = sids[:args.limit]
    ious, ngts, ndets = [], [], []
    for sid in sids:
        with np.load(os.path.join(args.perc, 'samples', sid, 'views.npz')) as z:
            img = z['img']
        with np.load(os.path.join(args.perc, 'samples', sid, 'seg.npz')) as z:
            obj = z['obj']
        for t in (0, 6, 12):
            m_g, v_g, n = to_gt(obj[t])
            x = torch.from_numpy(to_input(img[t])[None]).to(device)
            with torch.no_grad():
                ml, sc, _fg = net(x)
            p = (torch.sigmoid(ml)[0].cpu().numpy() > 0.5).astype(np.float32)
            s = torch.sigmoid(sc)[0].cpu().numpy()
            keep = [k for k in range(NQ) if s[k] > args.score_thr and p[:, k].sum() > 0]
            ngts.append(n)
            ndets.append(len(keep))
            if not keep:
                ious.extend([0.0] * n)
                continue
            C = np.zeros((n, len(keep)))
            for i in range(n):
                sel = v_g[:, i]
                for j, k in enumerate(keep):
                    if not sel.any():
                        C[i, j] = 0.5
                        continue
                    inter = np.minimum(p[sel, k], m_g[sel, i]).sum()
                    union = np.maximum(p[sel, k], m_g[sel, i]).sum()
                    C[i, j] = 1.0 - inter / max(union, 1e-6)
            ri, ci = linear_sum_assignment(C)
            ious.extend([1.0 - C[r, c] for r, c in zip(ri, ci)])
    ious = np.array(ious) if ious else np.array([0.0])
    ngts, ndets = np.array(ngts), np.array(ndets)
    print(f'样本 {len(sids)} × 3 帧')
    print(f'  query 命中：GT 平均 {ngts.mean():.2f} 块，检出平均 {ndets.mean():.2f}，'
          f'块数完全一致 {(ngts == ndets).mean() * 100:.1f}%')
    print(f'  实例 IoU：中位 {np.median(ious):.3f}  p10 {np.percentile(ious, 10):.3f}  '
          f'没匹配上(<0.1) 的比例 {(ious < 0.1).mean() * 100:.1f}%')


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='mode', required=True)
    p1 = sub.add_parser('train')
    p1.add_argument('--perc', required=True)
    p1.add_argument('--out', required=True)
    p1.add_argument('--epochs', type=int, default=30)
    p1.add_argument('--patience', type=int, default=8)
    p1.add_argument('--batch', type=int, default=4)
    p1.add_argument('--lr', type=float, default=3e-4)
    p1.add_argument('--dim', type=int, default=128)
    p1.add_argument('--seed', type=int, default=0)
    p1.add_argument('--steps', type=int, default=300)
    p1.add_argument('--workers', type=int, default=8)
    p1.add_argument('--res', type=int, default=0, help='覆盖 RES（0=用默认）')
    p1.add_argument('--w-fg', type=float, default=2.0, help='前景辅助头权重（0=关掉）')
    p2 = sub.add_parser('predict')
    p2.add_argument('--perc', required=True)
    p2.add_argument('--ckpt', required=True)
    p2.add_argument('--seg-name', default='seg_q.npz')
    p2.add_argument('--score-thr', type=float, default=0.5)
    p2.add_argument('--workers', type=int, default=6)
    p2.add_argument('--limit', type=int, default=0)
    p3 = sub.add_parser('eval')
    p3.add_argument('--perc', required=True)
    p3.add_argument('--ckpt', required=True)
    p3.add_argument('--score-thr', type=float, default=0.5)
    p3.add_argument('--limit', type=int, default=40)
    args = ap.parse_args()
    if args.mode == 'train':
        cmd_train(args)
    elif args.mode == 'predict':
        cmd_predict(args)
    else:
        cmd_eval(args)


if __name__ == '__main__':
    main()
