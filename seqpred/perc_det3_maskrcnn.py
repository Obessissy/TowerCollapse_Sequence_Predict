"""perc_det3_maskrcnn.py —— 用 torchvision 的 Mask R-CNN（COCO 预训练）在合成塔数据上微调。

为什么换这个（而不是继续从零训 DETR 式 query 网络）：见 `PLAN_perceived_IO.md` §7.12.4。
从零训的实例分割在 1500–6000 样本上会**早早落进退化解**（best 落在 ep 1）。
Mask R-CNN 有 ImageNet/COCO 预训练的 backbone + RPN + RoIAlign，实例分离的能力
来自预训练，我们只做"判据在我们数据上的微调"。

单视角检测（one image → instances），跨视角/跨帧的对应交给后面的几何层：
带掩模 → 用外观头拿投影中心 → 三角化 → 按 3D 邻近聚类（这条链路 §7.11d 已验证可行）。

用法：
    python perc_det3_maskrcnn.py train --perc <数据目录> --out <run 目录>
    python perc_det3_maskrcnn.py eval  --perc <数据目录> --ckpt <run>/best.pt
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

RES = 320            # 直接用原图分辨率（块只有 30–60 px，缩一半会太糊）
MIN_AREA = 20        # 小于这个像素数的实例不进训练
FRAME = 0            # 先只用第 0 帧（省时间；位置在帧间连续，后面可扩）


def load_view(perc, sid, t=FRAME, v=0):
    with np.load(os.path.join(perc, 'samples', sid, 'views.npz')) as z:
        img = z['img'][t, v]
    with np.load(os.path.join(perc, 'samples', sid, 'seg.npz')) as z:
        obj = z['obj'][t, v]
    return img, obj


def make_target(obj):
    """块编号图 → (boxes, labels, masks)。"""
    import cv2

    ids = [int(x) for x in np.unique(obj) if x > 0]
    boxes, masks = [], []
    for bid in ids:
        m = (obj == bid).astype(np.uint8)
        if int(m.sum()) < MIN_AREA:
            continue
        ys, xs = np.nonzero(m)
        boxes.append([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1])
        masks.append(m)
    if not boxes:
        return None
    return (np.array(boxes, np.float32),
            np.ones(len(boxes), np.int64),
            np.stack(masks))


def build_model(torch, tv, num_classes=2, score_thr=0.3):
    from torchvision.models.detection import (maskrcnn_resnet50_fpn_v2,
                                              MaskRCNN_ResNet50_FPN_V2_Weights)
    m = maskrcnn_resnet50_fpn_v2(weights=MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT,
                                 min_size=RES, max_size=RES)
    # 换成 2 类（背景 + 块）；只保留 detectron 头的输入输出结构
    in_f = m.roi_heads.box_predictor.cls_score.in_features
    m.roi_heads.box_predictor = tv.models.detection.faster_rcnn.FastRCNNPredictor(
        in_f, num_classes)
    in_m = m.roi_heads.mask_predictor.conv5_mask.in_channels
    m.roi_heads.mask_predictor = tv.models.detection.mask_rcnn.MaskRCNNPredictor(
        in_m, 256, num_classes)
    m.roi_heads.detections_per_img = 16
    m.roi_heads.score_thresh = score_thr
    return m


def cmd_train(args):
    import torch
    import torchvision as tv
    from torch.utils.data import DataLoader, Dataset

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    with open(os.path.join(args.perc, 'manifest.json'), encoding='utf-8') as f:
        sids = json.load(f)['sample_ids']
    if args.limit:
        sids = sids[:args.limit]
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(sids))
    n_val = max(8, int(len(sids) * 0.08))
    val_ids = [sids[i] for i in perm[:n_val]]
    tr_ids = [sids[i] for i in perm[n_val:]]
    print(f'[mrcnn] train {len(tr_ids)} / val {len(val_ids)} 样本 × 5 视角（帧 {FRAME}）', flush=True)

    class DS(Dataset):
        def __init__(self, ids_):
            self.items = [(s, v) for s in ids_ for v in range(5)]

        def __len__(self):
            return len(self.items)

        def __getitem__(self, i):
            sid, v = self.items[i]
            img, obj = load_view(args.perc, sid, FRAME, v)
            tg = make_target(obj)
            x = torch.from_numpy(img.transpose(2, 0, 1).copy()).float() / 255.0
            if tg is None:
                return x, dict(boxes=torch.zeros((0, 4)), labels=torch.zeros((0,), dtype=torch.int64),
                               masks=torch.zeros((0, RES, RES), dtype=torch.uint8))
            b, l, m = tg
            return x, dict(boxes=torch.from_numpy(b), labels=torch.from_numpy(l),
                           masks=torch.from_numpy(m))

    def collate(batch):
        return [b[0] for b in batch], [b[1] for b in batch]

    dl = DataLoader(DS(tr_ids), batch_size=args.batch, shuffle=True,
                    num_workers=args.workers, collate_fn=collate, drop_last=True)
    model = build_model(torch, tv).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=args.lr, momentum=0.9, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.05)
    os.makedirs(args.out, exist_ok=True)
    best, best_ep, bad = -1.0, -1, 0
    for ep in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        run, nb = 0.0, 0
        for step, (imgs, tgts) in enumerate(dl):
            imgs = [im.to(device) for im in imgs]
            tgts = [{k: v.to(device) for k, v in t.items()} for t in tgts]
            ld = model(imgs, tgts)
            loss = sum(ld.values())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 10.0)
            opt.step()
            run += float(loss)
            nb += 1
            if args.steps and step + 1 >= args.steps:
                break
        sched.step()
        el = time.perf_counter() - t0
        miou, acc = evaluate_mrcnn(model, args.perc, val_ids, torch, device,
                                  limit=min(40, len(val_ids)))
        star = ''
        if miou > best:
            best, best_ep, bad = miou, ep, 0
            torch.save(dict(state_dict=model.state_dict(), epoch=ep, val_miou=miou,
                            min_size=RES), os.path.join(args.out, 'best.pt'))
            star = ' *'
        else:
            bad += 1
        print(f'ep {ep:3d} | train {run / max(nb, 1):.4f} | **val mIoU {miou:.3f}** | '
              f'块数一致 {acc * 100:.1f}% | {el:.0f}s{star}', flush=True)
        if bad >= args.patience:
            print(f'[mrcnn] 早停 ep {ep}（best ep {best_ep}, mIoU {best:.3f}）', flush=True)
            break
    print(f'[mrcnn] 完成，best ep {best_ep}，mIoU {best:.3f}', flush=True)


def evaluate_mrcnn(model, perc, ids, torch, device, limit=40, score_thr=0.5):
    """单视角检测质量：实例 IoU（匈牙利匹配）+ 块数一致率。"""
    import cv2  # noqa: F401
    from scipy.optimize import linear_sum_assignment

    model.eval()
    ious, ok, cnt = [], 0, 0
    with torch.no_grad():
        for sid in ids[:limit]:
            for v in range(5):
                img, obj = load_view(perc, sid, FRAME, v)
                tg = make_target(obj)
                if tg is None:
                    continue
                gb, gl, gm = tg
                x = torch.from_numpy(img.transpose(2, 0, 1).copy()).float().div(255).to(device)
                out = model([x])[0]
                keep = (out['scores'] > score_thr).cpu().numpy()
                if keep.sum() == 0:
                    ious.extend([0.0] * len(gb))
                    cnt += 1
                    continue
                pm = (out['masks'][keep, 0] > 0.5).cpu().numpy().astype(np.uint8)
                n, m = len(gb), len(pm)
                C = np.zeros((n, m), np.float32)
                for i in range(n):
                    for j in range(m):
                        inter = (pm[j] & gm[i]).sum()
                        union = (pm[j] | gm[i]).sum()
                        C[i, j] = 1.0 - inter / max(union, 1)
                ri, ci = linear_sum_assignment(C)
                ious.extend([1.0 - C[r, c] for r, c in zip(ri, ci)])
                ok += int(m == n)
                cnt += 1
    return (float(np.mean(ious)) if ious else 0.0), ok / max(cnt, 1)


def cmd_eval(args):
    import torch
    import torchvision as tv

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    blob = torch.load(args.ckpt, map_location=device)
    model = build_model(torch, tv).to(device)
    model.load_state_dict(blob['state_dict'])
    with open(os.path.join(args.perc, 'manifest.json'), encoding='utf-8') as f:
        sids = json.load(f)['sample_ids'][:args.limit]
    t0 = time.perf_counter()
    miou, acc = evaluate_mrcnn(model, args.perc, sids, torch, device, limit=len(sids))
    print(f'样本 {len(sids)} × 5 视角（帧 {FRAME}），{time.perf_counter() - t0:.0f}s')
    print(f'  实例 IoU 均值 {miou:.3f} | 块数一致 {acc * 100:.1f}%')


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='mode', required=True)
    p1 = sub.add_parser('train')
    p1.add_argument('--perc', required=True)
    p1.add_argument('--out', required=True)
    p1.add_argument('--epochs', type=int, default=20)
    p1.add_argument('--patience', type=int, default=5)
    p1.add_argument('--batch', type=int, default=4)
    p1.add_argument('--lr', type=float, default=5e-3)
    p1.add_argument('--steps', type=int, default=0, help='每 epoch 最多几步（0=全量）')
    p1.add_argument('--workers', type=int, default=6)
    p1.add_argument('--seed', type=int, default=0)
    p1.add_argument('--limit', type=int, default=0)
    p2 = sub.add_parser('eval')
    p2.add_argument('--perc', required=True)
    p2.add_argument('--ckpt', required=True)
    p2.add_argument('--limit', type=int, default=60)
    args = ap.parse_args()
    if args.mode == 'train':
        cmd_train(args)
    else:
        cmd_eval(args)


if __name__ == '__main__':
    main()
