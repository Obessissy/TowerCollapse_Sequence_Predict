"""eval_collapse.py —— 崩塌判别指标（第二根支柱，比回归误差好讲得多）。

只看回归误差（0.1517）不容易让人判断"到底有用吗"。这个脚本回答两个规划器真正关心的问题：

  1. **会不会塌**：辅助头的分类性能（准确率 / 精确率 / 召回率 / AUC）。
     注意模型给的是 **logit**，要过 sigmoid。
  2. **什么时候塌**：从预测轨迹里取"首次出现某块位移超过 0.5×edge 并保持"的时刻，
     与 GT 比，报中位误差（帧）和 ±3 帧内的命中率。
     这正是我们崩塌标签的定义（rot>30° 或 disp>0.5×min-edge 保持 ≥0.1 s），口径一致。

两样都不需要额外的几何信息，直接用缓存里的 `y`（归一化位移）和 `label`，
所以和主指标完全同源、可对账。
"""
import argparse
import json
from pathlib import Path

import numpy as np

from block_transformer import load_checkpoint
from eval_model import match_static, model_predict, to_device
from seqdata import load_cache

ROOT = Path(__file__).resolve().parent.parent


def first_collapse_frame(disp, mask, thr=0.5, hold=2):
    """disp [B,n,H] 归一化位移。返回每个样本"首次超过 thr 且保持 hold 帧"的帧号，无则 -1。"""
    d = disp * mask[:, :, None]
    over = (d > thr).any(axis=1)                     # [B,H]
    out = np.full(over.shape[0], -1, dtype=int)
    for i in range(over.shape[0]):
        row = over[i]
        for h in range(len(row) - hold + 1):
            if row[h:h + hold].all():
                out[i] = h
                break
    return out


def auc_score(score, label):
    """无依赖的 AUC（Mann-Whitney U）。"""
    pos, neg = score[label == 1], score[label == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float('nan')
    order = np.argsort(np.concatenate([pos, neg]))
    ranks = np.empty(len(order), float)
    ranks[order] = np.arange(1, len(order) + 1)
    rp = ranks[:len(pos)].sum()
    return float((rp - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache', default=str(ROOT / 'data' / 'cache' / 'v3v4_k13_h24_g2.npz'))
    ap.add_argument('--splits', default=str(ROOT / 'data' / 'cache' / 'splits_v3test.json'))
    ap.add_argument('--ckpt', default=str(ROOT / 'runs' / 'p7emp_s0' / 'best.pt'))
    ap.add_argument('--split', default='test')
    ap.add_argument('--json-out', default=str(ROOT / 'runs' / 'eval_collapse.json'))
    a = ap.parse_args()

    import torch
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    _lc = load_cache(a.cache)
    if isinstance(_lc, tuple) and len(_lc) >= 2:
        cache, meta = _lc[0], _lc[1]
    else:
        cache, meta = _lc, {}
    with open(a.splits, encoding='utf-8') as f:
        sp = json.load(f)
    names = sp[a.split] if isinstance(sp, dict) else sp
    ids = [str(s) for s in cache['sample_id']]
    idx = np.asarray([i for i, s in enumerate(ids) if s in set(map(str, names))], int)
    print(f'[collapse] {len(idx)} 个样本，ckpt={Path(a.ckpt).name}')

    model, cfg, _ = load_checkpoint(a.ckpt, map_location='cpu')
    model.to(device).eval()
    T = to_device(match_static(cache, cfg), device)
    T = {k: (v[idx] if k in ('static', 'obs', 'adj', 'edge_feat', 'mask', 'y', 'label')
             else v) for k, v in T.items()}

    pp, pr, logits = model_predict(model, T, np.arange(len(idx)))
    y = T['y'].cpu().numpy()                          # [B,n,H,6]
    mask = T['mask'].cpu().numpy().astype(float)      # [B,n]
    label = T['label'].cpu().numpy().astype(int)
    pp = pp.cpu().numpy() if hasattr(pp, 'cpu') else np.asarray(pp)

    # ---- ① 会不会塌
    if logits is None:
        print('[collapse] 该模型没有辅助分类头（--aux 0 训的），跳过分类指标')
        res_cls = None
    else:
        lg = np.asarray(logits).reshape(-1)
        prob = 1.0 / (1.0 + np.exp(-lg))
        pred = (prob >= 0.5).astype(int)
        tp = int(((pred == 1) & (label == 1)).sum())
        fp = int(((pred == 1) & (label == 0)).sum())
        fn = int(((pred == 0) & (label == 1)).sum())
        tn = int(((pred == 0) & (label == 0)).sum())
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-9)
        acc = (tp + tn) / len(label)
        auc = auc_score(prob, label)
        print(f'\n① 会不会塌（{len(label)} 个样本，塌 {int((label == 1).sum())} / '
              f'稳定 {int((label == 0).sum())}）')
        print(f'  准确率 {acc * 100:.1f}%   精确率 {prec * 100:.1f}%   '
              f'召回率 {rec * 100:.1f}%   F1 {f1:.3f}   AUC {auc:.4f}')
        res_cls = dict(acc=float(acc), precision=float(prec), recall=float(rec),
                       f1=float(f1), auc=float(auc), tp=tp, fp=fp, fn=fn, tn=tn)

    # ---- ② 什么时候塌
    d_pred = np.linalg.norm(pp[..., :3], axis=-1)     # [B,n,H]
    d_gt = np.linalg.norm(y[..., :3], axis=-1)
    h_pred = first_collapse_frame(d_pred, mask)
    h_gt = first_collapse_frame(d_gt, mask)
    both = (h_pred >= 0) & (h_gt >= 0)
    print(f'\n② 什么时候塌（首次位移>0.5×edge 并保持 2 帧）')
    print(f'  GT 里塌的 {int((h_gt >= 0).sum())} 个，其中预测也给出时刻的 {int(both.sum())} 个')
    res_toc = None
    if both.sum() > 0:
        err = np.abs(h_pred[both] - h_gt[both])
        print(f'  塌时刻误差：中位 {np.median(err):.1f} 帧（{np.median(err) * 0.08:.2f} s）  '
              f'p90 {np.percentile(err, 90):.1f} 帧   在 ±3 帧内 {float((err <= 3).mean()) * 100:.1f}%')
        res_toc = dict(n_gt_collapse=int((h_gt >= 0).sum()), n_both=int(both.sum()),
                       median_frames=float(np.median(err)),
                       median_sec=float(np.median(err) * 0.08),
                       p90_frames=float(np.percentile(err, 90)),
                       within3=float((err <= 3).mean()))
    miss = int(((h_gt >= 0) & (h_pred < 0)).sum())
    false_alarm = int(((h_gt < 0) & (h_pred >= 0)).sum())
    print(f'  漏报（GT 塌但预测没塌）{miss} 个；误报（GT 不塌但预测塌）{false_alarm} 个')

    out = Path(a.json_out)
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(dict(ckpt=a.ckpt, cache=a.cache, n=len(idx),
                   classification=res_cls, time_of_collapse=res_toc,
                   miss=miss, false_alarm=false_alarm), open(out, 'w'), indent=2)
    print(f'\n[collapse] 写入 {out}')


if __name__ == '__main__':
    main()
