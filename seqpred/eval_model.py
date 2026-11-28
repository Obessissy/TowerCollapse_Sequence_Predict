"""评估 Block-Transformer，并与"信息量相同"的基线同口径对比。

关键点：模型看的是 0–0.5 s（7 帧）观测窗，所以基线也必须用同一个窗口，
否则赢的是"我多看了 5 帧"而不是模型。这里给三个同窗基线：

    persistence_last : 沿用最后观测帧（"什么都不变"）
    linear_last      : 用最后两帧估速度，匀速外推（**真正要打的靶子**）
    linear_0         : 用第 0、1 帧估速度，匀速外推（旧口径，作参照）

指标与 `baselines.py` 完全同口径：每块 ||Δp_pred − Δp_gt||（以块最短边为单位），
先在块上平均、再在样本上平均；旋转用测地角（度）。按标签（倒塌/稳定）分别报。

用法：
    python eval_model.py --cache ../data/cache/v3_k7_h30.npz \
        --ckpt ../runs/bt_v3_a/best.pt --out ../runs/bt_v3_a
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from block_transformer import load_checkpoint, quat_angle_deg
from seqdata import load_cache, make_splits

KEYS = ('static', 'obs', 'y', 'mask', 'label')
OPT_KEYS = ('adj', 'edge_feat')


def to_device(data, device):
    t = {}
    for k in KEYS:
        v = torch.from_numpy(np.ascontiguousarray(data[k]))
        if k == 'y':
            v = v.permute(0, 2, 1, 3).contiguous()     # [N,n,H,6]
        if k == 'label':
            t[k] = v.float().to(device)
        elif k == 'mask':
            t[k] = v.bool().to(device)
        else:
            t[k] = v.float().to(device)
    for k in OPT_KEYS:
        if k in data:
            v = torch.from_numpy(np.ascontiguousarray(data[k]))
            t[k] = v.bool().to(device) if k == 'adj' else v.float().to(device)
    return t


def match_static(T, cfg):
    """按模型需要的维数切静态特征的**前缀**（与 train.py 的 `--static-dims` 同语义）。

    新缓存是 28 维，而 s16/s24/s25 这些 run 只用前 N 维；不切就会 shape 不匹配。
    """
    need = getattr(cfg, 'n_static', None)
    if not need:
        return T
    have = T['static'].shape[-1]
    if need == have:
        return T
    if need > have:
        raise ValueError(f'模型需要 {need} 维静态特征，但 cache 只有 {have} 维')
    out = dict(T)
    out['static'] = T['static'][..., :need].contiguous()
    return out


def model_predict(model, T, idx, batch=128):
    model.eval()
    idx_t = torch.as_tensor(idx, device=T['obs'].device)
    pos, rot, logits = [], [], []
    with torch.no_grad():
        for s in range(0, len(idx_t), batch):
            sel = idx_t[s:s + batch]
            out = model(T['static'][sel], T['obs'][sel], T['mask'][sel],
                        T['adj'][sel] if 'adj' in T else None,
                        T['edge_feat'][sel] if 'edge_feat' in T else None)
            pos.append(out['pos'].cpu())
            rot.append(out['rot'].cpu())
            if 'logits' in out:
                logits.append(out['logits'].cpu())
    return (torch.cat(pos), torch.cat(rot),
            torch.cat(logits) if logits else None)


def baseline_predict(T, idx, kind):
    """同窗基线，返回 (pos [B,n,H,3], rot [B,n,H,3])，坐标同 y（相对最后观测帧）。"""
    obs = T['obs'][idx]                       # [B,K,n,F]
    B, K, n, _ = obs.shape
    H = T['y'].shape[2]
    step = torch.arange(1, H + 1, device=obs.device).view(1, 1, H, 1).float()
    zeros = torch.zeros(B, n, H, 3, device=obs.device)
    if kind == 'persistence_last':
        return zeros, zeros.clone()
    if kind == 'linear_last':
        v, w = obs[:, K - 1, :, 3:6], obs[:, K - 1, :, 12:15]
    elif kind == 'linear_0':
        v, w = obs[:, 1, :, 3:6], obs[:, 1, :, 12:15]
    elif kind == 'persistence_0':
        return zeros, zeros.clone()
    else:
        raise ValueError(kind)
    return v.unsqueeze(2) * step, w.unsqueeze(2) * step


def metrics(pred_pos, pred_rot, T, idx):
    """返回每样本的 (位置误差 [B,H], 旋转误差 [B,H])，与训练时同口径。"""
    pred_pos, pred_rot = pred_pos.cpu(), pred_rot.cpu()
    y = T['y'][idx].cpu()                     # [B,n,H,6]
    m = T['mask'][idx].cpu().unsqueeze(-1).float()
    nb = m.sum(dim=1).clamp(min=1.0)          # [B,1]
    ep = (torch.linalg.norm(pred_pos - y[..., :3], dim=-1) * m).sum(dim=1) / nb
    er = (quat_angle_deg(pred_rot, y[..., 3:]) * m).sum(dim=1) / nb
    return ep, er


def summarize(ep, er, labels, n_future, image_fps, pred_start):
    """在若干个时域上汇报（全体 / 仅倒塌 / 仅稳定）。"""
    times = np.array([(pred_start + h) / image_fps for h in range(n_future)])
    picks = {}
    for name, t in (('1.5s', 1.5), ('2.0s', 2.0), ('3.0s', 3.0)):
        picks[name] = int(np.argmin(np.abs(times - t)))
    lab = np.asarray(labels)
    out = dict(times=times.tolist(),
               pos_all=ep.mean(0).tolist(), rot_all=er.mean(0).tolist())
    if (lab == 1).any():
        out['pos_collapse'] = ep[lab == 1].mean(0).tolist()
        out['rot_collapse'] = er[lab == 1].mean(0).tolist()
    if (lab == 0).any():
        out['pos_stable'] = ep[lab == 0].mean(0).tolist()
        out['rot_stable'] = er[lab == 0].mean(0).tolist()
    out['at'] = {name: dict(
        pos_all=float(ep.mean(0)[h]), pos_collapse=float(ep[lab == 1].mean(0)[h]) if (lab == 1).any() else None,
        pos_stable=float(ep[lab == 0].mean(0)[h]) if (lab == 0).any() else None,
        rot_all=float(er.mean(0)[h]),
        rot_collapse=float(er[lab == 1].mean(0)[h]) if (lab == 1).any() else None,
        rot_stable=float(er[lab == 0].mean(0)[h]) if (lab == 0).any() else None,
    ) for name, h in picks.items()}
    return out


def plot(results, out_dir, pred_start, image_fps, n_future):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    t = np.array([(pred_start + h) / image_fps for h in range(n_future)])
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    for name, r in results.items():
        ax[0].plot(t, r['pos_all'], label=name)
        ax[1].plot(t, r['rot_all'], label=name)
    ax[0].set_xlabel('future time (s)')
    ax[0].set_ylabel('normalized position error (÷ block min edge)')
    ax[0].set_title('Position error (all test samples)')
    ax[0].grid(alpha=0.3)
    ax[0].legend(fontsize=8)
    ax[1].set_xlabel('future time (s)')
    ax[1].set_ylabel('rotation error (deg)')
    ax[1].set_title('Rotation error (all test samples)')
    ax[1].grid(alpha=0.3)
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 'model_vs_baselines.png'), dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    for name, r in results.items():
        if 'pos_collapse' in r:
            ax[0].plot(t, r['pos_collapse'], label=f'{name} (collapse)')
    ax[0].set_xlabel('future time (s)')
    ax[0].set_ylabel('normalized position error')
    ax[0].set_title('Position error — collapse samples only')
    ax[0].grid(alpha=0.3)
    ax[0].legend(fontsize=8)
    for name, r in results.items():
        if 'rot_collapse' in r:
            ax[1].plot(t, r['rot_collapse'], label=f'{name} (collapse)')
    ax[1].set_xlabel('future time (s)')
    ax[1].set_ylabel('rotation error (deg)')
    ax[1].set_title('Rotation error — collapse samples only')
    ax[1].grid(alpha=0.3)
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 'model_vs_baselines_collapse.png'), dpi=140)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache', required=True)
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--split', default='test', choices=('val', 'test', 'all'))
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    data = load_cache(args.cache)
    meta = data['meta']
    T = to_device(data, args.device)
    # 优先用训练时落盘的 splits.json，保证评估的就是训练时的那个 test 集
    split_path = os.path.join(os.path.dirname(os.path.abspath(args.ckpt)), 'splits.json')
    id2idx = {sid: i for i, sid in enumerate(data['sample_id'])}
    if os.path.exists(split_path):
        with open(split_path, encoding='utf-8') as f:
            split_ids = json.load(f)
        idx = (np.arange(len(data['label'])) if args.split == 'all'
               else np.array([id2idx[s] for s in split_ids[args.split]], dtype=int))
        print(f'用 {split_path} 里的 {args.split} 划分')
    else:
        splits = make_splits(data['label'], seed=0)
        idx = (np.arange(len(data['label'])) if args.split == 'all'
               else splits[args.split])
    print(f'{args.split}: {len(idx)} 个样本（阳性率 {data["label"][idx].mean():.1%}）')

    model, cfg, extra = load_checkpoint(args.ckpt, map_location=args.device)
    model.to(args.device)
    T = match_static(T, cfg)          # 老 run 只用前 N 维静态特征
    print(f'载入 {args.ckpt}（第 {extra.get("epoch", "?")} epoch，参数量 '
          f'{sum(p.numel() for p in model.parameters()):,}）')

    labels = data['label'][idx]
    preds = {}
    mp, mr, logits = model_predict(model, T, idx)
    preds['BlockTransformer'] = (mp, mr)
    for kind, name in (('persistence_last', 'persistence_last'),
                       ('linear_last', 'linear_last'),
                       ('linear_0', 'linear_0')):
        preds[name] = baseline_predict(T, idx, kind)

    results = {}
    for name, (pp, pr) in preds.items():
        ep, er = metrics(pp, pr, T, idx)
        results[name] = summarize(ep, er, labels, len(meta['pred_times']),
                                  meta['image_fps'], meta['pred_start'])

    # 辅助分类头（如果有）；sklearn 不是必需依赖（云端镜像常常没装）
    cls = None
    if logits is not None:
        try:
            from sklearn.metrics import roc_auc_score
        except ModuleNotFoundError:
            print('[跳过] 没装 scikit-learn，AUC 不算（不影响位置/旋转误差）')
            roc_auc_score = None
        prob = torch.sigmoid(logits).numpy()
        y = labels
        cls = dict(accuracy=float(((prob > 0.5).astype(int) == y).mean()),
                   auc=(float(roc_auc_score(y, prob))
                        if (roc_auc_score is not None and len(set(y.tolist())) > 1)
                        else None))

    payload = dict(split=args.split, n_samples=int(len(idx)),
                   collapse_rate=float(labels.mean()), results=results,
                   classification=cls, ckpt=os.path.abspath(args.ckpt),
                   checkpoint_epoch=extra.get('epoch'))
    with open(os.path.join(args.out, f'eval_{args.split}.json'), 'w', encoding='utf-8') as f:
        json.dump(payload, f, ensure_ascii=False, indent=1)
    plot(results, args.out, meta['pred_start'], meta['image_fps'],
         len(meta['pred_times']))

    # 终端 + markdown 表
    lines = [f'# 模型 vs 基线（{args.split} 集，{len(idx)} 例，'
             f'阳性率 {labels.mean():.1%}）', '',
             '同口径：都给 0–0.5 s（7 帧）观测窗，都从 0.58 s 预测到 3.0 s。', '',
             '| 方法 | 3.0s 全体 | 3.0s 仅倒塌 | 3.0s 仅稳定 | 1.5s 仅倒塌 | 旋转(3.0s) |',
             '|---|---:|---:|---:|---:|---:|']
    for name, r in results.items():
        a = r['at']['3.0s']
        b = r['at']['1.5s']
        lines.append(f"| {name} | {a['pos_all']:.4f} | "
                     f"{(a['pos_collapse'] or float('nan')):.4f} | "
                     f"{(a['pos_stable'] or float('nan')):.4f} | "
                     f"{(b['pos_collapse'] or float('nan')):.4f} | "
                     f"{a['rot_all']:.2f}° |")
    if cls:
        auc = f"AUC **{cls['auc']:.3f}**" if cls['auc'] is not None else "AUC 不可算（单一类别）"
        lines += ['', f"辅助倒塌分类头（同一套特征）：准确率 **{cls['accuracy']:.1%}**，{auc}"]
    lines += ['', '图：`model_vs_baselines.png`（全体）、`model_vs_baselines_collapse.png`（仅倒塌）。']
    text = '\n'.join(lines)
    with open(os.path.join(args.out, f'compare_{args.split}.md'), 'w', encoding='utf-8') as f:
        f.write(text + '\n')
    print(text)


if __name__ == '__main__':
    main()
