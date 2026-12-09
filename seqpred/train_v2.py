"""train_v2.py —— 训练 Planner Scorer v2（放前静态前瞻 K=1 -> 0.083-3.0s，0 仿真）。

严格遵循 AGENTS.md 第 6 条：
  1. AdamW 优化器
  2. Warmup + CosineAnnealing 学习率调度
  3. 每个 epoch 在验证集评估并保留 best.pt
  4. 早停机制（patience）

支持三组干净对照：
  - v2_base         : 纯静态几何 (K=1, 40 维特征, 屏蔽 stress_design_param)
  - v2_distill      : + 老 teacher (g2_s28, 看过前 1 秒真值) 的 logits + mem 特权蒸馏
  - v2_distill_so2  : + 在线 SO(2) 随机水平旋转增强 + 旋转不变 logits 蒸馏
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from block_transformer import (BlockTransformer, ModelConfig, count_parameters,
                               quat_angle_deg, save_checkpoint)
from seqdata_v2 import load_v2_cache


def auroc_exact(scores, labels):
    """纯 NumPy 精确 Mann-Whitney U AUROC（无 sklearn/pandas 警告）。"""
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float('nan')
    order = np.argsort(np.concatenate([pos, neg]))
    ranks = np.empty(len(order), dtype=np.float64)
    # 处理并列分数：给平均秩
    vals = np.concatenate([pos, neg])[order]
    i = 0
    n_tot = len(vals)
    while i < n_tot:
        j = i + 1
        while j < n_tot and vals[j] == vals[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_rank
        i = j
    u = ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2.0
    return float(u / (len(pos) * len(neg)))


def rotate_batch_so2(static, obs, y, efeat, theta):
    """对整个 batch 做精确绕 z 轴旋转 R_z(theta)。

    注意：
      - static[..., 16:18] (主支撑世界系 dx, dy) 与 static[..., 28:30] (塔相对坐标 x, y) 旋转；
      - 其余 36 维静态特征（包括局部系 mx/my、margin2d、所有累计质心特征）严格 SO(2) 不变；
      - edge_feat[..., 0:2] (dx, dy) 旋转；
      - obs[..., 0:3/3:6/6:9/9:12/12:15] 的 xy 分量旋转；
      - y[..., 0:3] (世界系位移 Δp) 的 xy 分量旋转；
      - y[..., 3:6] (体坐标系相对旋转向量 log(R0^T R(t))) 严格 SO(2) 不变！
    """
    c = torch.cos(theta)
    s = torch.sin(theta)

    def rot_xy(vec, c_view, s_view):
        x, yy = vec[..., 0], vec[..., 1]
        nx = c_view * x - s_view * yy
        ny = s_view * x + c_view * yy
        return torch.stack([nx, ny], dim=-1)

    st = static.clone()
    c2, s2 = c[:, None], s[:, None]
    st[..., 16:18] = rot_xy(st[..., 16:18], c2, s2)
    st[..., 28:30] = rot_xy(st[..., 28:30], c2, s2)

    ob = obs.clone()
    c3, s3 = c[:, None, None], s[:, None, None]
    for sl in (slice(0, 2), slice(3, 5), slice(6, 8), slice(9, 11), slice(12, 14)):
        ob[..., sl] = rot_xy(ob[..., sl], c3, s3)

    yy = y.clone()
    yy[..., 0:2] = rot_xy(yy[..., 0:2], c3, s3)

    ef = None
    if efeat is not None:
        ef = efeat.clone()
        ef[..., 0:2] = rot_xy(ef[..., 0:2], c3, s3)

    return st, ob, yy, ef


def load_splits_by_id(sample_ids, splits_file):
    with open(splits_file, encoding='utf-8') as f:
        sp = json.load(f)
    val_set = set(sp['val'])
    test_set = set(sp['test'])
    train_idx, val_idx, test_idx = [], [], []
    for i, sid in enumerate(sample_ids):
        s = str(sid)
        if s in test_set:
            test_idx.append(i)
        elif s in val_set:
            val_idx.append(i)
        else:
            train_idx.append(i)
    return dict(
        train=np.array(train_idx, dtype=np.int64),
        val=np.array(val_idx, dtype=np.int64),
        test=np.array(test_idx, dtype=np.int64),
    )


def to_device(data, device):
    t = dict(
        static=torch.from_numpy(np.ascontiguousarray(data['static'])).float().to(device),
        obs=torch.from_numpy(np.ascontiguousarray(data['obs'])).float().to(device),
        y=torch.from_numpy(np.ascontiguousarray(data['y'])).permute(0, 2, 1, 3).contiguous().float().to(device),
        mask=torch.from_numpy(np.ascontiguousarray(data['mask'])).bool().to(device),
        label=torch.from_numpy(np.ascontiguousarray(data['label'])).float().to(device),
    )
    if 'adj' in data:
        t['adj'] = torch.from_numpy(np.ascontiguousarray(data['adj'])).bool().to(device)
    if 'edge_feat' in data:
        t['edge_feat'] = torch.from_numpy(np.ascontiguousarray(data['edge_feat'])).float().to(device)
    if 'teacher_logits' in data:
        t['teacher_logits'] = torch.from_numpy(np.ascontiguousarray(data['teacher_logits'])).float().to(device)
    if 'teacher_mem' in data:
        t['teacher_mem'] = torch.from_numpy(np.ascontiguousarray(data['teacher_mem'])).float().to(device)
    return t


def lr_lambda(epoch, warmup, total, min_ratio):
    if epoch < warmup:
        return (epoch + 1) / max(1, warmup)
    p = (epoch - warmup) / max(1, total - warmup)
    return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + np.cos(np.pi * min(1.0, p)))


def run_epoch(model, T, idx, args, optimizer=None, mem_proj=None, rng_seed=0):
    training = optimizer is not None
    model.train(training)
    if mem_proj is not None:
        mem_proj.train(training)

    device = T['obs'].device
    idx_t = torch.as_tensor(idx, device=device)
    if training:
        g = torch.Generator(device=device)
        g.manual_seed(rng_seed)
        order = torch.randperm(len(idx_t), generator=g, device=device)
    else:
        order = torch.arange(len(idx_t), device=device)

    tot = dict(loss=0.0, state=0.0, pos=0.0, rot=0.0, bce=0.0, kd=0.0, n=0)
    all_logits, all_labels = [], []
    curves_pos, curves_rot = [], []

    with torch.set_grad_enabled(training):
        for s in range(0, len(idx_t), args.batch):
            sel = idx_t[order[s:s + args.batch]]
            B = len(sel)
            if B == 0:
                continue

            st = T['static'][sel]
            ob = T['obs'][sel]
            yy = T['y'][sel]
            mk = T['mask'][sel]
            lb = T['label'][sel]
            ad = T.get('adj')
            ad = ad[sel] if ad is not None else None
            ef = T.get('edge_feat')
            ef = ef[sel] if ef is not None else None

            if training and args.so2:
                theta = (torch.rand(B, device=device) * 2.0 - 1.0) * np.pi
                st, ob, yy, ef = rotate_batch_so2(st, ob, yy, ef, theta)

            mem = model.encode(st, ob, mk, ad, ef)
            pos, rot, _ = model.decode_query(mem, mk)
            w_blk = mk.unsqueeze(-1).to(mem.dtype)
            pooled = (mem * w_blk).sum(1) / w_blk.sum(1).clamp(min=1.0)
            logits = model.head_cls(pooled).squeeze(-1)

            w = mk.unsqueeze(-1).unsqueeze(-1).to(pos.dtype)
            denom = (w.sum() * yy.shape[2] * 3).clamp(min=1.0)
            l_pos = ((pos - yy[..., :3]).abs() * w).sum() / denom
            l_rot = ((rot - yy[..., 3:]).abs() * w).sum() / denom
            state = l_pos + args.lambda_rot * l_rot
            l_bce = F.binary_cross_entropy_with_logits(logits, lb)

            loss = state + args.w_cls * l_bce
            l_kd_val = 0.0
            if training and args.distill and 'teacher_logits' in T:
                t_log = T['teacher_logits'][sel]
                temp = args.kd_temp
                p_t = torch.sigmoid(t_log / temp)
                l_kd_cls = F.binary_cross_entropy_with_logits(logits / temp, p_t) * (temp * temp)
                kd_total = args.kd_cls * l_kd_cls
                # 仅在未旋转时对齐块级隐表征 mem（旋转时坐标系不同，只蒸馏旋转不变的 logits）
                if (not args.so2) and args.kd_mem > 0 and 'teacher_mem' in T and mem_proj is not None:
                    t_mem = T['teacher_mem'][sel]
                    p_mem = mem_proj(mem)
                    m_denom = (w_blk.sum() * mem.shape[-1]).clamp(min=1.0)
                    l_kd_mem = (((p_mem - t_mem) ** 2) * w_blk).sum() / m_denom
                    kd_total = kd_total + args.kd_mem * l_kd_mem
                loss = loss + kd_total
                l_kd_val = float(kd_total.item())

            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                params = list(model.parameters()) + (list(mem_proj.parameters()) if mem_proj is not None else [])
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                optimizer.step()

            with torch.no_grad():
                ep = torch.linalg.norm(pos - yy[..., :3], dim=-1)      # [B, n, H]
                er = quat_angle_deg(rot, yy[..., 3:])                  # [B, n, H]
                n_blk = w_blk.sum(dim=1).clamp(min=1.0)                # [B, 1]
                ep = (ep * w_blk).sum(dim=1) / n_blk                   # [B, H]
                er = (er * w_blk).sum(dim=1) / n_blk                   # [B, H]

            tot['loss'] += float(loss.item()) * B
            tot['state'] += float(state.item()) * B
            tot['pos'] += float(l_pos.item()) * B
            tot['rot'] += float(l_rot.item()) * B
            tot['bce'] += float(l_bce.item()) * B
            tot['kd'] += l_kd_val * B
            tot['n'] += B
            all_logits.append(logits.detach().cpu().numpy())
            all_labels.append(lb.detach().cpu().numpy())
            curves_pos.append(ep.cpu().numpy())
            curves_rot.append(er.cpu().numpy())

    n_tot = max(1, tot['n'])
    res = {k: v / n_tot for k, v in tot.items() if k != 'n'}
    logits_np = np.concatenate(all_logits, axis=0)
    labels_np = np.concatenate(all_labels, axis=0).astype(np.int64)
    probs_np = 1.0 / (1.0 + np.exp(-np.clip(logits_np, -40, 40)))
    cp = np.concatenate(curves_pos, axis=0)            # [N, H]
    cr = np.concatenate(curves_rot, axis=0)            # [N, H]

    col = labels_np == 1
    stb = labels_np == 0
    # H=36 对应 0.083..3.0s，第 11 帧 = 1.0s，第 35 帧 = 3.0s
    i1s = min(11, cp.shape[1] - 1)
    i3s = cp.shape[1] - 1

    res['auc'] = auroc_exact(logits_np, labels_np)
    res['acc'] = float(((probs_np >= 0.5) == (labels_np == 1)).mean())
    res['brier'] = float(((probs_np - labels_np) ** 2).mean())
    res['pos_all_1s'] = float(cp[:, i1s].mean())
    res['pos_all_3s'] = float(cp[:, i3s].mean())
    res['pos_col_1s'] = float(cp[col, i1s].mean()) if col.any() else float('nan')
    res['pos_col_3s'] = float(cp[col, i3s].mean()) if col.any() else float('nan')
    res['pos_stb_3s'] = float(cp[stb, i3s].mean()) if stb.any() else float('nan')
    res['rot_col_1s'] = float(cr[col, i1s].mean()) if col.any() else float('nan')
    res['rot_col_3s'] = float(cr[col, i3s].mean()) if col.any() else float('nan')
    res['val_score'] = float(res['state'] + args.w_cls * res['bce'])
    return res


def eval_persistence_t0(T, idx):
    """t=0 静止保持基线（预测所有未来位移/旋转均为 0）。"""
    yy = T['y'][idx]
    mk = T['mask'][idx]
    lb = T['label'][idx].cpu().numpy().astype(np.int64)
    w_blk = mk.unsqueeze(-1).float()
    n_blk = w_blk.sum(dim=1).clamp(min=1.0)
    ep = (torch.linalg.norm(yy[..., :3], dim=-1) * w_blk).sum(dim=1) / n_blk
    er = (quat_angle_deg(torch.zeros_like(yy[..., 3:]), yy[..., 3:]) * w_blk).sum(dim=1) / n_blk
    ep = ep.cpu().numpy()
    er = er.cpu().numpy()
    col = lb == 1
    i1s = min(11, ep.shape[1] - 1)
    i3s = ep.shape[1] - 1
    return dict(
        pos_col_1s=float(ep[col, i1s].mean()),
        pos_col_3s=float(ep[col, i3s].mean()),
        rot_col_1s=float(er[col, i1s].mean()),
        rot_col_3s=float(er[col, i3s].mean()),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache', required=True)
    ap.add_argument('--splits-file', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--epochs', type=int, default=120)
    ap.add_argument('--patience', type=int, default=25)
    ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--min-lr', type=float, default=1e-6)
    ap.add_argument('--warmup', type=int, default=5)
    ap.add_argument('--weight-decay', type=float, default=1e-4)
    ap.add_argument('--lambda-rot', type=float, default=1.0)
    ap.add_argument('--w-cls', type=float, default=0.35, help='倒塌分类 BCE 权重')
    ap.add_argument('--d-model', type=int, default=128)
    ap.add_argument('--heads', type=int, default=8)
    ap.add_argument('--ff', type=int, default=512)
    ap.add_argument('--n-time-layers', type=int, default=1)
    ap.add_argument('--n-block-layers', type=int, default=3)
    ap.add_argument('--n-dec-layers', type=int, default=2)
    ap.add_argument('--dropout', type=float, default=0.1)
    ap.add_argument('--distill', action='store_true', help='启用老 teacher (g2_s28) 特权蒸馏')
    ap.add_argument('--kd-cls', type=float, default=0.20)
    ap.add_argument('--kd-mem', type=float, default=0.15)
    ap.add_argument('--kd-temp', type=float, default=2.0)
    ap.add_argument('--so2', action='store_true', help='启用在线 SO(2) 绕 z 轴随机旋转增强')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    os.makedirs(args.out, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    data = load_v2_cache(args.cache)
    meta = data['meta']
    splits = load_splits_by_id(data['sample_id'], args.splits_file)

    print(f'[train_v2] out={args.out} device={device} distill={args.distill} so2={args.so2}')
    print(f'[train_v2] splits: train={len(splits["train"])}, val={len(splits["val"])}, test={len(splits["test"])}')

    cfg = ModelConfig(
        n_static=int(data['static'].shape[-1]),
        n_state=int(data['obs'].shape[-1]),
        n_fourier=int(meta.get('n_fourier', 16)),
        d_model=args.d_model,
        n_heads=args.heads,
        ff=args.ff,
        n_time_layers=args.n_time_layers,
        n_block_layers=args.n_block_layers,
        n_dec_layers=args.n_dec_layers,
        dropout=args.dropout,
        aux_collapse=True,
        obs_steps=int(meta['obs_steps']),
        obs_start=int(meta['obs_start']),
        n_future=int(data['y'].shape[1]),
        pred_start=int(meta['pred_start']),
        image_fps=int(meta.get('image_fps', 12)),
        pool='last',
        block_mix='attn',
        n_edge=int(data['edge_feat'].shape[-1]) if 'edge_feat' in data else 6,
        decoder='query',
    )
    model = BlockTransformer(cfg).to(device)
    mem_proj = None
    params = list(model.parameters())
    if args.distill and (not args.so2) and args.kd_mem > 0 and 'teacher_mem' in data:
        t_dim = int(data['teacher_mem'].shape[-1])
        mem_proj = nn.Linear(cfg.d_model, t_dim).to(device)
        params += list(mem_proj.parameters())

    print(f'[train_v2] params={count_parameters(model):,}, static={cfg.n_static}, K={cfg.obs_steps}, H={cfg.n_future}')
    T = to_device(data, device)

    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    min_ratio = args.min_lr / max(args.lr, 1e-12)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda ep: lr_lambda(ep, args.warmup, args.epochs, min_ratio)
    )

    best_score = float('inf')
    best_ep = 0
    bad = 0
    history = []
    t0 = time.perf_counter()

    for ep in range(1, args.epochs + 1):
        ep_t0 = time.perf_counter()
        tr = run_epoch(model, T, splits['train'], args, optimizer=optimizer,
                       mem_proj=mem_proj, rng_seed=args.seed * 10000 + ep)
        va = run_epoch(model, T, splits['val'], args, optimizer=None)
        lr_now = optimizer.param_groups[0]['lr']
        scheduler.step()

        row = dict(epoch=ep, lr=lr_now, wall_s=round(time.perf_counter() - ep_t0, 2),
                   train=tr, val=va)
        history.append(row)

        improved = va['val_score'] < best_score
        if improved:
            best_score = va['val_score']
            best_ep = ep
            bad = 0
            save_checkpoint(
                os.path.join(args.out, 'best.pt'), model, cfg,
                extra=dict(epoch=ep, val=va, args=vars(args), meta=meta),
            )
        else:
            bad += 1

        if ep == 1 or ep % 5 == 0 or improved or bad >= args.patience:
            mark = '*' if improved else ' '
            print(f'ep {ep:3d} ({row["wall_s"]:4.1f}s) lr={lr_now:.2e} | '
                  f'tr loss={tr["loss"]:.4f} auc={tr["auc"]:.4f} | '
                  f'va score={va["val_score"]:.4f} auc={va["auc"]:.4f} acc={va["acc"]*100:.1f}% '
                  f'col1s={va["pos_col_1s"]:.3f} col3s={va["pos_col_3s"]:.3f} stb3s={va["pos_stb_3s"]:.4f} {mark}',
                  flush=True)

        if bad >= args.patience:
            print(f'[train_v2] Early stop at epoch {ep} (best={best_ep}, val_score={best_score:.4f})')
            break

    # 保存历史与划分
    with open(os.path.join(args.out, 'history.json'), 'w', encoding='utf-8') as f:
        json.dump(history, f, ensure_ascii=False, indent=1)
    with open(os.path.join(args.out, 'splits.json'), 'w', encoding='utf-8') as f:
        json.dump({k: [str(data['sample_id'][i]) for i in v] for k, v in splits.items()}, f)

    # 加载 best.pt 在冻结 test 集上做最终评估
    blob = torch.load(os.path.join(args.out, 'best.pt'), map_location=device)
    model.load_state_dict(blob['state_dict'])
    te = run_epoch(model, T, splits['test'], args, optimizer=None)
    pers = eval_persistence_t0(T, splits['test'])
    cum_auc = auroc_exact(-data['cum_min_margin'][splits['test']], data['label'][splits['test']])

    eval_out = dict(
        ckpt=os.path.join(args.out, 'best.pt'),
        best_epoch=best_ep,
        total_wall_s=round(time.perf_counter() - t0, 1),
        n_test=int(len(splits['test'])),
        test=te,
        persistence_t0=pers,
        baseline_cum_margin_auc=cum_auc,
        args=vars(args),
    )
    with open(os.path.join(args.out, 'eval_test.json'), 'w', encoding='utf-8') as f:
        json.dump(eval_out, f, ensure_ascii=False, indent=2)

    print(f'\n[train_v2 DONE] best_ep={best_ep}, wall={eval_out["total_wall_s"]:.1f}s')
    print(f'  TEST (n={len(splits["test"])}): '
          f'AUROC={te["auc"]:.4f} (cum_margin_baseline={cum_auc:.4f}), '
          f'Acc={te["acc"]*100:.2f}%, Brier={te["brier"]:.4f}')
    print(f'  TRAJ collapse: 1s={te["pos_col_1s"]:.4f} (pers={pers["pos_col_1s"]:.4f}), '
          f'3s={te["pos_col_3s"]:.4f} (pers={pers["pos_col_3s"]:.4f}), '
          f'rot3s={te["rot_col_3s"]:.2f}° (pers={pers["rot_col_3s"]:.2f}°)')
    print(f'  TRAJ stable  : 3s={te["pos_stb_3s"]:.4f}')


if __name__ == '__main__':
    main()
