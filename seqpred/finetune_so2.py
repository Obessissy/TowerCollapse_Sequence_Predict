r"""Block-Transformer SO(2) 等变性微调脚本（独立脚本，不修改原 train.py）。

满足 AGENTS.md 第 6 条：
  1. AdamW 优化器
  2. Warmup + CosineAnnealing 学习率调度
  3. 每个 epoch 后在验证集评估，保留 best.pt
  4. 早停机制（patience）

核心特性：
- 从已有 best.pt 全量热启动微调（1.42M 参数，低学习率防遗忘）。
- 在线物理精确 SO(2) 绕 z 轴随机旋转增强：
    theta ~ U(-pi, pi) 同步旋转 obs(disp, vel, rot6_col0, rot6_col1)、
    static(dx, dy) 与 y(dp)；体坐标系角速度 obs(ang) 与相对旋转 y(dr) 严格不变。
- 支持两种模式：
    方案 A：只用主缓存（如 v5tall6_k13_h24_g2.npz）+ 在线 SO(2) 旋转增强；
    方案 B：主缓存 + 额外跨家族训练缓存（如 v9_mj_seen_train，按 batch 混合并动态裁剪块数）。
- 验证集使用固定种子的 SO(2) 随机旋转版本选 best.pt，同时记录未旋转验证误差监控遗忘。
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from block_transformer import count_parameters, load_checkpoint, save_checkpoint
from seqdata import load_cache, make_splits
from train import KEYS, OPT_KEYS, aux_loss, loss_and_metrics, to_device


def apply_so2_batch(batch, theta):
    """对一个 batch 的张量施加物理精确的绕 z 轴旋转 R_z(theta)。

    theta: [B] tensor on same device as batch['obs'] (radians).
    返回浅拷贝字典（仅克隆被修改的 obs / y / static，不动原数据）。
    """
    c = torch.cos(theta)
    s = torch.sin(theta)

    def _rot_xy(vec, cb, sb):
        x, yv = vec[..., 0], vec[..., 1]
        out = vec.clone()
        out[..., 0] = cb * x - sb * yv
        out[..., 1] = sb * x + cb * yv
        return out

    obs = batch['obs'].clone()          # [B, K, n, 15]
    y = batch['y'].clone()              # [B, n, H, 6]
    static = batch['static'].clone()    # [B, n, S]

    co = c.view(-1, 1, 1)
    so = s.view(-1, 1, 1)
    obs[..., 0:3] = _rot_xy(obs[..., 0:3], co, so)
    obs[..., 3:6] = _rot_xy(obs[..., 3:6], co, so)
    obs[..., 6:9] = _rot_xy(obs[..., 6:9], co, so)
    obs[..., 9:12] = _rot_xy(obs[..., 9:12], co, so)

    cy = c.view(-1, 1, 1)
    sy = s.view(-1, 1, 1)
    y[..., 0:3] = _rot_xy(y[..., 0:3], cy, sy)

    if static.shape[-1] >= 18:
        cs = c.view(-1, 1)
        ss = s.view(-1, 1)
        static[..., 16:18] = _rot_xy(static[..., 16:18], cs, ss)

    out = dict(batch)
    out['obs'] = obs
    out['y'] = y
    out['static'] = static
    return out


def _slice_batch(T, sel, n_static):
    """按样本下标抽一个 batch，并动态裁剪块维到本 batch 实际最大有效块数（省显存、提速）。"""
    mask = T['mask'][sel]                          # [B, n_max]
    n_b = int(mask.any(dim=0).nonzero(as_tuple=False).max().item()) + 1
    b = {
        'static': T['static'][sel, :n_b, :n_static],
        'obs': T['obs'][sel, :, :n_b, :],
        'y': T['y'][sel, :n_b, :, :],
        'mask': mask[:, :n_b],
        'label': T['label'][sel],
    }
    if 'adj' in T:
        b['adj'] = T['adj'][sel, :n_b, :n_b]
    if 'edge_feat' in T:
        b['edge_feat'] = T['edge_feat'][sel, :n_b, :n_b, :]
    return b


@torch.no_grad()
def eval_split(model, T, idx, n_static, batch_size, so2_seed=None, lambda_rot=1.0, aux_w=0.1):
    """在指定子集上评估。so2_seed 不为 None 时施加确定性随机 SO(2) 旋转。"""
    model.eval()
    device = T['obs'].device
    idx_t = torch.as_tensor(idx, device=device)
    if so2_seed is not None:
        rng = np.random.default_rng(so2_seed)
        thetas_all = torch.from_numpy(rng.uniform(-math.pi, math.pi, size=len(idx)).astype(np.float32)).to(device)
    else:
        thetas_all = None

    tot = dict(loss=0.0, state=0.0, pos=0.0, rot=0.0, aux=0.0, n=0)
    ep_last_all, lab_all, logit_all = [], [], []
    for s in range(0, len(idx_t), batch_size):
        sel = idx_t[s:s + batch_size]
        B = len(sel)
        batch = _slice_batch(T, sel, n_static)
        if thetas_all is not None:
            batch = apply_so2_batch(batch, thetas_all[s:s + B])
        out = model(batch['static'], batch['obs'], batch['mask'],
                    batch.get('adj'), batch.get('edge_feat'))
        l_pos, l_rot, ep, er = loss_and_metrics(out, batch)
        la = aux_loss(out, batch)
        state = l_pos + lambda_rot * l_rot
        loss = state + (aux_w * la if la is not None else 0.0)
        tot['loss'] += loss.item() * B
        tot['state'] += state.item() * B
        tot['pos'] += l_pos.item() * B
        tot['rot'] += l_rot.item() * B
        if la is not None:
            tot['aux'] += la.item() * B
        tot['n'] += B
        ep_last_all.append(ep[:, -1].cpu().numpy())
        lab_all.append(batch['label'].cpu().numpy())
        if 'logits' in out:
            logit_all.append(out['logits'].cpu().numpy())

    res = {k: v / max(1, tot['n']) for k, v in tot.items() if k != 'n'}
    ep_last = np.concatenate(ep_last_all)
    lab = np.concatenate(lab_all).astype(int)
    res['pos_3s_all'] = float(ep_last.mean())
    res['pos_3s_collapse'] = float(ep_last[lab == 1].mean()) if (lab == 1).any() else None
    res['pos_3s_stable'] = float(ep_last[lab == 0].mean()) if (lab == 0).any() else None
    if logit_all and len(np.unique(lab)) >= 2:
        sc = np.concatenate(logit_all).astype(np.float64)
        pos_sc, neg_sc = sc[lab == 1], sc[lab == 0]
        diff = pos_sc[:, None] - neg_sc[None, :]
        res['cls_auc'] = float((np.sum(diff > 0) + 0.5 * np.sum(diff == 0)) / (len(pos_sc) * len(neg_sc)))
    else:
        res['cls_auc'] = None
    return res


def train_one_epoch(model, optimizer, T_prim, idx_prim, n_static, batch_prim,
                    T_extra=None, idx_extra=None, batch_extra=32, extra_repeat=1,
                    so2_prob=1.0, lambda_rot=1.0, aux_w=0.1, epoch_seed=0):
    model.train()
    device = T_prim['obs'].device
    g = torch.Generator(device='cpu')
    g.manual_seed(epoch_seed)

    # 构造混合 batch 计划：('prim', sel_tensor) / ('extra', sel_tensor)
    plan = []
    perm_p = torch.randperm(len(idx_prim), generator=g).numpy()
    ip = np.asarray(idx_prim)[perm_p]
    for s in range(0, len(ip), batch_prim):
        plan.append(('prim', torch.as_tensor(ip[s:s + batch_prim], device=device)))

    if T_extra is not None and idx_extra is not None and len(idx_extra) > 0:
        for rep in range(extra_repeat):
            perm_e = torch.randperm(len(idx_extra), generator=g).numpy()
            ie = np.asarray(idx_extra)[perm_e]
            for s in range(0, len(ie), batch_extra):
                plan.append(('extra', torch.as_tensor(ie[s:s + batch_extra], device=device)))

    # 打乱主/额外 batch 的交错顺序
    order = torch.randperm(len(plan), generator=g).tolist()

    tot = dict(loss=0.0, state=0.0, pos=0.0, rot=0.0, aux=0.0, n=0)
    rng_np = np.random.default_rng(epoch_seed + 99991)
    for k_idx in order:
        src, sel = plan[k_idx]
        T_src = T_prim if src == 'prim' else T_extra
        B = len(sel)
        if B == 0:
            continue
        batch = _slice_batch(T_src, sel, n_static)
        if so2_prob > 0:
            thetas = rng_np.uniform(-math.pi, math.pi, size=B).astype(np.float32)
            if so2_prob < 1.0:
                keep = rng_np.random(B) < so2_prob
                thetas = np.where(keep, thetas, 0.0).astype(np.float32)
            batch = apply_so2_batch(batch, torch.from_numpy(thetas).to(device))

        out = model(batch['static'], batch['obs'], batch['mask'],
                    batch.get('adj'), batch.get('edge_feat'))
        l_pos, l_rot, _, _ = loss_and_metrics(out, batch)
        la = aux_loss(out, batch)
        state = l_pos + lambda_rot * l_rot
        loss = state + (aux_w * la if la is not None else 0.0)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        tot['loss'] += loss.item() * B
        tot['state'] += state.item() * B
        tot['pos'] += l_pos.item() * B
        tot['rot'] += l_rot.item() * B
        if la is not None:
            tot['aux'] += la.item() * B
        tot['n'] += B

    return {k: v / max(1, tot['n']) for k, v in tot.items() if k != 'n'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--init-ckpt', required=True, help='热启动权重路径，如 ../runs/v5tall6_base/best.pt')
    ap.add_argument('--cache', required=True, help='主训练缓存，如 ../data/cache/v5tall6_k13_h24_g2.npz')
    ap.add_argument('--splits-file', required=True, help='主缓存对应的冻结 splits.json')
    ap.add_argument('--extra-cache', default=None, help='方案 B 额外缓存（如 v9_mj_seen_train）')
    ap.add_argument('--extra-repeat', type=int, default=4, help='每个 epoch 额外缓存重复采样次数')
    ap.add_argument('--extra-val-weight', type=float, default=0.5,
                    help='方案 B 选模时额外验证集权重（其余权重给主 SO(2) 验证集）')
    ap.add_argument('--out', required=True)
    ap.add_argument('--epochs', type=int, default=50)
    ap.add_argument('--patience', type=int, default=12)
    ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--extra-batch', type=int, default=24)
    ap.add_argument('--lr', type=float, default=2e-4)
    ap.add_argument('--min-lr', type=float, default=5e-6)
    ap.add_argument('--warmup', type=int, default=3)
    ap.add_argument('--weight-decay', type=float, default=1e-4)
    ap.add_argument('--lambda-rot', type=float, default=1.0)
    ap.add_argument('--aux', type=float, default=0.1)
    ap.add_argument('--so2-prob', type=float, default=0.95,
                    help='训练样本施加随机 SO(2) 旋转的概率（留 5% 原朝向锚定）')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # 载入主缓存与冻结划分
    data = load_cache(args.cache)
    with open(args.splits_file, encoding='utf-8') as f:
        sp_ids = json.load(f)
    id2idx = {str(s): i for i, s in enumerate(data['sample_id'])}
    idx_train = np.array([id2idx[s] for s in sp_ids['train'] if s in id2idx], dtype=int)
    idx_val = np.array([id2idx[s] for s in sp_ids['val'] if s in id2idx], dtype=int)
    idx_test = np.array([id2idx[s] for s in sp_ids['test'] if s in id2idx], dtype=int)
    print(f'[ft_so2] 主缓存 {args.cache}: train={len(idx_train)}, val={len(idx_val)}, test={len(idx_test)}', flush=True)

    # 保持 splits.json 与原冻结测试集一致
    with open(os.path.join(args.out, 'splits.json'), 'w', encoding='utf-8') as f:
        json.dump(sp_ids, f, ensure_ascii=False)

    T_prim = to_device(data, args.device)

    T_extra, idx_ex_tr, idx_ex_va = None, None, None
    if args.extra_cache:
        ex = load_cache(args.extra_cache)
        ex_sp = make_splits(ex['label'], frac=(0.85, 0.15, 0.0), seed=args.seed)
        idx_ex_tr = ex_sp['train']
        idx_ex_va = np.concatenate([ex_sp['val'], ex_sp['test']])
        T_extra = to_device(ex, args.device)
        print(f'[ft_so2] 额外缓存 {args.extra_cache}: train={len(idx_ex_tr)} (x{args.extra_repeat}), '
              f'val={len(idx_ex_va)}, n_max={ex["meta"]["n_max"]}', flush=True)

    # 热启动模型
    model, cfg, init_extra = load_checkpoint(args.init_ckpt, map_location=args.device)
    model.to(args.device)
    n_static = cfg.n_static
    print(f'[ft_so2] 热启动 {args.init_ckpt} (epoch={init_extra.get("epoch")}, '
          f'params={count_parameters(model):,}, n_static={n_static})', flush=True)

    # Epoch 0 基线验证（记录微调前起点）
    v0_orig = eval_split(model, T_prim, idx_val, n_static, args.batch, so2_seed=None,
                         lambda_rot=args.lambda_rot, aux_w=args.aux)
    v0_rot = eval_split(model, T_prim, idx_val, n_static, args.batch, so2_seed=202601,
                        lambda_rot=args.lambda_rot, aux_w=args.aux)
    msg0 = (f"[ep 000 | 基线] val_orig={v0_orig['state']:.4f} (col={v0_orig['pos_3s_collapse']:.4f}) | "
            f"val_so2={v0_rot['state']:.4f} (col={v0_rot['pos_3s_collapse']:.4f}, auc={v0_rot['cls_auc']:.4f})")
    if T_extra is not None:
        v0_ex = eval_split(model, T_extra, idx_ex_va, n_static, args.extra_batch, so2_seed=202602,
                           lambda_rot=args.lambda_rot, aux_w=args.aux)
        msg0 += (f" | val_v9seen={v0_ex['state']:.4f} (col={v0_ex['pos_3s_collapse']:.4f}, "
                 f"stb={v0_ex['pos_3s_stable']:.4f}, auc={v0_ex['cls_auc']:.4f})")
    print(msg0, flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    min_ratio = args.min_lr / max(args.lr, 1e-12)

    def _lr_fn(ep):
        if ep < args.warmup:
            return (ep + 1) / max(1, args.warmup)
        p = (ep - args.warmup) / max(1, args.epochs - args.warmup)
        return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, p)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_fn)

    history = []
    best_score = math.inf
    best_epoch = 0
    bad_epochs = 0
    t_start = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        t_ep = time.perf_counter()
        lr_now = optimizer.param_groups[0]['lr']
        tr = train_one_epoch(
            model, optimizer, T_prim, idx_train, n_static, args.batch,
            T_extra=T_extra, idx_extra=idx_ex_tr, batch_extra=args.extra_batch,
            extra_repeat=args.extra_repeat, so2_prob=args.so2_prob,
            lambda_rot=args.lambda_rot, aux_w=args.aux,
            epoch_seed=args.seed * 1000 + epoch,
        )
        scheduler.step()

        vo = eval_split(model, T_prim, idx_val, n_static, args.batch, so2_seed=None,
                        lambda_rot=args.lambda_rot, aux_w=args.aux)
        vr = eval_split(model, T_prim, idx_val, n_static, args.batch, so2_seed=202601,
                        lambda_rot=args.lambda_rot, aux_w=args.aux)
        ve = None
        if T_extra is not None:
            ve = eval_split(model, T_extra, idx_ex_va, n_static, args.extra_batch, so2_seed=202602,
                            lambda_rot=args.lambda_rot, aux_w=args.aux)
            score = (1.0 - args.extra_val_weight) * vr['state'] + args.extra_val_weight * ve['state']
        else:
            score = vr['state']

        wall = time.perf_counter() - t_ep
        improved = score < best_score - 1e-5
        if improved:
            best_score = score
            best_epoch = epoch
            bad_epochs = 0
            save_checkpoint(
                os.path.join(args.out, 'best.pt'), model, cfg,
                extra=dict(
                    epoch=epoch, best_score=best_score, init_ckpt=args.init_ckpt,
                    val_orig_state=vo['state'], val_so2_state=vr['state'],
                    val_extra_state=(ve['state'] if ve else None),
                ),
            )
        else:
            bad_epochs += 1

        rec = dict(
            epoch=epoch, lr=lr_now, wall_s=round(wall, 2),
            train=tr, val_orig=vo, val_so2=vr, val_extra=ve,
            select_score=score, is_best=improved,
        )
        history.append(rec)
        with open(os.path.join(args.out, 'history.json'), 'w', encoding='utf-8') as f:
            json.dump(history, f, ensure_ascii=False, indent=1)

        mark = ' *BEST*' if improved else ''
        msg = (f"[ep {epoch:03d}/{args.epochs} | {wall:4.1f}s | lr={lr_now:.1e}] "
               f"tr={tr['state']:.4f} | orig={vo['state']:.4f} | so2={vr['state']:.4f} "
               f"(col={vr['pos_3s_collapse']:.4f}, auc={vr['cls_auc']:.3f})")
        if ve is not None:
            msg += (f" | v9s={ve['state']:.4f} (col={ve['pos_3s_collapse']:.4f}, "
                    f"stb={ve['pos_3s_stable']:.4f}, auc={ve['cls_auc']:.3f})")
        print(msg + mark, flush=True)

        if bad_epochs >= args.patience:
            print(f'[ft_so2] 早停触发（连续 {args.patience} 轮未改善），最佳 epoch={best_epoch}', flush=True)
            break

    # 载入 best.pt 做冻结域内 test（原朝向 + 随机 SO(2) 旋转）自检
    best_model, _, _ = load_checkpoint(os.path.join(args.out, 'best.pt'), map_location=args.device)
    best_model.to(args.device)
    te_orig = eval_split(best_model, T_prim, idx_test, n_static, args.batch, so2_seed=None)
    te_rot = eval_split(best_model, T_prim, idx_test, n_static, args.batch, so2_seed=202699)
    summary = dict(
        init_ckpt=args.init_ckpt,
        cache=args.cache,
        extra_cache=args.extra_cache,
        best_epoch=best_epoch,
        best_score=best_score,
        total_wall_s=round(time.perf_counter() - t_start, 2),
        test_indomain_orig=te_orig,
        test_indomain_so2=te_rot,
    )
    with open(os.path.join(args.out, 'ft_summary.json'), 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"\n[ft_so2] 完成！耗时 {summary['total_wall_s']:.1f}s，best_epoch={best_epoch}")
    print(f"  冻结域内 test (原朝向): col_3s={te_orig['pos_3s_collapse']:.4f}, stb_3s={te_orig['pos_3s_stable']:.4f}, auc={te_orig['cls_auc']:.4f}")
    print(f"  冻结域内 test (SO2旋): col_3s={te_rot['pos_3s_collapse']:.4f}, stb_3s={te_rot['pos_3s_stable']:.4f}, auc={te_rot['cls_auc']:.4f}")


if __name__ == '__main__':
    main()
