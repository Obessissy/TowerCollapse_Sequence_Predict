"""训练 Block-Transformer（按 AGENTS.md 的要求：Adam + CosineAnnealing + 每 epoch 验证 +
best.pt + 早停）。

用法：
    # 冒烟：20 条样本过拟合，确认能学
    python train.py --cache ../data/cache/v3_k7_h30.npz --out ../runs/overfit20 --overfit 20 --epochs 60

    # 正式训练
    python train.py --cache ../data/cache/v3_k7_h30.npz --out ../runs/bt_v3 --epochs 200

产物（out 目录下）：
    best.pt        最好的模型（含 ModelConfig 与训练轮次）
    history.json   每个 epoch 的 lr / train / val / 位置误差 / 旋转误差
    splits.json    train/val/test 的样本 id，保证可复现
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import noise as noise_mod
from block_transformer import (BlockTransformer, ModelConfig, count_parameters,
                               quat_angle_deg, save_checkpoint)
from seqdata import load_cache, make_splits

KEYS = ('static', 'obs', 'y', 'mask', 'label')
OPT_KEYS = ('adj', 'edge_feat')          # 只有 GNN 用到，老缓存里没有


# ------------------------------------------------------------------ 工具
def to_device(data, device):
    """一次性把全部张量搬到 GPU；y 从 [N,H,n,6] 转成 [N,n,H,6] 以对齐模型输出。"""
    t = {}
    for k in KEYS:
        v = torch.from_numpy(np.ascontiguousarray(data[k]))
        if k == 'y':
            v = v.permute(0, 2, 1, 3).contiguous()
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


def time_weights(n_future, mode='none', gain=2.0, gamma=2.0):
    """未来帧的权重 [1,1,H]，**归一化成均值 1**（保持损失量级不变，LR 不用重调）。

    动机：等权 L1 把 24 帧看得一样重，但实测误差集中在倒塌的中后段
    （帧 12 的误差是帧 0 的数倍）。给后段加权，相当于让模型把容量花在难的地方。

    mode:
        none   —— 全 1（原行为）
        linear —— 从 1 线性长到 gain
        gamma  —— (h/H)^gamma 形状，归一化后最大值为 gain
    """
    import torch as _t
    if mode == 'none' or n_future <= 1:
        return None
    h = _t.arange(n_future, dtype=_t.float32)
    frac = h / (n_future - 1)                          # 0..1
    expo = 1.0 if mode == 'linear' else gamma
    # **关键**：w 从 1 长到 gain，而不是从 0 开始。首帧权重为 0 等于把
    # 1.0–1.5 s 整段丢掉（很多塔那时还没开始塌），那是另一个任务了。
    w = 1.0 + (gain - 1.0) * frac ** expo
    w = w / w.mean()                                  # 均值归一到 1
    # 位置/旋转张量是 [B, n, H, 3]，所以权重必须落在**第 3 维**（帧）上，
    # 写成 [1,1,H] 会被广播到最后那个 xyz 维上（3 vs H → 直接报错）。
    return w.view(1, 1, -1, 1)


def loss_and_metrics(out, T, time_w=None, sample_w=None):
    """返回 (位置L1, 旋转L1, 位置误差曲线[B,H], 旋转误差曲线[B,H])。

    位置误差 = 每块 ||Δp_pred − Δp_gt||（本身就是"块最短边"单位，和 baselines.py 同口径），
    先在块上平均 → [B,H]；旋转误差用测地角（度），同样先按块平均。

    `time_w` / `sample_w` **只作用于损失**，不影响返回的 err 曲线——
    这样加了权重之后，报告里的指标仍与基线严格可比。
    """
    y = T['y']
    m = T['mask']
    w = m.unsqueeze(-1).unsqueeze(-1).to(out['pos'].dtype)      # [B,n,1,1]
    denom = (w.sum() * y.shape[2] * 3).clamp(min=1.0)           # 有效块数 × 未来帧数 × 3

    lw = w
    if time_w is not None:
        lw = lw * time_w.to(lw.device)
    if sample_w is not None:
        lw = lw * sample_w.to(lw.device).view(-1, 1, 1, 1)

    l_pos = ((out['pos'] - y[..., :3]).abs() * lw).sum() / denom
    l_rot = ((out['rot'] - y[..., 3:]).abs() * lw).sum() / denom
    with torch.no_grad():
        err_pos = torch.linalg.norm(out['pos'] - y[..., :3], dim=-1)        # [B,n,H]
        err_rot = quat_angle_deg(out['rot'], y[..., 3:])                    # [B,n,H]
        wb = m.unsqueeze(-1).to(err_pos.dtype)                              # [B,n,1]
        n_blk = wb.sum(dim=1).clamp(min=1.0)                                # [B,1]
        err_pos = (err_pos * wb).sum(dim=1) / n_blk
        err_rot = (err_rot * wb).sum(dim=1) / n_blk
    return l_pos, l_rot, err_pos, err_rot


def rel_loss(out, T, stride=4):
    """结构保持损失：**相邻（有支撑关系）块之间的相对位移**要与真值一致。

    动机：倒塌是刚体运动，块与块之间的相对位置有强约束；只监督每块的绝对位移
    会让模型把每块当独立目标，丢掉"整座塔作为连杆系统"的结构信息。

    **内存警告**：完整写法要 [B,n,n,H,3] 的中间张量，n=28 时是 361 MB（fp32），
    在 8 GB 卡上会爆。所以按 `stride` 对帧抽样，默认只取 6 帧。
    """
    if 'adj' not in T or T['adj'] is None:
        return None
    A = T['adj'].bool()                                  # [B,n,n]
    if not bool(A.any()):
        return None
    y = T['y']
    m = T['mask'].bool()
    h_idx = list(range(0, out['pos'].shape[2], max(1, stride)))
    dp = out['pos'][:, :, h_idx]                         # [B,n,h,3]
    dg = y[..., :3][:, :, h_idx]
    rp = dp[:, :, None] - dp[:, None, :]                 # [B,n,n,h,3]
    rg = dg[:, :, None] - dg[:, None, :]
    pair = (A & m[:, :, None] & m[:, None, :]).to(dp.dtype)
    w = pair.unsqueeze(-1).unsqueeze(-1)                 # [B,n,n,1,1]
    denom = (w.sum() * len(h_idx) * 3).clamp(min=1.0)
    return ((rp - rg).abs() * w).sum() / denom


def final_loss(out, T):
    """「先预测终态」的监督：终态头直接对最后一帧的位移负责。"""
    if 'pos_final' not in out:
        return None
    y, m = T['y'], T['mask']
    w = m.unsqueeze(-1).to(out['pos_final'].dtype)       # [B,n,1]
    denom = (w.sum() * 3).clamp(min=1.0)
    return ((out['pos_final'] - y[:, :, -1, :3]).abs() * w).sum() / denom


def mode_targets(y, mask):
    """从未来位移里算"倒塌模式"的低维真值 [B,4]：(cos, sin, log|m|, 一致度)。

    依据：模型擅长离散/语义量（判别 AUC 0.9987），不擅长 24×n×3 个自由连续数。
    先把"往哪塌、塌多狠、塌得齐不齐"这几个低维量定下来，是给主干一个
    **低维**的全局目标，而不是再加一层对同一误差的重加权。
    """
    d = y[:, :, -1, :3]                                   # [B,n,3] 末帧位移
    w = mask.unsqueeze(-1).to(d.dtype)                    # [B,n,1]
    nb = w.sum(1).clamp(min=1.0)
    mean_vec = (d * w).sum(1) / nb                        # [B,3]
    mean_mag = (d.norm(dim=-1, keepdim=True) * w).sum(1) / nb   # [B,1]
    mag = mean_vec.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    cos = mean_vec[:, :1] / mag
    sin = mean_vec[:, 1:2] / mag
    logmag = torch.log(1e-3 + mean_mag)
    coh = (mag / mean_mag.clamp(min=1e-6)).clamp(0.0, 1.0)
    return torch.cat([cos, sin, logmag, coh], dim=-1)     # [B,4]


def mode_loss(out, T):
    """低维倒塌模式的监督损失。"""
    if 'mode' not in out:
        return None
    tgt = mode_targets(T['y'], T['mask'].bool())
    return (out['mode'] - tgt).abs().mean()


def contact_loss(out, T):
    """接触度数监督：预测未来每帧每块"和几块有接触"（归一化到 [0,1]）。

    这是**位移目标里没有的信息**：目标只告诉每块去哪，不告诉它撞上了谁。
    离散、低维、且模型已经证明该类量好学（崩塌判别 AUC 0.9987）。
    """
    if 'contact' not in out or 'contact_deg' not in T:
        return None
    tgt = T['contact_deg'].to(out['contact'].dtype)                 # [B,n,H]
    m = T['mask'].bool()
    w = m.unsqueeze(-1).to(out['contact'].dtype)                    # [B,n,1]
    denom = (w.sum() * tgt.shape[-1]).clamp(min=1.0)
    return ((out['contact'] - tgt).abs() * w).sum() / denom


def aux_loss(out, T):
    if 'logits' not in out:
        return None
    return F.binary_cross_entropy_with_logits(out['logits'], T['label'])


def run_epoch(model, T, idx, args, optimizer=None, scheduler=None,
              noise_cfg=None, noise_seed=None):
    """优化器为 None 时是评估模式。返回指标字典。

    noise_cfg 不为 None 时，先把观测窗污染再喂模型：
      * 训练时 noise_seed 每个 epoch 都不同 → 相当于数据增强（每次看到不同的噪声实现）
      * 评估时 noise_seed 固定 → 保证验证/测试曲线跨 epoch 可比
    """
    training = optimizer is not None
    model.train(training)
    idx = torch.as_tensor(idx, device=T['obs'].device)
    order = torch.randperm(len(idx), device=idx.device) if training else torch.arange(len(idx), device=idx.device)

    tot = dict(loss=0.0, state=0.0, pos=0.0, rot=0.0, aux=0.0, n=0)
    curves_pos, curves_rot = [], []
    n_future = T['y'].shape[2]
    # 时间权重：只作用于损失；err 曲线始终等权，保证指标与基线可比
    tw = time_weights(n_future, getattr(args, 'time_weight', 'none'),
                      getattr(args, 'time_gain', 2.0),
                      getattr(args, 'time_gamma', 2.0))
    # 样本权重：让"会塌"的样本更重（可选，默认关闭）
    sw = None
    _wc = getattr(args, 'w_collapse', 1.0)
    if _wc and _wc != 1.0 and 'label' in T:
        sw = (1.0 + (_wc - 1.0) * T['label'].float())
    with torch.set_grad_enabled(training):
        for s in range(0, len(idx), args.batch):
            sel = idx[order[s:s + args.batch]]
            B = len(sel)
            if B == 0:
                continue
            batch = {k: T[k][sel] for k in T if k in KEYS or k in OPT_KEYS}
            if noise_cfg is not None:
                # +s 让同一 epoch 里不同 batch 用不同的噪声实现
                seed = (0 if noise_seed is None else noise_seed) + s
                obs_n, static_n = noise_mod.corrupt_obs(
                    batch['obs'], batch['mask'], noise_cfg, seed=seed,
                    static=batch['static'])
                batch['obs'] = obs_n
                batch['static'] = static_n
            out = model(batch['static'], batch['obs'], batch['mask'],
                        batch.get('adj'), batch.get('edge_feat'))
            l_pos, l_rot, ep, er = loss_and_metrics(out, batch, time_w=tw, sample_w=sw)
            la = aux_loss(out, batch)
            l_rel = (rel_loss(out, batch, getattr(args, 'rel_stride', 4))
                     if getattr(args, 'lambda_rel', 0.0) else None)
            l_fin = (final_loss(out, batch)
                     if getattr(args, 'lambda_final', 0.0) else None)
            l_mode = (mode_loss(out, batch)
                      if getattr(args, 'lambda_mode', 0.0) else None)
            l_ct = (contact_loss(out, batch)
                    if getattr(args, 'lambda_contact', 0.0) else None)
            state = l_pos + args.lambda_rot * l_rot
            # 报告口径：`state` 始终是纯位置+旋转损失，跨 run 可比。
            # 辅助项（分类 / 结构保持 / 终态）**只在训练时**加进反传的 loss，
            # 否则验证损失会混进不同量纲的项，和别的 run 就没法比了。
            loss = state + (args.aux * la if la is not None else 0.0)
            if training:
                if l_rel is not None:
                    loss = loss + args.lambda_rel * l_rel
                if l_fin is not None:
                    loss = loss + args.lambda_final * l_fin
                if l_mode is not None:
                    loss = loss + args.lambda_mode * l_mode
                if l_ct is not None:
                    loss = loss + args.lambda_contact * l_ct

            if training:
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
            curves_pos.append(ep.cpu())
            curves_rot.append(er.cpu())
    res = {k: v / max(1, tot['n']) for k, v in tot.items() if k != 'n'}
    cp = torch.cat(curves_pos, dim=0).mean(dim=0).numpy()
    cr = torch.cat(curves_rot, dim=0).mean(dim=0).numpy()
    res['err_pos'] = float(cp.mean())
    res['err_rot'] = float(cr.mean())
    res['err_pos_curve'] = cp.tolist()
    res['err_rot_curve'] = cr.tolist()
    res['n_future'] = n_future
    return res


def lr_lambda(epoch, warmup, total, min_ratio):
    """线性 warmup + 余弦退火到 min_ratio。"""
    if epoch < warmup:
        return (epoch + 1) / max(1, warmup)
    p = (epoch - warmup) / max(1, total - warmup)
    return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + np.cos(np.pi * min(1.0, p)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--epochs', type=int, default=200)
    ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--min-lr', type=float, default=1e-6)
    ap.add_argument('--warmup', type=int, default=5)
    ap.add_argument('--weight-decay', type=float, default=1e-4)
    ap.add_argument('--lambda-rot', type=float, default=1.0)
    # ---- 目标函数加权（实验：误差集中在倒塌中后段，等权 L1 不一定最优）----
    ap.add_argument('--time-weight', default='none', choices=('none', 'linear', 'gamma'),
                    help='未来帧的损失权重形状；none=原行为（等权）')
    ap.add_argument('--time-gain', type=float, default=2.0,
                    help='末帧相对首帧的权重量级（linear 的最大倍数 / gamma 的缩放）')
    ap.add_argument('--time-gamma', type=float, default=2.0,
                    help='gamma 模式下 (h/H)^gamma 的指数，越大越集中在后段')
    ap.add_argument('--w-collapse', type=float, default=1.0,
                    help='让"会塌"的样本权重乘上该系数（1=不用）')
    # ---- 结构保持 / 终态锚点（实验：换归纳偏置，而不是调规模）----
    ap.add_argument('--lambda-rel', type=float, default=0.0,
                    help='相邻块相对位移损失的权重（0=关闭）。刚体结构先验')
    ap.add_argument('--rel-stride', type=int, default=4,
                    help='相对位移损失对帧抽样的步长（控制显存）')
    ap.add_argument('--lambda-final', type=float, default=0.0,
                    help='终态头损失权重（需同时 --final-anchor）')
    ap.add_argument('--final-anchor', action='store_true',
                    help='帧输出向"终态头"混合（先预测终态、再补中间）')
    # ---- 方向 A：低维倒塌模式监督 ----
    ap.add_argument('--aux-mode', action='store_true',
                    help='加一个头预测倒塌模式（倒向/幅度/一致度），见 mode_targets')
    ap.add_argument('--lambda-mode', type=float, default=0.0,
                    help='模式头的损失权重（需同时 --aux-mode）')
    # ---- 方向 B：接触度数监督 ----
    ap.add_argument('--aux-contact', action='store_true',
                    help='加一个头预测未来每帧每块的接触度数')
    ap.add_argument('--lambda-contact', type=float, default=0.0,
                    help='接触头损失权重（需同时 --aux-contact 与 --contact-labels）')
    ap.add_argument('--contact-labels', default=None,
                    help='make_contact_labels.py 产出的 npz（ids + deg）')
    ap.add_argument('--aux', type=float, default=0.1, help='辅助倒塌分类损失权重（0=关闭）')
    ap.add_argument('--patience', type=int, default=30)
    ap.add_argument('--d-model', type=int, default=128)
    ap.add_argument('--heads', type=int, default=8)
    ap.add_argument('--ff', type=int, default=512)
    ap.add_argument('--n-time-layers', type=int, default=2)
    ap.add_argument('--n-block-layers', type=int, default=2)
    ap.add_argument('--n-dec-layers', type=int, default=2)
    ap.add_argument('--dropout', type=float, default=0.1)
    ap.add_argument('--pool', default='mean', choices=('mean', 'last', 'mean_last', 'attn'),
                    help='时间轴聚合方式（mean 是有损平均值，见 RESULTS_model.md）')
    ap.add_argument('--block-mix', default='attn', choices=('attn', 'mlp', 'gnn', 'none'),
                    help='块轴混合方式（消融用；gnn 需要缓存里有 adj/edge_feat）')
    ap.add_argument('--dec-cross', default='all', choices=('all', 'self'),
                    help='解码层 cross-attention 能看所有块还是只看自己')
    ap.add_argument('--decoder', default='query', choices=('query', 'ode'),
                    help='查询解码（一次出全窗）或 Neural ODE（自治加速度场积分）')
    ap.add_argument('--ode-hidden', type=int, default=256, help='ODE 加速度场的隐层宽度')
    ap.add_argument('--ode-euler', action='store_true', help='ODE 用 Euler 而不是 RK4')
    ap.add_argument('--ode-gate', default='none', choices=('none', 'rest'),
                    help="乘法门：rest = 静止且质心在支撑面内时把加速度输出乘 0"
                         "（把静止平衡点做成结构性的不动点）")
    ap.add_argument('--gnn-gate', default='none', choices=('none', 'margin', 'margin_frac'),
                    help="GNN 边的乘法门：margin = 用 σ(min(mx,my)/τ) 加权边消息；"
                         "margin_frac 再乘支撑重叠率。只对 --block-mix gnn 生效")
    ap.add_argument('--gnn-gate-tau', type=float, default=0.15, help='GNN 门的软化尺度')
    ap.add_argument('--attn-gate', default='none', choices=('none', 'support', 'margin'),
                    help="块轴注意力的乘法门：support = 只沿支撑图注意；"
                         "margin = 再按支撑裕度软加权。只对 --block-mix attn 生效")
    ap.add_argument('--attn-gate-tau', type=float, default=0.15, help='注意力门的软化尺度')
    ap.add_argument('--gate-dim', type=int, default=25,
                    help='用静态特征第几维当支撑裕度（25=本块，26=全塔最小）')
    ap.add_argument('--gate-tau', type=float, default=0.05, help='margin 的软化尺度')
    ap.add_argument('--gate-sv', type=float, default=0.02, help='门里的线速度尺度（最短边/秒）')
    ap.add_argument('--gate-sw', type=float, default=0.05, help='门里的角速度尺度（rad/秒）')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--splits-file', default='',
                    help='用指定的 splits.json（split -> [sample_id]）而不是重新切分；'
                         '加数据后想沿用同一个 test 集就靠它')
    ap.add_argument('--overfit', type=int, default=0, help='只在 N 条样本上过拟合（冒烟用）')
    # ---- 感知噪声（见 noise.py）：控制训练/验证时喂给模型的观测窗有多脏 ----
    ap.add_argument('--noise-pos', type=float, default=0.0,
                    help='位置噪声 σ（×块最短边）；>0 即开启噪声增强')
    ap.add_argument('--noise-rot', type=float, default=0.0, help='朝向噪声 σ（度）')
    ap.add_argument('--noise-drop', type=float, default=0.0, help='丢帧比例')
    ap.add_argument('--noise-vel', type=float, default=0.0, help='额外速度通道噪声 σ')
    ap.add_argument('--noise-ar1', type=float, default=0.0, help='噪声时间相关性 ρ')
    ap.add_argument('--noise-struct', type=float, default=0.0,
                    help='结构特征噪声 σ（模拟几何也估不准）')
    ap.add_argument('--noise-oracle-deriv', action='store_true',
                    help='位置加噪但速度/角速度保持干净（消融：关掉差分放大）')
    ap.add_argument('--static-dims', type=int, default=0,
                    help='只用前 N 维静态特征（16=去掉 8 维结构先验，用来补齐 2×2 因子设计）')
    ap.add_argument('--eval-noise-seed', type=int, default=12345,
                    help='验证/测试用固定噪声种子的那个实现（保证跨 epoch 可比）')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cudnn.benchmark = True

    data = load_cache(args.cache)
    meta = data['meta']
    T = to_device(data, args.device)

    # ---- 方向 B：接触度数标签，按 sample_id 对齐到 cache 顺序 ----
    if getattr(args, 'aux_contact', False):
        if not args.contact_labels:
            raise SystemExit('--aux-contact 需要 --contact-labels <npz>')
        cz = np.load(args.contact_labels, allow_pickle=True)
        c_ids = [str(s) for s in cz['ids']]
        deg = cz['deg']                                  # [N,n_max,H] uint8
        pos_c = {s: i for i, s in enumerate(c_ids)}
        ids_cache = [str(s) for s in data['sample_id']]
        n_max = deg.shape[1]
        H = deg.shape[2]
        arr = np.zeros((len(ids_cache), n_max, H), np.float32)
        hit = 0
        for i, s in enumerate(ids_cache):
            j = pos_c.get(s)
            if j is not None:
                arr[i] = deg[j].astype(np.float32)
                hit += 1
        # 归一化到 [0,1]：除以最大可能度数（n_max-1），避免尺度依赖块数
        arr /= max(n_max - 1, 1)
        T['contact_deg'] = torch.from_numpy(arr).to(args.device)
        print(f'[contact] 标签对齐 {hit}/{len(ids_cache)} 个样本，'
              f'H={H}，均值 {arr.mean():.4f}（已归一化）')
        if hit < 0.5 * len(ids_cache):
            raise SystemExit(f'[contact] 标签命中率太低（{hit}/{len(ids_cache)}），'
                             f'检查 sample_id 是否一致')

    # ---- 感知噪声条件（见 noise.py）----
    ncfg = None
    if any([args.noise_pos, args.noise_rot, args.noise_drop, args.noise_vel,
            args.noise_ar1, args.noise_struct]):
        ncfg = noise_mod.NoiseCfg(pos=args.noise_pos, rot_deg=args.noise_rot,
                                  drop=args.noise_drop, vel_extra=args.noise_vel,
                                  ar1=args.noise_ar1,
                                  static_sigma=args.noise_struct,
                                  recompute=not args.noise_oracle_deriv)
        print(f'[noise] 观测窗污染条件：{ncfg.tag()}  '
              f'(验证/测试用固定种子 {args.eval_noise_seed} 的那个实现选模)')
    # ---- 2×2 因子设计：去掉 8 维结构先验 ----
    if args.static_dims and args.static_dims < T['static'].shape[-1]:
        T['static'] = T['static'][..., :args.static_dims].contiguous()
        meta = dict(meta, n_static=args.static_dims)
        print(f'[static] 只保留前 {args.static_dims} 维静态特征（已去掉结构先验）')
    if args.splits_file:
        # 沿用指定划分：加数据之后仍然在"原来那个 test 集"上比，才有可比性。
        # 注意：自回归缓存里同一个 sample_id 会出现多次（每个 anchor 一条），
        # 所以 id -> 可能多个下标，要全部展开。
        with open(args.splits_file, encoding='utf-8') as f:
            id_split = json.load(f)
        id2idx = {}
        for i, sid in enumerate(data['sample_id']):
            id2idx.setdefault(str(sid), []).append(i)
        missing = [s for name in id_split for s in id_split[name] if s not in id2idx]
        if missing:
            raise SystemExit(f'splits 文件里有 {len(missing)} 个样本 id 不在当前缓存里，例如 {missing[:3]}')
        splits = {k: np.array(sorted(i for s in v for i in id2idx[s]), dtype=int)
                  for k, v in id_split.items()}
        if 'train' not in splits:
            used = set(np.concatenate([splits.get(k, np.array([], int))
                                       for k in ('val', 'test')]).tolist()) \
                if ('val' in splits or 'test' in splits) else set()
            splits['train'] = np.array([i for i in range(len(data['sample_id']))
                                        if i not in used], dtype=int)
        print(f'[splits] 用 {args.splits_file}'
              f'（train/val/test = '
              f'{len(splits.get("train", []))}/{len(splits.get("val", []))}/{len(splits.get("test", []))}）')
    else:
        splits = make_splits(data['label'], seed=args.seed)
    if args.overfit:
        subsets = {'train': splits['train'][:args.overfit],
                   'val': splits['train'][:args.overfit], 'test': splits['train'][:args.overfit]}
    else:
        subsets = splits
    with open(os.path.join(args.out, 'splits.json'), 'w', encoding='utf-8') as f:
        json.dump({k: [data['sample_id'][i] for i in v] for k, v in subsets.items()},
                  f, ensure_ascii=False)

    cfg = ModelConfig(d_model=args.d_model, n_heads=args.heads, ff=args.ff,
                      n_time_layers=args.n_time_layers,
                      n_block_layers=args.n_block_layers,
                      n_dec_layers=args.n_dec_layers, dropout=args.dropout,
                      pool=args.pool, aux_collapse=args.aux > 0,
                      final_anchor=args.final_anchor, aux_mode=args.aux_mode,
                      aux_contact=args.aux_contact,
                      block_mix=args.block_mix, dec_cross=args.dec_cross,
                      decoder=args.decoder, ode_hidden=args.ode_hidden,
                      ode_rk4=not args.ode_euler,
                      ode_gate=args.ode_gate, gate_dim=args.gate_dim,
                      gate_tau=args.gate_tau, gate_sv=args.gate_sv,
                      gate_sw=args.gate_sw,
                      gnn_gate=args.gnn_gate, gnn_gate_tau=args.gnn_gate_tau,
                      gnn_gate_frac=(args.gnn_gate == 'margin_frac'),
                      attn_gate=args.attn_gate, attn_gate_tau=args.attn_gate_tau,
                      obs_steps=meta['obs_steps'], obs_start=meta.get('obs_start', 0),
                      n_future=len(meta['pred_times']),
                      pred_start=meta['pred_start'], image_fps=meta['image_fps'],
                      n_static=meta['n_static'], n_state=meta['n_state'],
                      n_fourier=meta['n_fourier'], n_edge=meta.get('n_edge', 6))
    model = BlockTransformer(cfg).to(args.device)
    n_par = count_parameters(model)
    print(f'模型参数量 {n_par:,}')
    print(f'train/val/test = {len(subsets["train"])}/{len(subsets["val"])}/{len(subsets["test"])}'
          f'  阳性率 {data["label"].mean():.1%}  设备 {args.device}')

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    min_ratio = args.min_lr / args.lr
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda e: lr_lambda(e, args.warmup, args.epochs, min_ratio))

    best = float('inf')
    bad = 0
    history = []
    t_start = time.perf_counter()
    for ep in range(args.epochs):
        t0 = time.perf_counter()
        # 训练时每个 epoch 换一个噪声实现 = 数据增强；验证时固定种子 = 可比
        tr = run_epoch(model, T, subsets['train'], args, opt, sched,
                       noise_cfg=ncfg,
                       noise_seed=None if ncfg is None else ep * 10007)
        va = run_epoch(model, T, subsets['val'], args, noise_cfg=ncfg,
                       noise_seed=args.eval_noise_seed)
        va_clean = (run_epoch(model, T, subsets['val'], args)
                    if ncfg is not None else None)
        sched.step()
        lr_now = opt.param_groups[0]['lr']
        rec = dict(epoch=ep + 1, lr=lr_now,
                   train=tr['state'], train_total=tr['loss'],
                   val=va['state'], val_pos=va['pos'], val_rot=va['rot'],
                   val_err_pos=va['err_pos'], val_err_rot=va['err_rot'],
                   val_aux=va['aux'],
                   val_clean_err_pos=(va_clean['err_pos'] if va_clean else None),
                   sec=round(time.perf_counter() - t0, 2))
        history.append(rec)

        flag = ''
        # 用"状态损失"（位置+旋转）选 best：辅助分类只是正则项，不参与选模
        if va['state'] < best - 1e-5:
            best = va['state']
            bad = 0
            flag = ' *'
            save_checkpoint(os.path.join(args.out, 'best.pt'), model, cfg,
                            extra=dict(epoch=ep + 1, val_state=best, args=vars(args),
                                       meta=meta))
        else:
            bad += 1

        if ep == 0 or (ep + 1) % 5 == 0 or flag:
            clean = (f' | 干净 {va_clean["err_pos"]:.3f}'
                     if va_clean is not None else '')
            print(f'ep {ep + 1:3d} | lr {lr_now:.2e} | train {tr["state"]:.4f} | '
                  f'val {va["state"]:.4f} (pos {va["pos"]:.4f} rot {va["rot"]:.4f}) | '
                  f'误差 {va["err_pos"]:.3f} edge / {va["err_rot"]:.1f}°{clean} | '
                  f'{rec["sec"]:.1f}s{flag}', flush=True)

        if not args.overfit and bad >= args.patience:
            print(f'早停：验证损失 {args.patience} 个 epoch 没改善（best={best:.4f}）')
            break

    with open(os.path.join(args.out, 'history.json'), 'w', encoding='utf-8') as f:
        json.dump(dict(history=history, params=n_par, best_val_state=best,
                       seconds=round(time.perf_counter() - t_start, 1),
                       noise=(ncfg.to_dict() if ncfg is not None else None),
                       args=vars(args), meta=meta), f, ensure_ascii=False, indent=1)

    # 用 best.pt 在 val/test 上各跑一遍，把结果留在 best_eval.json
    # 噪声训练时，额外报一次"干净观测量"的结果，用来看抗噪是否以干净性能为代价
    from block_transformer import load_checkpoint
    best_model, _, _ = load_checkpoint(os.path.join(args.out, 'best.pt'), map_location=args.device)
    best_model.to(args.device)
    out = {}
    for name in ('val', 'test'):
        if not len(subsets[name]):
            continue
        kinds = ([('noisy', ncfg, args.eval_noise_seed), ('clean', None, None)]
                 if ncfg is not None else [('clean', None, None)])
        for tag, cfg_n, sd in kinds:
            r = run_epoch(best_model, T, subsets[name], args,
                          noise_cfg=cfg_n, noise_seed=sd)
            key = name if tag == 'clean' else f'{name}_noisy'
            out[key] = {k: v for k, v in r.items() if k != 'err_rot_curve'}
            print(f'[{key}] 位置误差 {r["err_pos"]:.4f} edge | '
                  f'旋转误差 {r["err_rot"]:.2f}°')
    with open(os.path.join(args.out, 'best_eval.json'), 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(f'总耗时 {(time.perf_counter() - t_start) / 60:.1f} 分钟，产物在 {os.path.abspath(args.out)}')


if __name__ == '__main__':
    main()
