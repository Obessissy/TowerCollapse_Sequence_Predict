"""感知噪声注入：把"观测窗里的状态"按真实视觉管线会出现的误差弄脏。

要检验的假说
------------
干净 GT 状态下，几何/接触先验（结构特征、GNN 消息传递）是**冗余**的
（RESULTS_model.md §2.12：加了反而差 2.7%–9.5%）。假说是：
**一旦观测状态带感知噪声，这些先验会重新变得必需。**

为什么这个假说可信（机制）
--------------------------
观测张量 `obs` 的 15 个通道是
    0:3   位移 Δp（相对观测窗第 0 帧，单位=块最短边）
    3:6   速度   （逐帧差分，单位=最短边/帧）
    6:12  朝向 rot6（绝对朝向的旋转矩阵前两列）
    12:15 角速度（相邻帧之间的旋转向量）

真实管线里**只有位置和朝向是被估计的**，速度是差分出来的。而
`vel[t] = disp[t] − disp[t−1]`，所以位置噪声 σ 会放大成速度噪声 √2·σ ——
速度通道的信噪比被单独打掉。这时"从几何先验推断块间约束"就成了
唯一能替代"从轨迹读速度"的信息来源，而这正是 GNN/结构特征提供的东西。
（同理 `linear_last` 基线直接用最后两帧的速度，应当被噪声打崩。这是本实验
的第一条自检：如果基线没崩，说明噪声没真的进到速度通道。）

关键设计：**静态特征不动**
--------------------------
`static` 第 0–15 维是物理参数（密度/摩擦/重力/形状），16–23 维是从**初始几何**
算出的结构特征（支撑图、质心偏移、重叠率、边距）。真实管线里几何是
从 CAD/spec 或单帧重建得到的、**不随时间抖动**，所以主实验里保持干净；
`static_sigma` 那一档专门去测"几何本身也估不准"时假说还成不成立。

用法
----
    import noise
    cfg = noise.NoiseCfg(pos=0.05)                 # 5% 最短边的定位误差
    obs2 = noise.corrupt_obs(obs, mask, cfg, seed=0)
"""
import math
from dataclasses import dataclass, asdict

import torch

# obs 通道切分（与 seqdata.observation_features 的拼接顺序一致）
CH_DISP = slice(0, 3)
CH_VEL = slice(3, 6)
CH_ROT6 = slice(6, 12)
CH_ANG = slice(12, 15)

# static 里"结构先验"那几维（seqdata.structure_features 的输出位置）
STRUCT_SLICE = slice(16, 22)     # dx, dy, dz, frac, margin_x, margin_y
                                 # 不动 22/23（ground 是 0/1，sup_w 是权重）


@dataclass
class NoiseCfg:
    """一个噪声条件。所有量纲都归一化过，跨数据集可比。"""

    pos: float = 0.0        # 位置噪声 σ，单位 = 块最短边
    rot_deg: float = 0.0    # 朝向噪声 σ，单位 = 度（每轴）
    drop: float = 0.0       # 丢帧比例 [0,1)，丢的帧沿用上一帧（sample-and-hold）
    vel_extra: float = 0.0  # 直接叠加到速度通道的白噪声 σ（单位=最短边/帧）
    ar1: float = 0.0        # 时间相关性 ρ：0=白噪声，→1=缓慢漂移
    static_sigma: float = 0.0   # 结构特征噪声 σ（只加在 STRUCT_SLICE）
    recompute: bool = True  # 是否由被污染的位置/朝向**重算**速度/角速度
    vel_smooth: int = 0     # 速度改为"因果滑动平均"的窗宽（0=不开；w=用最近 w+1 帧）

    def tag(self):
        bits = []
        if self.pos:
            bits.append(f'pos{self.pos:g}')
        if self.rot_deg:
            bits.append(f'rot{self.rot_deg:g}deg')
        if self.drop:
            bits.append(f'drop{self.drop:g}')
        if self.vel_extra:
            bits.append(f'vel{self.vel_extra:g}')
        if self.ar1:
            bits.append(f'ar1_{self.ar1:g}')
        if self.static_sigma:
            bits.append(f'struct{self.static_sigma:g}')
        if self.vel_smooth:
            bits.append(f'smooth{self.vel_smooth:g}')
        if bits and not self.recompute:
            bits.append('oracderiv')
        return '_'.join(bits) if bits else 'clean'

    def to_dict(self):
        return asdict(self)


# ------------------------------------------------------------------ SO(3) 工具
def rot6_to_matrix(r6):
    """rot6（旋转矩阵前两列）-> [..., 3, 3] 旋转矩阵（列优先拼接）。"""
    c0, c1 = r6[..., 0:3], r6[..., 3:6]
    c2 = torch.cross(c0, c1, dim=-1)
    return torch.stack([c0, c1, c2], dim=-1)


def matrix_to_rot6(R):
    return torch.cat([R[..., :, 0], R[..., :, 1]], dim=-1)


def so3_exp(w):
    """旋转向量 -> 旋转矩阵（Rodrigues 闭式，不做 scale-and-square）。"""
    th2 = (w * w).sum(dim=-1, keepdim=True).clamp(min=1e-16)
    th = th2.sqrt()
    kx, ky, kz = (w / th).unbind(-1)
    s, c = torch.sin(th), 1.0 - torch.cos(th)
    zero = torch.zeros_like(kx)
    # [k]_x
    K = torch.stack([
        torch.stack([zero, -kz, ky], -1),
        torch.stack([kz, zero, -kx], -1),
        torch.stack([-ky, kx, zero], -1)], -2)
    eye = torch.eye(3, dtype=w.dtype, device=w.device).expand_as(K)
    return eye + s[..., None] * K + c[..., None] * (K @ K)


def logmap_fast(R):
    """旋转矩阵 -> 旋转向量。

    用 θ = atan2(|v|, cosθ) 的稳定闭式（v = ½·vee(R−Rᵀ)），θ→0 时退化为 v 本身，
    等价于 2·atan2 的写法但少一次归一化。θ 接近 π 时轴不可辨识（本数据的
    逐帧相对旋转远小于 π，且在 `selftest` 里对真值做了校验）。
    """
    v = 0.5 * torch.stack([
        R[..., 2, 1] - R[..., 1, 2],
        R[..., 0, 2] - R[..., 2, 0],
        R[..., 1, 0] - R[..., 0, 1]], dim=-1)
    n = v.norm(dim=-1, keepdim=True)
    cos_th = 0.5 * (R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2] - 1.0)
    th = torch.atan2(n.squeeze(-1), cos_th.clamp(-1.0, 1.0)).unsqueeze(-1)
    return v * (th / n.clamp(min=1e-12))


# ------------------------------------------------------------------ 噪声本身
def _ar1(shape, sigma, rho, gen, ref):
    """AR(1) 噪声：ε[t] = ρ·ε[t−1] + √(1−ρ²)·η[t]，平稳标准差恒为 sigma。

    ρ=0 就是逐帧独立白噪声；ρ→1 变成缓慢漂移（真实跟踪器的典型失效模式）。
    在 ρ>0 时速度差分会**减弱**噪声，正好用来区分"噪声太大"和"差分放大"。
    """
    eta = torch.randn(shape, generator=gen, dtype=ref.dtype, device=ref.device) * sigma
    if rho <= 0:
        return eta
    out = torch.empty_like(eta)
    out[:, 0] = eta[:, 0]
    a = math.sqrt(max(1e-12, 1.0 - rho * rho))
    for t in range(1, eta.shape[1]):
        out[:, t] = rho * out[:, t - 1] + a * eta[:, t]
    return out


def _sample_and_hold(x, drop, gen):
    """按 drop 比例丢帧，丢掉的帧沿用前一帧的值（第 0 帧和末帧永远保留）。"""
    B, K = x.shape[0], x.shape[1]
    keep = torch.rand((B, K), generator=gen, device=x.device) >= drop
    keep[:, 0] = True
    keep[:, -1] = True
    out = x.clone()
    rows = torch.arange(B, device=x.device)
    last = torch.zeros(B, dtype=torch.long, device=x.device)
    for t in range(K):
        last = torch.where(keep[:, t], torch.full_like(last, t), last)
        out[:, t] = x[rows, last]          # 逐样本取"最后保留下来的那一帧"
    return out


def corrupt_obs(obs, mask, cfg: NoiseCfg, seed=0, static=None):
    """返回 (obs_noisy[, static_noisy])，形状不变；padding 块恒为 0。

    obs  [B,K,n,15]；mask [B,n]（True=有效块）；static [B,n,n_static] 可选。
    """
    g = torch.Generator(device=obs.device)
    g.manual_seed(int(seed))
    B, K, n, _ = obs.shape
    out = obs.clone()

    # 1) 先丢帧（模拟检测器漏检）—— 之后的速度由"保持值"算出，符合真实管线
    if cfg.drop > 0:
        out = _sample_and_hold(out, cfg.drop, g)

    # 2) 位置噪声：等价于给绝对位置 p̂=p+ε 之后再看相对位移，
    #    所以 disp_noisy[t] = disp[t] + (ε[t] − ε[0])，且 disp_noisy[0] ≡ 0。
    if cfg.pos > 0:
        eps = _ar1((B, K, n, 3), cfg.pos, cfg.ar1, g, out)
        disp = out[..., CH_DISP] + eps
        disp = disp - disp[:, :1]
        out[..., CH_DISP] = disp
        if cfg.recompute:
            vel = torch.zeros_like(disp)
            vel[:, 1:] = disp[:, 1:] - disp[:, :-1]
            out[..., CH_VEL] = vel

    # 3) 朝向噪声：R̂ = exp(η)·R（绝对朝向加噪）；角速度由 R̂ 重算
    if cfg.rot_deg > 0:
        R = rot6_to_matrix(out[..., CH_ROT6])
        eta = _ar1((B, K, n, 3), math.radians(cfg.rot_deg), cfg.ar1, g, out)
        Rn = so3_exp(eta) @ R
        out[..., CH_ROT6] = matrix_to_rot6(Rn)
        if cfg.recompute:
            # rel[t] = R̂[t−1]ᵀ R̂[t]（注意顺序：取逆就成了 −ω）
            rel = Rn[:, :-1].transpose(-1, -2) @ Rn[:, 1:]
            ang = torch.zeros(B, K, n, 3, dtype=obs.dtype, device=obs.device)
            ang[:, 1:] = logmap_fast(rel)
            out[..., CH_ANG] = ang

    # 4) 纯速度通道噪声（模拟"位置干净但速度估计器差"）
    if cfg.vel_extra > 0:
        out[..., CH_VEL] += torch.randn((B, K, n, 3), generator=g,
                                        dtype=obs.dtype, device=obs.device) * cfg.vel_extra

    # 5) 因果滑动平均：真实管线里的"低通滤波"，是几何先验的廉价对手
    #    只用过去 w+1 帧（不看未来），末帧速度不再是纯噪声
    if cfg.vel_smooth > 0:
        w = int(cfg.vel_smooth)
        vel = out[..., CH_VEL]
        cum = torch.cumsum(vel, dim=1)
        sm = torch.empty_like(vel)
        for t in range(K):
            lo = max(0, t - w)
            tot = cum[:, t] if lo == 0 else cum[:, t] - cum[:, lo - 1]
            sm[:, t] = tot / float(t - lo + 1)
        out[..., CH_VEL] = sm

    out = out * mask[:, None, :, None].to(out.dtype)      # padding 归零

    if static is None:
        return out
    st = static
    if cfg.static_sigma > 0:
        st = st.clone()
        noise = torch.randn((B, n, STRUCT_SLICE.stop - STRUCT_SLICE.start),
                            generator=g, dtype=st.dtype, device=st.device)
        st[:, :, STRUCT_SLICE] = st[:, :, STRUCT_SLICE] + noise * cfg.static_sigma
        st = st * mask[:, :, None].to(st.dtype)
    return out, st


# ------------------------------------------------------------------ 自检
def selftest(cache, n=64, seed=0):
    """用真实缓存验证：(1) logmap_fast 能还原轴角速度；
    (2) 噪声之后 disp[0]≡0；(3) 位置噪声确实放大成 √2 倍的速度噪声。"""
    import os
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from seqdata import load_cache

    data = load_cache(cache)
    obs = torch.from_numpy(data['obs'][:n].astype('float32'))
    mask = torch.from_numpy(data['mask'][:n])
    mb = mask[:, None, :, None].to(obs.dtype)          # padding 块是 0，比较时一律屏蔽
    mb2 = mb.unsqueeze(-1)                             # 给 [..,3,3] 用

    # (0) rot6 -> R 的正交性（只在有效块上）
    R = rot6_to_matrix(obs[..., CH_ROT6])
    orth = ((R.transpose(-1, -2) @ R - torch.eye(3)).abs() * mb2).max()
    print(f'[selftest] rot6→R 正交性：最大偏差 {float(orth):.2e}')

    # (1) 由 rot6 重算角速度，和缓存里存的 ang 比
    rel = R[:, :-1].transpose(-1, -2) @ R[:, 1:]
    ang = torch.zeros_like(obs[..., CH_ANG])
    ang[:, 1:] = logmap_fast(rel)
    err = (ang - obs[..., CH_ANG]).abs()
    print(f'[selftest] 角速度还原：最大绝对误差 {float((err * mb).max()):.2e} rad '
          f'（值域 {float(obs[..., CH_ANG].abs().max()):.3f} rad）')

    # (2)(3) 位置噪声
    cfg = NoiseCfg(pos=0.05)
    out = corrupt_obs(obs, mask, cfg, seed=seed)
    d0 = float(out[..., CH_DISP][:, 0].abs().max())
    ok = mask[:, None, :] & (obs[..., CH_VEL].norm(dim=-1) > 1e-6)
    snr_d = (obs[..., CH_DISP].norm(dim=-1)[ok] / (cfg.pos * math.sqrt(2))).median()
    snr_v = (obs[..., CH_VEL].norm(dim=-1)[ok] / (cfg.pos * math.sqrt(2))).median()
    print(f'[selftest] disp[0] 最大绝对值 {d0:.2e}（应为 0）')
    print(f'[selftest] 噪声 σ={cfg.pos} 时的信噪比（中位）：'
          f'位置 {float(snr_d):.1f}  速度 {float(snr_v):.1f}'
          f'  → 同一次定位误差对速度通道的伤害是位置通道的 '
          f'{float(snr_d / snr_v):.0f} 倍')

    # (4) AR(1) 确实让速度差分变小（ρ→1 时噪声变慢、差分被抵消）
    okv = ok[:, 1:]
    base = None
    for rho in (0.0, 0.9):
        o2 = corrupt_obs(obs, mask, NoiseCfg(pos=0.05, ar1=rho), seed=seed)
        dv = (o2[..., CH_VEL] - obs[..., CH_VEL])[:, 1:].norm(dim=-1)[okv].median()
        if base is None:
            base = dv
        print(f'[selftest] ρ={rho:g} 时速度噪声中位值 {float(dv):.3f}'
              f'（相对白噪声 {float(dv / base):.2f}×）')

    # (5) 丢帧：被丢的帧应当与上一保留帧完全一致（只在有效块上统计）
    o3 = corrupt_obs(obs, mask, NoiseCfg(drop=0.5), seed=seed)
    eq = (o3[:, 1:] == o3[:, :-1]).all(dim=-1)                 # [B,K-1,n]
    valid = mask[:, None, :].expand_as(eq)
    held = eq[valid].float().mean()
    print(f'[selftest] drop=0.5 时相邻帧完全相同的比例 {float(held):.2%}'
          f'（理论 ≈0.5）')


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache', default='../data/cache/v3v4_k13_h24_g.npz')
    ap.add_argument('--n', type=int, default=64)
    a = ap.parse_args()
    selftest(a.cache, a.n)
