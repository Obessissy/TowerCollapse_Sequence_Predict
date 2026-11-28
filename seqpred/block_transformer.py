"""Block-Transformer：块序列预测模型。

结构（不是 GPT 式自回归，是 DETR 式查询解码）
------------------------------------------------
    tokens(b,t)  观测窗内每块每帧的 (静态特征, 状态特征, 时间编码)
        │  ① 时间轴注意力（逐块，K=7 个 token）
        ▼
      h_b  每块一个隐变量
        │  ② 块与块注意力（n 个 token，就是 "Block" 这部分；GNN 要替换的正是这一层）
        ▼
      H_b  记忆
        │  ③ 查询解码：query(b, t') = H_b + 时间编码(t')，每个查询做
        │     (时间轴 self-attn → 到记忆的 cross-attn → FFN)
        ▼
   每块每个未来时刻的 (Δp 3 维, Δr 3 维)  [+ 辅助倒塌分类]

为什么不做自回归：一次前向出全窗口 → 误差不累积、训练快；代价是时域要事先定死。
自回归版本留作报告里的消融实验。

为什么块不加位置编码：块是无序集合，加了反而让模型依赖编号顺序。只有时间有编码。
"""
from dataclasses import dataclass, asdict
import math

import numpy as np
import torch
import torch.nn as nn


# ------------------------------------------------------------------ 配置
@dataclass
class ModelConfig:
    n_static: int = 16
    n_state: int = 15
    n_fourier: int = 16
    d_model: int = 128
    n_heads: int = 8
    ff: int = 512
    n_time_layers: int = 2
    n_block_layers: int = 2
    n_dec_layers: int = 2
    dropout: float = 0.1
    aux_collapse: bool = True
    final_anchor: bool = False   # 「先预测终态、再补中间」：帧输出向末帧锚点混合
    aux_mode: bool = False       # 低维倒塌模式头（倒向/幅度/一致度）
    aux_contact: bool = False    # 未来接触度数头（需要 --contact-labels）
    obs_steps: int = 7
    obs_start: int = 0
    n_future: int = 30
    pred_start: int = 7
    image_fps: int = 12
    f_min: float = 0.02
    f_max: float = 2.0
    # 时间轴 -> 每块一个向量的聚合方式：
    #   mean      平均值（有损，见 README/RESULTS_model.md）
    #   last      只取最后观测帧（信息量最大的那一帧）
    #   mean_last concat[平均, 最后] 再线性投影（几乎不加参数，推荐先试）
    #   attn      学一个查询向量的注意力池化（能学"该看哪一帧"）
    pool: str = 'mean'
    # 块轴怎么混合（消融用）：
    #   attn  块与块的自注意力（默认，"Block-Transformer" 的核心）
    #   mlp   换成逐块独立的两层 MLP（参数量匹配，用来区分"块间交互"与"容量"）
    #   gnn   在**接触图**上做边条件消息传递（"哪块压着哪块 + 偏心量"直接进边特征）
    #   none  什么都不做（块之间完全独立）
    block_mix: str = 'attn'
    n_edge: int = 6
    # 解码方式：
    #   query  DETR 式查询，一次前向出全窗（默认，各时间点彼此独立）
    #   ode    学一个**自治的加速度场** dz/dt=f(z,c)，用 RK4 在物理状态上积分；
    #          因为不显式依赖 t，可以训练 1→3 s、直接积分到 6 s（外推实验）
    decoder: str = 'query'
    ode_hidden: int = 256
    ode_rk4: bool = True
    # 积分器：euler | heun | rk4；substeps 每帧切几个子步（dt = (1/fps)/substeps）
    # 注意：换积分器/子步**改变了训练时所优化的离散化**，严格说必须重训才能比；
    # 推理期直接换只能用来诊断"误差里有多少来自离散化"。
    ode_solver: str = 'euler'
    ode_substeps: int = 1
    # ---- 乘法门（GNN 分支）：把"压得正不正"从边特征升级成乘性权重
    #   none          只用 adj 当硬 0/1 掩码（原行为）
    #   margin        m_ij ← m_ij · σ(min(mx,my)/τ)
    #   margin_frac   在上面再乘支撑重叠率 frac（=接触面积比例）
    gnn_gate: str = 'none'
    gnn_gate_tau: float = 0.15
    gnn_gate_frac: bool = False
    # ---- 乘法门（块轴**注意力**分支）：把支撑图当成 attention bias
    #   none     块之间全连接（原行为）
    #   support  只允许沿支撑图（+ 自己）注意：非接触位置加 -inf 偏置
    #   margin   support 之上再按 σ(min(mx,my)/τ) 软加权（= log 权重加到 score 上）
    attn_gate: str = 'none'
    attn_gate_tau: float = 0.15
    # ---- 乘法门（只对 decoder='ode' 有效）：把"静止平衡点"做成结构性的不动点
    #   none  不加门（原来的行为）
    #   rest  a ← (1 − g)·a，其中 g = σ(margin/τ) · exp(−|v|²/2σv²) · exp(−|ω|²/2σω²)
    #         margin>0 且 v=ω=0 时 g→1，加速度输出被乘 0；运动起来后 g→0，场照常工作。
    #         与"加损失权重/加偏置"的区别：这是**乘性约束**，网络无法用数据把它推翻。
    ode_gate: str = 'none'
    gate_dim: int = 25          # 用静态特征的第几维当 margin（25=本块裕度，26=全塔最小）
    gate_tau: float = 0.05      # margin 的软化尺度（越小越接近硬门）
    gate_sv: float = 0.02       # 线速度尺度（最短边/秒）
    gate_sw: float = 0.05       # 角速度尺度（rad/秒）
    # 解码层的 cross-attention 能看谁：
    #   all   所有块（默认）
    #   self  只看自己这块（配合 block_mix=none 才是"完全逐块独立"的消融）
    dec_cross: str = 'all'


# ------------------------------------------------------------------ 时间编码
def time_features(t, freq):
    """t（秒）[...,] -> [..., 2*n_freq]；freq 是频率表（Hz）。"""
    phase = 2.0 * np.pi * t[..., None] * freq[None]
    return torch.cat([torch.sin(phase), torch.cos(phase)], dim=-1).float()


# ------------------------------------------------------------------ 解码层
class DecoderLayer(nn.Module):
    """一个未来时刻的查询：先在时间轴自注意力（同一块的相邻时刻互相平滑），
    再到"块记忆"上做 cross-attention（这一块能读到所有块的状态）。"""

    def __init__(self, d, n_heads, ff, dropout):
        super().__init__()
        self.n1 = nn.LayerNorm(d)
        self.n2 = nn.LayerNorm(d)
        self.n3 = nn.LayerNorm(d)
        self.self_attn = nn.MultiheadAttention(d, n_heads, dropout=dropout, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(d, n_heads, dropout=dropout, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.GELU(),
                                nn.Dropout(dropout), nn.Linear(ff, d))
        self.drop = nn.Dropout(dropout)

    def forward(self, q, mem, mem_pad):
        a = self.n1(q)
        q = q + self.drop(self.self_attn(a, a, a, need_weights=False)[0])
        a = self.n2(q)
        q = q + self.drop(self.cross_attn(a, mem, mem, key_padding_mask=mem_pad,
                                         need_weights=False)[0])
        q = q + self.drop(self.ff(self.n3(q)))
        return q


class PerBlockMLP(nn.Module):
    """逐块独立的两层 MLP（块轴注意力的参数量匹配对照）。"""

    def __init__(self, d, ff, dropout):
        super().__init__()
        self.n1 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, ff), nn.GELU(),
                                 nn.Dropout(dropout), nn.Linear(ff, d))
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        return x + self.drop(self.mlp(self.n1(x)))


class GraphLayer(nn.Module):
    """边条件消息传递：m_ij = MLP([h_i, h_j, e_ij])，按邻接聚合到 j，再更新 h_j。

    和块轴注意力的区别不是"能不能交流"，而是**交流的信道是显式的接触边**：
    边特征里带着相对偏心量、支撑重叠率、余量（§seqdata.structure_features）。
    注意力只能从节点特征里"猜"谁压着谁，GNN 直接把接触关系喂进去。

    乘法门（`gate`，见 `../参考文献_NGFF_NeuralODE_要点.md` §4.C）：
        原来：agg = Σ (msg · 1[adj]) / Σ1[adj]      —— 接触是**硬 0/1 掩码**
        gate='margin'：agg = Σ (msg · σ(min(mx,my)/τ)) / Σσ(...)
        也就是把"压得正不正/重叠多少"从**特征**升级成**乘性权重**：
        边特征里本来就有 frac（重叠率）、mx/my（两轴余量），
        但作为 concat 输入，MLP 可以选择无视它；乘上去之后就不能无视了。
    """

    def __init__(self, d, n_edge, ff, dropout, gate='none', gate_tau=0.15,
                 gate_frac=False):
        super().__init__()
        self.edge_mlp = nn.Sequential(nn.Linear(2 * d + n_edge, ff), nn.GELU(),
                                      nn.Linear(ff, d))
        self.node_mlp = nn.Sequential(nn.Linear(2 * d, ff), nn.GELU(),
                                      nn.Linear(ff, d))
        self.n1 = nn.LayerNorm(d)
        self.drop = nn.Dropout(dropout)
        self.gate = gate
        self.gate_tau = float(gate_tau)
        self.gate_frac = bool(gate_frac)

    def _gate_weight(self, efeat):
        """由边几何算结构权重 [B,n,n,1]（无可学参数）。

        efeat 的列：0 dx, 1 dy, 2 dz, 3 重叠率 frac, 4 mx, 5 my（见 seqdata.structure_features）
        """
        marg = torch.minimum(efeat[..., 4], efeat[..., 5])          # 两轴更紧的那个
        g = torch.sigmoid(marg / max(self.gate_tau, 1e-6))
        if self.gate_frac:
            g = g * efeat[..., 3].clamp(min=0.0, max=1.0)           # 再乘支撑重叠率
        return g.unsqueeze(-1)

    def forward(self, h, adj, efeat):
        """h [B,n,d]  adj [B,n,n]  efeat [B,n,n,n_edge]"""
        B, n, d = h.shape
        hi = h.unsqueeze(2).expand(B, n, n, d)          # 源块 i
        hj = h.unsqueeze(1).expand(B, n, n, d)          # 目标块 j
        msg = self.edge_mlp(torch.cat([hi, hj, efeat], dim=-1))     # [B,n,n,d]
        m = adj.unsqueeze(-1).to(msg.dtype)                          # [B,n,n,1]
        if self.gate != 'none':
            m = m * self._gate_weight(efeat)
        agg = (msg * m).sum(dim=2) / m.sum(dim=2).clamp(min=1.0)     # [B,n,d]
        return h + self.drop(self.node_mlp(torch.cat([self.n1(h), agg], dim=-1)))


# ------------------------------------------------------------------ ODE 用的四元数工具
def _quat_mul(a, b):
    aw, ax, ay, az = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bw, bx, by, bz = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return torch.stack([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw], dim=-1)


def _qnorm(q):
    return q / q.norm(dim=-1, keepdim=True).clamp(min=1e-9)


def _rot6_from_quat(q):
    """把四元数转成旋转矩阵的前两列（6D 表示），作为速度场的输入。"""
    q = _qnorm(q)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    ww, xx, yy, zz = w * w, x * x, y * y, z * z
    wx, wy, wz = w * x, w * y, w * z
    xy, xz, yz = x * y, x * z, y * z
    c0 = torch.stack([ww + xx - yy - zz, 2 * (xy + wz), 2 * (xz - wy)], dim=-1)
    c1 = torch.stack([2 * (xy - wz), ww - xx + yy - zz, 2 * (yz + wx)], dim=-1)
    return torch.cat([c0, c1], dim=-1)


def _quat_to_rotvec(q):
    """四元数 -> 旋转向量（相对单位姿态），等价于 log 映射。"""
    q = _qnorm(q)
    q = torch.where(q[..., :1] < 0, -q, q)                 # 统一半球
    v = q[..., 1:]
    n = v.norm(dim=-1, keepdim=True)
    ang = 2.0 * torch.atan2(n, q[..., :1].clamp(-1.0, 1.0))
    return v / n.clamp(min=1e-9) * ang


# ------------------------------------------------------------------ 主模型
class BlockTransformer(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model

        self.static_mlp = nn.Sequential(nn.Linear(cfg.n_static, d), nn.GELU(),
                                        nn.Linear(d, d))
        self.state_mlp = nn.Linear(cfg.n_state, d)
        self.time_mlp = nn.Sequential(nn.Linear(2 * cfg.n_fourier, d), nn.GELU(),
                                      nn.Linear(d, d))

        def enc_layer():
            return nn.TransformerEncoderLayer(
                d, cfg.n_heads, cfg.ff, cfg.dropout, activation='gelu',
                batch_first=True, norm_first=True)

        self.time_enc = nn.TransformerEncoder(enc_layer(), cfg.n_time_layers,
                                              enable_nested_tensor=False)
        if cfg.block_mix == 'attn':
            self.block_enc = nn.TransformerEncoder(enc_layer(), cfg.n_block_layers,
                                                   enable_nested_tensor=False)
        elif cfg.block_mix == 'mlp':
            self.block_mlp = nn.ModuleList([
                PerBlockMLP(d, cfg.ff, cfg.dropout) for _ in range(cfg.n_block_layers)])
        elif cfg.block_mix == 'gnn':
            # ff 取 256 让参数量和两层块轴注意力（约 396k）基本持平
            self.gnn = nn.ModuleList([
                GraphLayer(d, cfg.n_edge, max(64, cfg.ff // 2), cfg.dropout,
                           gate=getattr(cfg, 'gnn_gate', 'none'),
                           gate_tau=getattr(cfg, 'gnn_gate_tau', 0.15),
                           gate_frac=getattr(cfg, 'gnn_gate_frac', False))
                for _ in range(cfg.n_block_layers)])
        elif cfg.block_mix != 'none':
            raise ValueError(f'未知 block_mix={cfg.block_mix}')
        self.dec = nn.ModuleList([
            DecoderLayer(d, cfg.n_heads, cfg.ff, cfg.dropout)
            for _ in range(cfg.n_dec_layers)])

        self.head_pos = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 3))
        self.head_rot = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 3))
        self.head_cls = (nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
                         if cfg.aux_collapse else None)

        # 「先预测终态、再补中间」：一个头专门给**最后一帧**的位移，
        # 帧输出 = α_h · 终态 + (1−α_h) · 原始输出。
        # 动机：倒塌的最终构型是信息量最大的一帧，先把它定下来，
        # 中间帧只需要在锚点上修正，容量不必在"全局结果"和"局部路径"之间摊平。
        # α_h 可学习，初始化为近似线性（配合默认关闭，A/B 时才开）。
        self.final_anchor = bool(getattr(cfg, 'final_anchor', False))
        if self.final_anchor:
            self.head_final = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 3))
            self.alpha_logit = nn.Parameter(torch.linspace(-1.5, 1.5, cfg.n_future))

        # 「离散决策 + 低维连续参数」：一个头专门预测**整座塔的倒塌模式**——
        # 倒向 (cos, sin)、倒塌幅度 (log 均值位移)、方向一致度。
        # 依据：我们的模型在离散/语义量上学得非常好（崩塌判别 AUC 0.9987），
        # 在 24×n×3 个自由连续数字上却学不好；这两个头逼主干先把
        # "往哪塌、塌多狠"这几个低维量定下来。
        self.aux_mode = bool(getattr(cfg, 'aux_mode', False))
        if self.aux_mode:
            self.head_mode = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 4))

        # 「接触图」：预测未来每帧每块的**接触度数**（它和几块有接触）。
        # 这是位移目标里**没有的**额外信息，而且是离散的——正好在模型擅长的那一侧。
        self.aux_contact = bool(getattr(cfg, 'aux_contact', False))
        if self.aux_contact:
            self.head_contact = nn.Sequential(
                nn.Linear(d, d), nn.GELU(), nn.Linear(d, cfg.n_future))

        # ②' ODE 的加速度场：输入 [Δp, v, rot6(q), ω, 上下文 c] -> (加速度, 角加速度)
        # 只学二阶项，一阶项（ṗ=v, q̇=½[0,ω]⊗q）是硬的物理约束写死在积分器里
        if cfg.decoder == 'ode':
            self.ode_field = nn.Sequential(
                nn.Linear(d + 15, cfg.ode_hidden), nn.GELU(), nn.Dropout(cfg.dropout),
                nn.Linear(cfg.ode_hidden, cfg.ode_hidden), nn.GELU(),
                nn.Linear(cfg.ode_hidden, 6))
            # 可学习的阻尼：块会撞地、摩擦、互相支撑，"速度一直保持"是错的先验。
            # 初始化 τ≈1 s（每步 v *= exp(-dt/τ)），网络可以从这里学得更强或更弱。
            self.ode_damp = nn.Parameter(torch.zeros(2))

        # 时间轴聚合方式（把 K 个 token 压成每块一个向量）
        if cfg.pool not in ('mean', 'last', 'mean_last', 'attn'):
            raise ValueError(f'未知 pool={cfg.pool}')
        if cfg.pool == 'mean_last':
            self.pool_proj = nn.Linear(2 * d, d)
        elif cfg.pool == 'attn':
            self.pool_query = nn.Parameter(torch.zeros(d))

        freq = np.geomspace(cfg.f_min, cfg.f_max, cfg.n_fourier)
        self.register_buffer('freq', torch.from_numpy(freq).float())
        t_obs = (cfg.obs_start + np.arange(cfg.obs_steps)) / cfg.image_fps
        t_pred = (cfg.pred_start + np.arange(cfg.n_future)) / cfg.image_fps
        self.register_buffer('t_obs', torch.from_numpy(t_obs).float())
        self.register_buffer('t_pred', torch.from_numpy(t_pred).float())

    # -------------------------------------------------- 编码器（两种解码共用）
    def _attn_gate_bias(self, adj, efeat, mask):
        """把支撑图变成注意力的加性 bias [B*heads, n, n]（无可学参数）。

        * `support`：允许的位置 0，禁止的位置 −1e9；对角线永远允许（自己看自己）。
        * `margin` ：允许的位置再叠加 log σ(min(mx,my)/τ)，也就是把"压得正不正"
          变成对注意力分数的加性惩罚；贴合得越偏心，能传过来的信息越少。

        **pad 块的整行必须留一个可注意的位置**（它自己的对角线），否则
        no_grad 下 SDPA 的 fastpath 会把全屏蔽行算成 NaN（`0 * nan = nan`，
        验证损失直接 nan、best.pt 永远不写）。所以这里把"有效块之间"直接写进 allow，
        不再另外传 `src_key_padding_mask`。
        efeat 列：0 dx, 1 dy, 2 dz, 3 frac, 4 mx, 5 my。
        """
        B, n, _ = adj.shape
        eye = torch.eye(n, dtype=torch.bool, device=adj.device).unsqueeze(0)
        both_valid = mask.unsqueeze(2) & mask.unsqueeze(1)      # [B,n,n]
        allow = eye | (adj.bool() & both_valid)
        if self.cfg.attn_gate == 'margin':
            marg = torch.minimum(efeat[..., 4], efeat[..., 5])
            g = torch.sigmoid(marg / max(self.cfg.attn_gate_tau, 1e-6)).clamp_min(1e-6)
            bias = torch.log(g)
        else:
            bias = torch.zeros_like(efeat[..., 0])
        bias = torch.where(allow, bias, torch.full_like(bias, -1e9))
        bias = bias.masked_fill(eye, 0.0)
        # torch 的 multi_head_attention 要求 3D mask 是 (B*num_heads, n, n)
        return bias.repeat_interleave(self.cfg.n_heads, dim=0)

    def encode(self, static, obs, mask, adj=None, efeat=None):
        """返回每块的上下文向量 mem [B,n,d]（几何/材质/摩擦/块间关系都在这里）。"""
        B, K, n, _ = obs.shape
        d = self.cfg.d_model

        se = self.static_mlp(static)                            # [B,n,d]
        to = self.time_mlp(time_features(self.t_obs, self.freq))  # [K,2f]->[K,d]
        x = self.state_mlp(obs) + to.view(1, K, 1, d) + se.unsqueeze(1)   # [B,K,n,d]

        # ① 逐块时间轴编码
        x = x.permute(0, 2, 1, 3).reshape(B * n, K, d)
        x = self.time_enc(x)

        # ①' 时间轴 → 每块一个向量
        if self.cfg.pool == 'mean':
            h = x.mean(dim=1)
        elif self.cfg.pool == 'last':
            h = x[:, -1]
        elif self.cfg.pool == 'mean_last':
            h = self.pool_proj(torch.cat([x.mean(dim=1), x[:, -1]], dim=-1))
        else:                                       # attn
            w = torch.softmax((x * self.pool_query).sum(-1) / math.sqrt(d), dim=1)  # [B*n,K]
            h = (x * w.unsqueeze(-1)).sum(dim=1)

        h = h.view(B, n, d) + se                                 # [B,n,d]

        # ② 块与块编码（pad 掉的块作为 key 屏蔽）
        if self.cfg.block_mix == 'attn':
            if self.cfg.attn_gate != 'none' and adj is not None and efeat is not None:
                # padding 已经写进 bias 的 allow 里，不再传 src_key_padding_mask
                h = self.block_enc(h, mask=self._attn_gate_bias(adj, efeat, mask))
            else:
                h = self.block_enc(h, src_key_padding_mask=~mask)
        elif self.cfg.block_mix == 'mlp':
            for blk in self.block_mlp:
                h = blk(h)
        elif self.cfg.block_mix == 'gnn':
            # pad 掉的块不能进图：邻接和边特征都乘上有效掩码
            m2 = mask.unsqueeze(2) & mask.unsqueeze(1)              # [B,n,n]
            a = adj & m2
            e = efeat * m2.unsqueeze(-1).to(efeat.dtype)
            for layer in self.gnn:
                h = layer(h, a, e)
        # 归零 pad 块。先 nan_to_num：SDPA 在某些后端上会给全屏蔽行返回 NaN，
        # 而 NaN * 0 仍然是 NaN，会一路污染到池化/损失（注意力门踩过这个坑）。
        h = torch.nan_to_num(h, nan=0.0, posinf=0.0, neginf=0.0)
        return h * mask.unsqueeze(-1).to(h.dtype)

    # -------------------------------------------------- 解码 A：查询（一次出全窗）
    def decode_query(self, mem, mask):
        B, n, d = mem.shape
        tp = self.time_mlp(time_features(self.t_pred, self.freq))  # [H,d]
        q = (mem.unsqueeze(2) + tp.view(1, 1, -1, d)).reshape(B * n, self.cfg.n_future, d)
        if self.cfg.dec_cross == 'all':
            mem_rep = mem.repeat_interleave(n, dim=0)            # [B*n,n,d]
            pad_rep = (~mask).repeat_interleave(n, dim=0)        # [B*n,n]
        else:                                                    # 只看自己这块
            mem_rep = mem.reshape(B * n, 1, d)
            pad_rep = (~mask).reshape(B * n, 1)
        for layer in self.dec:
            q = layer(q, mem_rep, pad_rep)
        out = q.view(B, n, self.cfg.n_future, d)                 # [B,n,H,d]
        pos, rot = self.head_pos(out), self.head_rot(out)
        pos_final = None
        if self.final_anchor:
            pos_final = self.head_final(out.mean(dim=2))         # [B,n,3] 终态位移
            a = torch.sigmoid(self.alpha_logit).view(1, 1, -1, 1)
            pos = a * pos_final.unsqueeze(2) + (1.0 - a) * pos
        return pos, rot, pos_final

    # -------------------------------------------------- 解码 B：Neural ODE
    def _rest_gate(self, margin, v, w):
        """静止平衡门的"关闭系数" g ∈ (0,1)：margin>0 且 v=ω=0 时 g→1。

        三项都是**乘性**的，所以 g 只能"缩小"场的作用，不会有把预测推翻的自由度：
          σ(margin/τ)   质心在支撑面内 → 1（探出支撑面 → 0，此时必须让它动）
          exp(−|v|²/…)  已经动起来 → 0（门只在静止时起作用）
          exp(−|ω|²/…)  已经转起来 → 0
        """
        tau = max(self.cfg.gate_tau, 1e-6)
        sv = max(self.cfg.gate_sv, 1e-6)
        sw = max(self.cfg.gate_sw, 1e-6)
        gm = torch.sigmoid(margin / tau)
        gv = torch.exp(-v.pow(2).sum(-1) / (2.0 * sv * sv))
        gw = torch.exp(-w.pow(2).sum(-1) / (2.0 * sw * sw))
        return (gm * gv * gw).unsqueeze(-1)          # [B,n,1]

    def _ode_field_eval(self, dp, v, q, w, mem, gate_margin=None):
        """f_θ(s, c)：只学二阶项，一阶项由物理约束给出。"""
        inp = torch.cat([dp, v, _rot6_from_quat(q), w], dim=-1)   # [B,n,15]
        out = self.ode_field(torch.cat([inp, mem], dim=-1))
        a, alpha = out[..., :3], out[..., 3:]
        if self.cfg.ode_gate == 'rest' and gate_margin is not None:
            keep = 1.0 - self._rest_gate(gate_margin, v, w)       # 平衡点处 → 0
            a, alpha = a * keep, alpha * keep
        dq = 0.5 * _quat_mul(torch.cat([torch.zeros_like(w[..., :1]), w], dim=-1), q)
        return v, a, dq, alpha                                   # (ṗ, v̇, q̇, ω̇)

    def _ode_step(self, dp, v, q, w, mem, dt, gate_margin=None):
        """推进一步 dt（内部可再分 n_sub 个子步）。

        积分器选项（默认与原实现**完全一致**：1 个 Euler 子步/帧）：
          ode_solver    euler | heun | rk4
          ode_substeps  每帧切几个子步（dt 变细，阶数不变）
        Euler 局部误差 O(h²)、Heun O(h³)；子步把 h 变小，因此可以用二者把
        "误差来自场本身"和"误差来自离散化"分开。
        """
        n_sub = max(1, int(getattr(self.cfg, 'ode_substeps', 1) or 1))
        solver = 'rk4' if self.cfg.ode_rk4 else str(getattr(self.cfg, 'ode_solver', 'euler'))
        h = dt / n_sub
        for _ in range(n_sub):
            if solver == 'euler':
                k1 = self._ode_field_eval(dp, v, q, w, mem, gate_margin)
                dp, v, q, w = (dp + h * k1[0], v + h * k1[1],
                               _qnorm(q + h * k1[2]), w + h * k1[3])
            elif solver == 'heun':                     # 2 阶，2 次场评估
                k1 = self._ode_field_eval(dp, v, q, w, mem, gate_margin)
                dp1, v1 = dp + h * k1[0], v + h * k1[1]
                q1, w1 = _qnorm(q + h * k1[2]), w + h * k1[3]
                k2 = self._ode_field_eval(dp1, v1, q1, w1, mem, gate_margin)
                dp, v = dp + 0.5 * h * (k1[0] + k2[0]), v + 0.5 * h * (k1[1] + k2[1])
                q = _qnorm(q + 0.5 * h * (k1[2] + k2[2]))
                w = w + 0.5 * h * (k1[3] + k2[3])
            else:                                      # rk4，4 次场评估
                hh = h / 2.0
                k1 = self._ode_field_eval(dp, v, q, w, mem, gate_margin)
                k2 = self._ode_field_eval(dp + hh * k1[0], v + hh * k1[1],
                                          _qnorm(q + hh * k1[2]), w + hh * k1[3],
                                          mem, gate_margin)
                k3 = self._ode_field_eval(dp + hh * k2[0], v + hh * k2[1],
                                          _qnorm(q + hh * k2[2]), w + hh * k2[3],
                                          mem, gate_margin)
                k4 = self._ode_field_eval(dp + h * k3[0], v + h * k3[1],
                                          _qnorm(q + h * k3[2]), w + h * k3[3],
                                          mem, gate_margin)
                dp = dp + h / 6.0 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
                v = v + h / 6.0 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
                q = _qnorm(q + h / 6.0 * (k1[2] + 2 * k2[2] + 2 * k3[2] + k4[2]))
                w = w + h / 6.0 * (k1[3] + 2 * k2[3] + 2 * k3[3] + k4[3])
            # 阻尼（可学习）：τ=1 s 起步，模拟撞地/摩擦/互相支撑带来的"刹车"
            fv = torch.exp(-torch.exp(self.ode_damp[0]) * h)
            fw = torch.exp(-torch.exp(self.ode_damp[1]) * h)
            v, w = v * fv, w * fw
        return dp, v, q, w

    def integrate(self, mem, obs, n_frames=None, gate_margin=None):
        """从最后观测帧开始积分 n_frames 帧，返回 (Δp [B,n,T,3], Δr [B,n,T,3])。

        初始速度/角速度来自观测窗最后一帧的差分。因为场是自治的，n_frames 可以
        超过训练时的帧数（外推）。

        gate_margin [B,n]：乘法门用的支撑裕度（cfg.ode_gate='rest' 时必需）。
        """
        B, K, n, _ = obs.shape
        T = n_frames or self.cfg.n_future
        if self.cfg.ode_gate == 'rest' and gate_margin is None:
            raise ValueError("cfg.ode_gate='rest' 需要 gate_margin（静态特征的 margin 列）")
        fps = self.cfg.image_fps
        v = obs[:, K - 1, :, 3:6] * fps             # 每帧位移 -> 每秒
        w = obs[:, K - 1, :, 12:15] * fps           # 每帧弧度 -> 每秒
        dp = torch.zeros(B, n, 3, device=obs.device, dtype=obs.dtype)
        q = torch.zeros(B, n, 4, device=obs.device, dtype=obs.dtype)
        q[..., 0] = 1.0                             # 从单位姿态出发（相对观测帧）
        outs_p, outs_r = [], []
        for _ in range(T):
            dp, v, q, w = self._ode_step(dp, v, q, w, mem, 1.0 / fps, gate_margin)
            outs_p.append(dp)
            outs_r.append(_quat_to_rotvec(q))
        return torch.stack(outs_p, dim=2), torch.stack(outs_r, dim=2)   # [B,n,T,3]

    # -------------------------------------------------- 前向
    def forward(self, static, obs, mask, adj=None, efeat=None, n_frames=None):
        """static [B,n,n_static]  obs [B,K,n,n_state]  mask [B,n] (True=有效块)
        adj [B,n,n]  efeat [B,n,n,n_edge]（只有 block_mix='gnn' 时需要）
        n_frames：ODE 解码时积分的帧数（None=训练窗长度；外推实验里传更大的值）"""
        mem = self.encode(static, obs, mask, adj, efeat)
        if self.cfg.decoder == 'ode':
            gm = None
            if self.cfg.ode_gate == 'rest':
                if static.shape[-1] <= self.cfg.gate_dim:
                    raise ValueError(f"静态特征只有 {static.shape[-1]} 维，"
                                     f"取不到 gate_dim={self.cfg.gate_dim}")
                gm = static[..., self.cfg.gate_dim]
            pos, rot = self.integrate(mem, obs, n_frames, gate_margin=gm)
            pos_final = None
        else:
            pos, rot, pos_final = self.decode_query(mem, mask)
        res = dict(pos=pos, rot=rot)
        if pos_final is not None:
            res['pos_final'] = pos_final                          # [B,n,3] 末帧位移
        if self.aux_mode or self.aux_contact:
            w = mask.unsqueeze(-1).to(mem.dtype)                 # [B,n,1]
            pooled = (mem * w).sum(1) / w.sum(1).clamp(min=1.0)  # [B,d]
            if self.aux_mode:
                res['mode'] = self.head_mode(pooled)             # [B,4]
            if self.aux_contact:
                res['contact'] = self.head_contact(mem)          # [B,n,H] 接触度数
        if self.head_cls is not None:
            w = mask.unsqueeze(-1).to(mem.dtype)                 # [B,n,1]
            pooled = (mem * w).sum(1) / w.sum(1).clamp(min=1.0)
            res['logits'] = self.head_cls(pooled).squeeze(-1)    # [B]
        return res


# ------------------------------------------------------------------ 工具
def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def save_checkpoint(path, model, cfg: ModelConfig, extra=None):
    torch.save(dict(cfg=asdict(cfg), state_dict=model.state_dict(),
                    extra=extra or {}), path)


def load_checkpoint(path, map_location='cpu'):
    blob = torch.load(path, map_location=map_location)
    cfg = ModelConfig(**blob['cfg'])
    model = BlockTransformer(cfg)
    model.load_state_dict(blob['state_dict'])
    return model, cfg, blob.get('extra', {})


# ------------------------------------------------------------------ 旋转误差（评估用）
def quat_from_rotvec(rv):
    """rv [...,3] -> q [...,4] (w,x,y,z)"""
    ang = torch.linalg.norm(rv, dim=-1, keepdim=True)
    small = ang < 1e-8
    half = ang / 2.0
    s = torch.where(small, torch.full_like(ang, 0.5), torch.sin(half) / ang)
    return torch.cat([torch.cos(half), rv * s], dim=-1)


def quat_angle_deg(rv_a, rv_b):
    """两个"相对同一参考姿态"的旋转向量之间的测地角（度）。"""
    qa = quat_from_rotvec(rv_a)
    qb = quat_from_rotvec(rv_b)
    w = torch.abs((qa * qb).sum(dim=-1)).clamp(max=1.0)
    return torch.rad2deg(2.0 * torch.arccos(w))


if __name__ == '__main__':
    cfg = ModelConfig()
    model = BlockTransformer(cfg)
    print(f'参数量 {count_parameters(model):,}')
    print(f'  d_model={cfg.d_model} heads={cfg.n_heads} ff={cfg.ff} '
          f'time={cfg.n_time_layers} block={cfg.n_block_layers} dec={cfg.n_dec_layers}')
    B, K, n = 4, cfg.obs_steps, 9
    static = torch.randn(B, n, cfg.n_static)
    obs = torch.randn(B, K, n, cfg.n_state)
    mask = torch.ones(B, n, dtype=torch.bool)
    mask[0, 6:] = False
    out = model(static, obs, mask)
    print({k: tuple(v.shape) for k, v in out.items()})
