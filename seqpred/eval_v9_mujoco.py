r"""在复用组长 v9 13 家族生成的 MuJoCo 测试集上，批量评测本地 Block-Transformer 权重与同窗基线。

输出：
- v9_mujoco_eval.json          完整数字（总表 / 13 家族 / 3 档复杂度 / 早晚倒塌拆分）
- summary_table.md             可直接贴进报告/PPT 的 Markdown 汇总表
- fig1_family_pos_err.png      13 家族 3.0s 倒塌位移误差对比图
- fig2_family_auroc.png        13 家族倒塌分类 AUROC 对比图
- fig3_bucket_scaling.png      3 档块数（6-8 / 9-24 / 25-60）外推曲线

用法：
    python eval_v9_mujoco.py --cache ..\data\cache\v9_mj_k13_h24.npz \
        --index ..\data\v9_mj_test\index.jsonl --out ..\results\v9_mujoco
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from block_transformer import load_checkpoint
from eval_model import baseline_predict, match_static, metrics, model_predict, to_device
from seqdata import load_cache

SEEN_ORDER = [
    'column_stack', 'spiral_stair', 'crane_counterweight', 'space_truss',
    'bay_frame', 'jenga_lattice', 'tree_fork', 'composite', 'aspect_mix',
]
UNSEEN_ORDER = [
    'corbel_arch', 'inverted_pedestal', 'mobile_balance', 'leaning_planks',
]
FAMILY_ORDER = SEEN_ORDER + UNSEEN_ORDER
BUCKET_ORDER = ['primitive_6_8', 'medium_9_24', 'complex_25_60']

DEFAULT_CKPTS = [
    ('g2_s28', '../runs/g2_s28/best.pt'),
    ('g2_s16', '../runs/g2_s16/best.pt'),
    ('v5tall6_base', '../runs/v5tall6_base/best.pt'),
    ('p7emp_s0', '../runs/p7emp_s0/best.pt'),
]


def _safe_auc(y, scores):
    y = np.asarray(y, dtype=int)
    if len(np.unique(y)) < 2:
        return None
    # 纯 numpy 精确 Mann-Whitney U 计算 AUROC，避免引入 sklearn/pandas 在 NumPy 2 下的兼容警告
    pos = np.asarray(scores, dtype=np.float64)[y == 1]
    neg = np.asarray(scores, dtype=np.float64)[y == 0]
    diff = pos[:, None] - neg[None, :]
    return float((np.sum(diff > 0) + 0.5 * np.sum(diff == 0)) / (len(pos) * len(neg)))


def _subset_summary(ep, er, labels, logits, h_idx, h_idx_2s):
    """统计一个样本子集上的关键指标（主口径：3.0s 仅倒塌 + 稳定 + 全体 + 分类 AUROC）。"""
    lab = np.asarray(labels, dtype=int)
    n = int(len(lab))
    n_col = int((lab == 1).sum())
    n_stb = int((lab == 0).sum())
    out = dict(n=n, n_collapse=n_col, n_stable=n_stb)
    if n == 0:
        return out

    out['pos_3s_all'] = float(ep[:, h_idx].mean())
    out['pos_2s_all'] = float(ep[:, h_idx_2s].mean())
    out['rot_3s_all'] = float(er[:, h_idx].mean())
    if n_col > 0:
        out['pos_3s_collapse'] = float(ep[lab == 1, h_idx].mean())
        out['pos_2s_collapse'] = float(ep[lab == 1, h_idx_2s].mean())
        out['rot_3s_collapse'] = float(er[lab == 1, h_idx].mean())
    else:
        out['pos_3s_collapse'] = None
        out['pos_2s_collapse'] = None
        out['rot_3s_collapse'] = None
    if n_stb > 0:
        out['pos_3s_stable'] = float(ep[lab == 0, h_idx].mean())
        out['rot_3s_stable'] = float(er[lab == 0, h_idx].mean())
    else:
        out['pos_3s_stable'] = None
        out['rot_3s_stable'] = None

    if logits is not None:
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -40, 40)))
        out['cls_auc'] = _safe_auc(lab, probs)
        out['cls_acc_05'] = float(((probs > 0.5).astype(int) == lab).mean())
    else:
        out['cls_auc'] = None
        out['cls_acc_05'] = None
    return out


def _plot_figures(report, out_dir):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False

    fams = [f for f in FAMILY_ORDER if f in report['by_family'] and report['by_family'][f]['meta']['n_collapse'] > 0]
    model_names = [m for m in report['overall'] if m not in ('persistence_last', 'linear_last', 'linear_0')]
    models_to_plot = model_names + [b for b in ('persistence_last', 'linear_last') if b in report['overall']]

    # --- Fig 1: 13 家族 3.0s 倒塌位移误差 ---
    x = np.arange(len(fams))
    w = 0.8 / max(1, len(models_to_plot))
    fig, ax = plt.subplots(figsize=(14, 5.2))
    palette = ['#1f77b4', '#ff7f0e', '#2ca02c', '#9467bd', '#17becf']
    colors = {
        'v5tall6_base': '#1f77b4',
        'g2_s28': '#ff7f0e',
        'g2_s16': '#9467bd',
        'p7emp_s0': '#2ca02c',
        'Base': '#d62728',
        'PlanA_SO2': '#ff7f0e',
        'PlanB_SO2_v9': '#2ca02c',
        'persistence_last': '#7f7f7f',
        'linear_last': '#8c564b',
    }
    for j, m in enumerate(model_names):
        if m not in colors:
            colors[m] = palette[j % len(palette)]
    labels_cn = {
        'v5tall6_base': 'v5tall6_base (高塔 7-28 块)',
        'g2_s28': 'g2_s28 (短塔 28 维)',
        'g2_s16': 'g2_s16 (短塔 16 维，无单支撑特征)',
        'p7emp_s0': 'p7emp_s0 (感知部署权重)',
        'Base': '微调前 Base (v5tall6_base)',
        'PlanA_SO2': '方案 A (纯 SO(2) 增强)',
        'PlanB_SO2_v9': '方案 B (SO(2) + seen 9 族)',
        'persistence_last': 'persistence_last (静止基线)',
        'linear_last': 'linear_last (匀速外推)',
    }
    for j, m in enumerate(models_to_plot):
        vals = [report['by_family'][f]['models'][m]['pos_3s_collapse'] or 0.0 for f in fams]
        # 截断极端 linear_last 发散以保证可读性，顶部标注原值
        clipped = [min(v, 3.5) for v in vals]
        bars = ax.bar(x + (j - (len(models_to_plot) - 1) / 2) * w, clipped, width=w,
                      label=labels_cn.get(m, m), color=colors.get(m))
        for bar, v in zip(bars, vals):
            if v > 3.5:
                ax.text(bar.get_x() + bar.get_width() / 2, 3.52, f'{v:.1f}',
                        ha='center', va='bottom', fontsize=6.5, color='#d62728', rotation=90)

    n_seen = sum(1 for f in fams if f in SEEN_ORDER)
    if 0 < n_seen < len(fams):
        ax.axvline(n_seen - 0.5, color='black', linestyle='--', linewidth=1.2, alpha=0.7)
        ax.text(n_seen / 2 - 0.5, 4.08, 'v9 训练族 (Seen)', ha='center', fontsize=9.5, fontweight='bold')
        ax.text(n_seen + (len(fams) - n_seen) / 2 - 0.5, 4.08, 'v9 留出族 (Unseen)',
                ha='center', fontsize=9.5, fontweight='bold', color='#8b0000')

    ax.set_xticks(x)
    ax.set_xticklabels(fams, rotation=32, ha='right', fontsize=8.5)
    ax.set_ylabel('3.0 s 归一化位移误差 (÷ 最短边，仅倒塌)')
    ax.set_title('Block-Transformer 零样本泛化到 v9 13 家族（MuJoCo 仿真，3.0 s 倒塌位移误差）', pad=28)
    ax.set_ylim(0, 4.35)
    ax.grid(axis='y', alpha=0.3)
    ax.legend(fontsize=8.5, ncol=5, loc='upper center', bbox_to_anchor=(0.5, 1.11), frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 'fig1_family_pos_err.png'), dpi=160)
    plt.close(fig)

    # --- Fig 2: 13 家族倒塌分类 AUROC ---
    cls_models = [m for m in model_names if report['overall'][m].get('cls_auc') is not None]
    if cls_models:
        fams_auc = [f for f in FAMILY_ORDER
                    if f in report['by_family']
                    and report['by_family'][f]['models'][cls_models[0]].get('cls_auc') is not None]
        if fams_auc:
            x2 = np.arange(len(fams_auc))
            w2 = 0.78 / len(cls_models)
            fig, ax = plt.subplots(figsize=(13.5, 4.8))
            for j, m in enumerate(cls_models):
                vals = [report['by_family'][f]['models'][m]['cls_auc'] or 0.0 for f in fams_auc]
                ax.bar(x2 + (j - (len(cls_models) - 1) / 2) * w2, vals, width=w2,
                       label=labels_cn.get(m, m), color=colors.get(m))
            ax.axhline(0.5, color='gray', linestyle=':', linewidth=1.1, label='随机水平 (0.5)')
            n_s2 = sum(1 for f in fams_auc if f in SEEN_ORDER)
            if 0 < n_s2 < len(fams_auc):
                ax.axvline(n_s2 - 0.5, color='black', linestyle='--', linewidth=1.2, alpha=0.7)
            ax.set_xticks(x2)
            ax.set_xticklabels(fams_auc, rotation=32, ha='right', fontsize=8.5)
            ax.set_ylim(0.0, 1.08)
            ax.set_ylabel('倒塌分类 AUROC (观测 0-1.0 s)')
            ax.set_title('各塔家族倒塌判别 AUROC（含 v9 留出家族 leaning_planks / corbel_arch）')
            ax.grid(axis='y', alpha=0.3)
            ax.legend(fontsize=8.5, ncol=3, loc='lower left')
            fig.tight_layout()
            fig.savefig(os.path.join(out_dir, 'fig2_family_auroc.png'), dpi=160)
            plt.close(fig)

    # --- Fig 3: 3 档块数外推（primitive 6-8 / medium 9-24 / complex 25-60） ---
    bkts = [b for b in BUCKET_ORDER if b in report['by_bucket']]
    if bkts:
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
        xb = np.arange(len(bkts))
        for m in model_names + ['persistence_last']:
            if m not in report['overall']:
                continue
            ys = [report['by_bucket'][b]['models'][m]['pos_3s_collapse'] for b in bkts]
            axes[0].plot(xb, ys, marker='o', linewidth=2, label=labels_cn.get(m, m), color=colors.get(m))
        axes[0].set_xticks(xb)
        axes[0].set_xticklabels(['6-8 块\n(primitive)', '9-24 块\n(medium)', '25-60 块\n(complex)'])
        axes[0].set_ylabel('3.0 s 倒塌位移误差 (÷ 最短边)')
        axes[0].set_title('跨塔规模外推：位置预测误差')
        axes[0].grid(alpha=0.3)
        axes[0].legend(fontsize=8)

        for m in cls_models:
            ys = [report['by_bucket'][b]['models'][m]['cls_auc'] for b in bkts]
            axes[1].plot(xb, ys, marker='s', linewidth=2, label=labels_cn.get(m, m), color=colors.get(m))
        axes[1].set_xticks(xb)
        axes[1].set_xticklabels(['6-8 块\n(primitive)', '9-24 块\n(medium)', '25-60 块\n(complex)'])
        axes[1].set_ylim(0.5, 1.02)
        axes[1].set_ylabel('倒塌分类 AUROC')
        axes[1].set_title('跨塔规模外推：倒塌判别 AUROC')
        axes[1].grid(alpha=0.3)
        axes[1].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, 'fig3_bucket_scaling.png'), dpi=160)
        plt.close(fig)

    # --- Fig 4: SO(2) 朝向对齐前后（零重训）AUROC 对比（总表 + 分家族） ---
    al_overall = report.get('overall_yaw_aligned', {})
    al_fam = report.get('by_family_yaw_aligned', {})
    if al_overall and cls_models:
        fig, axes = plt.subplots(1, 2, figsize=(14.5, 4.8), gridspec_kw={'width_ratios': [1.0, 2.2]})
        xm = np.arange(len(cls_models))
        raw_vals = [report['overall'][m]['cls_auc'] for m in cls_models]
        al_vals = [al_overall[m]['cls_auc'] for m in cls_models]
        axes[0].bar(xm - 0.18, raw_vals, width=0.35, label='原始 v9 随机朝向', color='#b0bec5')
        axes[0].bar(xm + 0.18, al_vals, width=0.35, label='SO(2) 对齐至 yaw≈0 (零重训)', color='#1f77b4')
        for xi, rv, av in zip(xm, raw_vals, al_vals):
            axes[0].text(xi - 0.18, rv + 0.015, f'{rv:.2f}', ha='center', fontsize=8)
            axes[0].text(xi + 0.18, av + 0.015, f'{av:.2f}\n(+{av - rv:.2f})', ha='center', fontsize=8, color='#0d47a1', fontweight='bold')
        axes[0].set_xticks(xm)
        axes[0].set_xticklabels(cls_models, rotation=18, fontsize=8.5)
        axes[0].set_ylim(0.4, 1.02)
        axes[0].axhline(0.5, color='gray', linestyle=':', linewidth=1.0)
        axes[0].set_ylabel('全 13 家族倒塌判别 AUROC')
        axes[0].set_title('总体 AUROC：SO(2) 坐标系对齐增益')
        axes[0].grid(axis='y', alpha=0.3)
        axes[0].legend(fontsize=8, loc='upper left')

        if al_fam and len(cls_models) >= 1:
            m0 = cls_models[0]
            m_last = cls_models[-1]
            fams_al = [f for f in FAMILY_ORDER if f in al_fam and al_fam[f]['models'][m0].get('cls_auc') is not None]
            xf = np.arange(len(fams_al))
            r_0 = [report['by_family'][f]['models'][m0]['cls_auc'] for f in fams_al]
            a_0 = [al_fam[f]['models'][m0]['cls_auc'] for f in fams_al]
            r_last = [report['by_family'][f]['models'][m_last]['cls_auc'] for f in fams_al]
            axes[1].bar(xf - 0.25, r_0, width=0.25, label=f'{m0} 原始', color='#b0bec5')
            axes[1].bar(xf, a_0, width=0.25, label=f'{m0} SO(2) 对齐', color='#1f77b4')
            axes[1].bar(xf + 0.25, r_last, width=0.25, label=f'{m_last} 原始（直接推理）', color='#2ca02c')
            axes[1].axhline(0.5, color='gray', linestyle=':', linewidth=1.0)
            n_sa = sum(1 for f in fams_al if f in SEEN_ORDER)
            if 0 < n_sa < len(fams_al):
                axes[1].axvline(n_sa - 0.5, color='black', linestyle='--', linewidth=1.1, alpha=0.7)
            axes[1].set_xticks(xf)
            axes[1].set_xticklabels(fams_al, rotation=32, ha='right', fontsize=8)
            axes[1].set_ylim(0.3, 1.06)
            axes[1].set_ylabel('各家族倒塌判别 AUROC')
            axes[1].set_title('13 家族分族 AUROC（微调前 vs 推理期对齐 vs 微调后直接推理）')
            axes[1].grid(axis='y', alpha=0.3)
            axes[1].legend(fontsize=8, ncol=3, loc='lower left')

        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, 'fig4_so2_yaw_alignment.png'), dpi=160)
        plt.close(fig)


def _canon_yaw_align(T):
    """物理精确的 SO(2) 绕 z 轴对齐（不改任何模型权重）：
    将每座塔绕 z 轴旋转 -psi0，使塔内块的主朝向对齐 +x（对齐 v3/v4 训练时的 yaw≈0 分布）。
    因为 R_z(-psi0) 是正交变换：
      - 世界系向量 (disp, vel, dp, static[16:18]) 乘 R_z(-psi0)
      - 旋转矩阵前两列 (rot6: obs[6:9], obs[9:12]) 乘 R_z(-psi0)
      - 体系相对旋转 (ang: obs[12:15], dr: y[3:6]) 严格不变
    """
    obs = T['obs'].clone()          # [N, K, n, 15]
    y = T['y'].clone()              # [N, n, H, 6]
    static = T['static'].clone()    # [N, n, S]
    mask = T['mask']                # [N, n]

    # 取 t=0 所有有效块的平均朝向角 psi0 = atan2(mean(R10), mean(R00))
    m_f = mask.float()
    c_mean = (obs[:, 0, :, 6] * m_f).sum(dim=1)
    s_mean = (obs[:, 0, :, 7] * m_f).sum(dim=1)
    # 若对称抵消导致模长过小，退回到第 0 块的朝向
    norm = torch.hypot(c_mean, s_mean)
    use_b0 = norm < 1e-3
    c_ref = torch.where(use_b0, obs[:, 0, 0, 6], c_mean)
    s_ref = torch.where(use_b0, obs[:, 0, 0, 7], s_mean)
    psi = torch.atan2(s_ref, c_ref)            # [N]
    cp = torch.cos(-psi)
    sp = torch.sin(-psi)

    def _rot_xy(vec, c_b, s_b):
        x, yv = vec[..., 0], vec[..., 1]
        out = vec.clone()
        out[..., 0] = c_b * x - s_b * yv
        out[..., 1] = s_b * x + c_b * yv
        return out

    c_obs = cp.view(-1, 1, 1)
    s_obs = sp.view(-1, 1, 1)
    obs[..., 0:3] = _rot_xy(obs[..., 0:3], c_obs, s_obs)
    obs[..., 3:6] = _rot_xy(obs[..., 3:6], c_obs, s_obs)
    obs[..., 6:9] = _rot_xy(obs[..., 6:9], c_obs, s_obs)
    obs[..., 9:12] = _rot_xy(obs[..., 9:12], c_obs, s_obs)

    c_y = cp.view(-1, 1, 1)
    s_y = sp.view(-1, 1, 1)
    y[..., 0:3] = _rot_xy(y[..., 0:3], c_y, s_y)

    if static.shape[-1] >= 18:
        c_st = cp.view(-1, 1)
        s_st = sp.view(-1, 1)
        static[..., 16:18] = _rot_xy(static[..., 16:18], c_st, s_st)

    out = dict(T)
    out['obs'] = obs
    out['y'] = y
    out['static'] = static
    return out


def _write_markdown(report, out_dir):
    lines = [
        '# v9 13 家族 × MuJoCo 本地评测汇总',
        '',
        f"- 样本总数：**{report['dataset']['n_samples']}**（倒塌 {report['dataset']['n_collapse']} / 稳定 {report['dataset']['n_stable']}）",
        f"- 协议：`k={report['dataset']['obs_steps']}`（0–1.0 s）→ 预测至 3.0 s（24 帧）；主指标 = 3.0 s 仅倒塌归一化位移误差（÷ 最短边）",
        '',
        '## 1. 总体表现（全部 13 家族）',
        '',
        '| 模型 / 基线 | 3.0s 倒塌位移 | 2.0s 倒塌位移 | 3.0s 稳定位移 | 3.0s 倒塌旋转(°) | 倒塌 AUROC | Acc@0.5 |',
        '|---|---:|---:|---:|---:|---:|---:|',
    ]
    def _fmt(v, d=4):
        return '—' if v is None else f'{v:.{d}f}'

    for name, r in report['overall'].items():
        lines.append(
            f"| `{name}` | {_fmt(r['pos_3s_collapse'])} | {_fmt(r['pos_2s_collapse'])} | "
            f"{_fmt(r['pos_3s_stable'])} | {_fmt(r['rot_3s_collapse'], 2)} | "
            f"{_fmt(r['cls_auc'])} | {_fmt(r['cls_acc_05'])} |"
        )

    model_names = [m for m in report['overall'] if m not in ('persistence_last', 'linear_last', 'linear_0')]
    lines += [
        '',
        '## 2. 按复杂度档位拆分（跨规模外推）',
        '',
        '| 档位 | 样本 (倒/稳) | ' + ' | '.join(f'`{m}` 3s倒塌' for m in model_names) + ' | `persistence` | ' + ' | '.join(f'`{m}` AUROC' for m in model_names) + ' |',
        '|---|---:|' + '---:|' * (2 * len(model_names) + 1),
    ]
    for b in BUCKET_ORDER:
        if b not in report['by_bucket']:
            continue
        bm = report['by_bucket'][b]['meta']
        ms = report['by_bucket'][b]['models']
        cols = [f"{_fmt(ms.get(m, {}).get('pos_3s_collapse'))}" for m in model_names]
        cols.append(f"{_fmt(ms.get('persistence_last', {}).get('pos_3s_collapse'))}")
        cols += [f"{_fmt(ms.get(m, {}).get('cls_auc'))}" for m in model_names]
        lines.append(f"| `{b}` | {bm['n']} ({bm['n_collapse']}/{bm['n_stable']}) | " + ' | '.join(cols) + ' |')

    lines += [
        '',
        '## 3. 按 v9 划分拆分（已见 9 族 vs 完全未见 4 族）',
        '',
        '| 划分 | 样本 (倒/稳) | ' + ' | '.join(f'`{m}` 3s倒塌' for m in model_names) + ' | `persistence` | ' + ' | '.join(f'`{m}` 3s稳定' for m in model_names) + ' | ' + ' | '.join(f'`{m}` AUROC' for m in model_names) + ' |',
        '|---|---:|' + '---:|' * (3 * len(model_names) + 1),
    ]
    for sp in ('seen', 'unseen'):
        if sp not in report['by_v9_split']:
            continue
        sm = report['by_v9_split'][sp]['meta']
        ms = report['by_v9_split'][sp]['models']
        cols = [f"{_fmt(ms.get(m, {}).get('pos_3s_collapse'))}" for m in model_names]
        cols.append(f"{_fmt(ms.get('persistence_last', {}).get('pos_3s_collapse'))}")
        cols += [f"{_fmt(ms.get(m, {}).get('pos_3s_stable'))}" for m in model_names]
        cols += [f"{_fmt(ms.get(m, {}).get('cls_auc'))}" for m in model_names]
        lines.append(f"| `{sp}` | {sm['n']} ({sm['n_collapse']}/{sm['n_stable']}) | " + ' | '.join(cols) + ' |')

    lines += [
        '',
        '## 4. 按 13 个塔家族拆分（原始随机朝向直接推理）',
        '',
        '| 家族 | v9 组 | 样本 (倒/稳) | ' + ' | '.join(f'`{m}` 3s倒塌' for m in model_names) + ' | `persistence` | ' + ' | '.join(f'`{m}` 3s稳定' for m in model_names) + ' | ' + ' | '.join(f'`{m}` AUROC' for m in model_names) + ' |',
        '|---|---|---:|' + '---:|' * (3 * len(model_names) + 1),
    ]
    for f in FAMILY_ORDER:
        if f not in report['by_family']:
            continue
        fm = report['by_family'][f]['meta']
        ms = report['by_family'][f]['models']
        cols = [f"{_fmt(ms.get(m, {}).get('pos_3s_collapse'))}" for m in model_names]
        cols.append(f"{_fmt(ms.get('persistence_last', {}).get('pos_3s_collapse'))}")
        cols += [f"{_fmt(ms.get(m, {}).get('pos_3s_stable'))}" for m in model_names]
        cols += [f"{_fmt(ms.get(m, {}).get('cls_auc'))}" for m in model_names]
        lines.append(f"| `{f}` | {fm['v9_split']} | {fm['n']} ({fm['n_collapse']}/{fm['n_stable']}) | " + ' | '.join(cols) + ' |')

    lines += [
        '',
        '## 5. SO(2) 朝向对齐诊断（零重训对照：对齐后 vs 直接推理）',
        '',
        '| 模型 | 原始 3s 倒塌 | 对齐后 3s 倒塌 | 原始 3s 稳定 | 对齐后 3s 稳定 | 原始 AUROC | 对齐后 AUROC |',
        '|---|---:|---:|---:|---:|---:|---:|',
    ]
    for name, r_al in report.get('overall_yaw_aligned', {}).items():
        r_raw = report['overall'][name]
        lines.append(
            f"| `{name}` | {_fmt(r_raw['pos_3s_collapse'])} | {_fmt(r_al['pos_3s_collapse'])} | "
            f"{_fmt(r_raw['pos_3s_stable'])} | {_fmt(r_al['pos_3s_stable'])} | "
            f"{_fmt(r_raw['cls_auc'])} | {_fmt(r_al['cls_auc'])} |"
        )

    with open(os.path.join(out_dir, 'summary_table.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache', required=True)
    ap.add_argument('--index', required=True, help='对应数据集的 index.jsonl')
    ap.add_argument('--out', required=True)
    ap.add_argument('--batch', type=int, default=32)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--ckpts', nargs='*', default=None,
                    help='name=path 列表；留空则评测默认的 4 个本地核心权重')
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    # 读取 index.jsonl 元数据，按 sample_id 对齐 cache
    row_by_id = {}
    with open(args.index, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                r = json.loads(line)
                row_by_id[r['sample_id']] = r

    data = load_cache(args.cache)
    meta = data['meta']
    sids = [str(s) for s in data['sample_id']]
    families = np.array([row_by_id[s]['family'] for s in sids])
    buckets = np.array([row_by_id[s]['bucket'] for s in sids])
    v9_splits = np.array([row_by_id[s]['v9_split'] for s in sids])
    onsets = np.array([
        -1.0 if row_by_id[s].get('collapse_start_s') is None else float(row_by_id[s]['collapse_start_s'])
        for s in sids
    ])
    labels = data['label']
    N = len(labels)
    all_idx = np.arange(N)

    times = np.array(meta['pred_times'], dtype=float)
    h_idx = int(np.argmin(np.abs(times - 3.0)))
    h_idx_2s = int(np.argmin(np.abs(times - 2.0)))
    print(f'[eval_v9] 样本={N}（倒塌 {int(labels.sum())} / 稳定 {int((labels == 0).sum())}），'
          f'n_max={meta["n_max"]}，device={args.device}，3.0s 对应帧={h_idx} ({times[h_idx]:.2f}s)',
          flush=True)

    T = to_device(data, args.device)

    if args.ckpts:
        ckpt_list = [tuple(item.split('=', 1)) for item in args.ckpts]
    else:
        ckpt_list = []
        for name, rel in DEFAULT_CKPTS:
            full = os.path.normpath(os.path.join(HERE, rel))
            if os.path.exists(full):
                ckpt_list.append((name, full))

    # 跑全部模型与基线（原始 + SO(2) 朝向对齐诊断）
    T_aligned = _canon_yaw_align(T)
    eval_cache = {}
    eval_cache_aligned = {}
    for name, path in ckpt_list:
        print(f'  -> 推理 {name} ({path})...', flush=True)
        model, cfg, extra = load_checkpoint(path, map_location=args.device)
        model.to(args.device)
        Tm = match_static(T, cfg)
        pp, pr, logits = model_predict(model, Tm, all_idx, batch=args.batch)
        ep, er = metrics(pp, pr, Tm, all_idx)
        eval_cache[name] = (
            ep.numpy(), er.numpy(),
            logits.numpy() if logits is not None else None,
        )
        # SO(2) 朝向对齐对照
        Tm_al = match_static(T_aligned, cfg)
        pp_al, pr_al, lg_al = model_predict(model, Tm_al, all_idx, batch=args.batch)
        ep_al, er_al = metrics(pp_al, pr_al, Tm_al, all_idx)
        eval_cache_aligned[name] = (
            ep_al.numpy(), er_al.numpy(),
            lg_al.numpy() if lg_al is not None else None,
        )
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    for bkind in ('persistence_last', 'linear_last', 'linear_0'):
        pp, pr = baseline_predict(T, all_idx, bkind)
        ep, er = metrics(pp, pr, T, all_idx)
        eval_cache[bkind] = (ep.numpy(), er.numpy(), None)

    def _eval_mask(mask_bool):
        sel = np.where(mask_bool)[0]
        return {
            name: _subset_summary(
                ep[sel], er[sel], labels[sel],
                (lg[sel] if lg is not None else None),
                h_idx, h_idx_2s,
            )
            for name, (ep, er, lg) in eval_cache.items()
        }

    report = dict(
        dataset=dict(
            cache=os.path.abspath(args.cache),
            index=os.path.abspath(args.index),
            n_samples=int(N),
            n_collapse=int(labels.sum()),
            n_stable=int((labels == 0).sum()),
            obs_steps=int(meta['obs_steps']),
            n_max=int(meta['n_max']),
            t_eval_s=float(times[h_idx]),
        ),
        overall=_eval_mask(np.ones(N, dtype=bool)),
        overall_yaw_aligned={
            name: _subset_summary(
                ep, er, labels, lg, h_idx, h_idx_2s
            )
            for name, (ep, er, lg) in eval_cache_aligned.items()
        },
        by_v9_split={},
        by_bucket={},
        by_onset={},
        by_family={},
        by_family_yaw_aligned={},
    )

    for sp in ('seen', 'unseen'):
        m = (v9_splits == sp)
        if m.any():
            report['by_v9_split'][sp] = dict(
                meta=dict(n=int(m.sum()), n_collapse=int(labels[m].sum()), n_stable=int((labels[m] == 0).sum())),
                models=_eval_mask(m),
            )

    for b in BUCKET_ORDER:
        m = (buckets == b)
        if m.any():
            report['by_bucket'][b] = dict(
                meta=dict(n=int(m.sum()), n_collapse=int(labels[m].sum()), n_stable=int((labels[m] == 0).sum())),
                models=_eval_mask(m),
            )

    # 早倒塌（<=1.0 s 观测窗内已经启动）vs 晚倒塌（>1.0 s 观测窗内尚未启动）
    for key, m in (
        ('early_le_1s', (labels == 1) & (onsets >= 0.0) & (onsets <= 1.0)),
        ('late_gt_1s', (labels == 1) & (onsets > 1.0)),
    ):
        if m.any():
            report['by_onset'][key] = dict(
                meta=dict(n=int(m.sum()), n_collapse=int(m.sum()), n_stable=0),
                models=_eval_mask(m),
            )

    for f in FAMILY_ORDER:
        m = (families == f)
        if m.any():
            report['by_family'][f] = dict(
                meta=dict(
                    v9_split=('seen' if f in SEEN_ORDER else 'unseen'),
                    n=int(m.sum()),
                    n_collapse=int(labels[m].sum()),
                    n_stable=int((labels[m] == 0).sum()),
                ),
                models=_eval_mask(m),
            )
            sel = np.where(m)[0]
            report['by_family_yaw_aligned'][f] = dict(
                meta=report['by_family'][f]['meta'],
                models={
                    name: _subset_summary(
                        ep[sel], er[sel], labels[sel],
                        (lg[sel] if lg is not None else None),
                        h_idx, h_idx_2s,
                    )
                    for name, (ep, er, lg) in eval_cache_aligned.items()
                },
            )

    out_json = os.path.join(args.out, 'v9_mujoco_eval.json')
    with open(out_json, 'w', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    _write_markdown(report, args.out)
    _plot_figures(report, args.out)
    print(f'[eval_v9] 完成！已输出到 {args.out}', flush=True)

    # 控制台打印核心总表
    print('\n=== 总体结果 (3.0 s) ===')
    for name, r in report['overall'].items():
        auc_s = '—' if r['cls_auc'] is None else f"{r['cls_auc']:.4f}"
        print(f"  {name:18s} | 倒塌位移={r['pos_3s_collapse']:.4f} | 稳定位移={r['pos_3s_stable']:.4f} "
              f"| 倒塌旋转={r['rot_3s_collapse']:6.2f}° | AUROC={auc_s}")

    print('\n=== SO(2) 朝向对齐后 (零重训，3.0 s) ===')
    for name, r in report['overall_yaw_aligned'].items():
        auc_s = '—' if r['cls_auc'] is None else f"{r['cls_auc']:.4f}"
        print(f"  {name:18s} | 倒塌位移={r['pos_3s_collapse']:.4f} | 稳定位移={r['pos_3s_stable']:.4f} "
              f"| 倒塌旋转={r['rot_3s_collapse']:6.2f}° | AUROC={auc_s}")


if __name__ == '__main__':
    main()
