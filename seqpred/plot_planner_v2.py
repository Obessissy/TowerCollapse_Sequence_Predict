"""plot_planner_v2.py —— 绘制 Planner Scorer v2 实验对比图与 Noisy IPE 分析图。"""
import argparse
import json
import os
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--eval-json', required=True, help='score_candidates_v2.py 产出的 json')
    ap.add_argument('--v2-runs', nargs='+', required=True, help='格式 name=path/to/eval_test.json')
    ap.add_argument('--out-dir', required=True)
    args = ap.parse_args()

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    matplotlib.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei',
                                              'Noto Sans CJK SC', 'DejaVu Sans']
    matplotlib.rcParams['axes.unicode_minus'] = False

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    db = json.loads(Path(args.eval_json).read_text(encoding='utf-8'))

    # 1. 图 1：decision_bench 0-sim 排序对比（AUROC & Top-1 安全命中率）
    keep_prefixes = [
        'baseline_margin_top',
        'baseline_cum_com_margin',
    ]
    rows_plot = []
    for s in db['summaries']:
        nm = s['name']
        if nm in ('baseline_margin_top', 'baseline_cum_com_margin', 'v1_posterior_1s_sim_REF'):
            rows_plot.append(s)
        elif nm.endswith('(p_collapse)'):
            rows_plot.append(s)
        elif 's04 (robust_risk)' in nm or 's04 (p_mean)' in nm:
            rows_plot.append(s)

    label_map = {
        'baseline_margin_top': '几何基线\nmargin_top\n(0-sim)',
        'baseline_cum_com_margin': '静力学基线\ncum_CoM\n(0-sim)',
        'v2_base (p_collapse)': 'v2 Base\n(0-sim)',
        'v2_distill (p_collapse)': 'v2 +老Teacher\n(0-sim)',
        'v2_distill_so2 (p_collapse)': 'v2 +SO(2)\n(0-sim)',
        'v1_posterior_1s_sim_REF': 'v1 后验上界\n(需1s仿真)',
    }
    labels, aucs, top1s, colors = [], [], [], []
    for s in rows_plot:
        nm = s['name']
        if 'robust_risk' in nm:
            lbl = 'Noisy IPE\n(σ=4%, 0-sim)'
            col = '#9b59b6'
        elif 'p_mean' in nm:
            continue
        elif 'baseline' in nm:
            lbl = label_map.get(nm, nm)
            col = '#95a5a6'
        elif 'v1_posterior' in nm:
            lbl = label_map.get(nm, nm)
            col = '#e67e22'
        else:
            lbl = label_map.get(nm, nm)
            col = '#2980b9'
        labels.append(lbl)
        aucs.append(s['overall_auc'])
        top1s.append(s['top1_rate'] * 100.0)
        colors.append(col)

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    x = np.arange(len(labels))
    bars0 = axes[0].bar(x, aucs, color=colors, width=0.58, edgecolor='#2c3e50', linewidth=0.7)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=9)
    axes[0].set_ylim(0.5, 1.05)
    axes[0].set_ylabel('Candidate Collapse AUROC')
    axes[0].set_title('decision_bench (40塔×360候选) 放前打分 AUROC')
    axes[0].grid(axis='y', alpha=0.3)
    for b, v in zip(bars0, aucs):
        axes[0].text(b.get_x() + b.get_width() / 2, v + 0.012, f'{v:.3f}',
                     ha='center', va='bottom', fontsize=9, fontweight='bold')

    bars1 = axes[1].bar(x, top1s, color=colors, width=0.58, edgecolor='#2c3e50', linewidth=0.7)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, fontsize=9)
    axes[1].set_ylim(0, 112)
    axes[1].set_ylabel('Top-1 安全推荐命中率 (%)')
    axes[1].set_title('每塔推荐最低风险候选的 Top-1 安全命中率')
    axes[1].grid(axis='y', alpha=0.3)
    for b, v in zip(bars1, top1s):
        axes[1].text(b.get_x() + b.get_width() / 2, v + 2.0, f'{v:.0f}%',
                     ha='center', va='bottom', fontsize=9, fontweight='bold')

    fig.tight_layout()
    fig.savefig(out_dir / 'fig1_decision_bench_comparison.png', dpi=160)
    plt.close(fig)

    # 2. 图 2：v3test 冻结测试集上的 A/B 对照（Base vs 老 Teacher 蒸馏 vs SO(2)）
    run_items = []
    for item in args.v2_runs:
        nm, pth = item.split('=', 1)
        ev = json.loads(Path(pth).read_text(encoding='utf-8'))
        run_items.append((nm, ev))

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.2))
    r_names = [nm for nm, _ in run_items]
    r_aucs = [ev['test']['auc'] for _, ev in run_items]
    r_col1 = [ev['test']['pos_col_1s'] for _, ev in run_items]
    r_col3 = [ev['test']['pos_col_3s'] for _, ev in run_items]
    pers1 = run_items[0][1]['persistence_t0']['pos_col_1s']
    pers3 = run_items[0][1]['persistence_t0']['pos_col_3s']
    cum_auc = run_items[0][1]['baseline_cum_margin_auc']

    xx = np.arange(len(r_names))
    cols_ab = ['#3498db', '#27ae60', '#e74c3c'][:len(r_names)]
    axes[0].bar(xx, r_aucs, color=cols_ab, width=0.52)
    axes[0].axhline(cum_auc, color='#7f8c8d', linestyle='--', label=f'静力学基线 ({cum_auc:.3f})')
    axes[0].set_xticks(xx)
    axes[0].set_xticklabels(r_names, fontsize=9)
    axes[0].set_ylim(0.75, 1.02)
    axes[0].set_ylabel('AUROC')
    axes[0].set_title('v3test 冻结测试集 (n=395) 倒塌 AUROC')
    axes[0].legend(fontsize=8)
    axes[0].grid(axis='y', alpha=0.3)
    for i, v in enumerate(r_aucs):
        axes[0].text(i, v + 0.006, f'{v:.4f}', ha='center', fontsize=9, fontweight='bold')

    axes[1].bar(xx, r_col1, color=cols_ab, width=0.52)
    axes[1].axhline(pers1, color='#c0392b', linestyle='--', label=f't=0 静止基线 ({pers1:.3f})')
    axes[1].set_xticks(xx)
    axes[1].set_xticklabels(r_names, fontsize=9)
    axes[1].set_ylabel('位移误差 (÷最短边)')
    axes[1].set_title('首秒 t=1.0s 轨迹误差（倒塌子集）')
    axes[1].legend(fontsize=8)
    axes[1].grid(axis='y', alpha=0.3)
    for i, v in enumerate(r_col1):
        axes[1].text(i, v + 0.015, f'{v:.3f}', ha='center', fontsize=9, fontweight='bold')

    axes[2].bar(xx, r_col3, color=cols_ab, width=0.52)
    axes[2].axhline(pers3, color='#c0392b', linestyle='--', label=f't=0 静止基线 ({pers3:.3f})')
    axes[2].set_xticks(xx)
    axes[2].set_xticklabels(r_names, fontsize=9)
    axes[2].set_ylabel('位移误差 (÷最短边)')
    axes[2].set_title('终态 t=3.0s 轨迹误差（倒塌子集）')
    axes[2].legend(fontsize=8)
    axes[2].grid(axis='y', alpha=0.3)
    for i, v in enumerate(r_col3):
        axes[2].text(i, v + 0.02, f'{v:.3f}', ha='center', fontsize=9, fontweight='bold')

    fig.tight_layout()
    fig.savefig(out_dir / 'fig2_v3test_ablation.png', dpi=160)
    plt.close(fig)

    # 3. 图 3：Noisy IPE 散点诊断（名义风险 vs 容错脆弱度 fragility + 真实抖动验证）
    s04 = db.get('noisy_details', {}).get('s04')
    if s04:
        cands = s04['candidates']
        pn = np.array([c['p_nominal'] for c in cands])
        pm = np.array([c['p_mean'] for c in cands])
        fr = np.array([c['fragility'] for c in cands])
        lb = np.array([c['collapse_by_6s'] for c in cands])

        n_cols = 2 if db.get('jitter_verification') else 1
        fig, axes = plt.subplots(1, n_cols, figsize=(6.2 * n_cols, 4.6))
        if n_cols == 1:
            axes = [axes]
        ax = axes[0]
        ax.scatter(pn[lb == 0], pm[lb == 0], alpha=0.55, s=26, c='#27ae60', label='真值安全 (0)')
        ax.scatter(pn[lb == 1], pm[lb == 1], alpha=0.65, s=30, c='#e74c3c', marker='x', label='真值倒塌 (1)')
        ax.plot([0, 1], [0, 1], '--', color='#7f8c8d', linewidth=1.0, label='无脆弱度线 y=x')
        ax.set_xlabel('Clean 名义倒塌概率 p_nominal')
        ax.set_ylabel('Noisy IPE 期望倒塌概率 p_mean (σ=4% edge)')
        ax.set_title('Noisy IPE 识别“名义安全但一抖就塌”的刀尖方案')
        ax.legend(fontsize=8.5)
        ax.grid(alpha=0.3)

        if db.get('jitter_verification'):
            ax2 = axes[1]
            jv = db['jitter_verification']
            j_keys = list(jv.keys())
            j_vals = [jv[k]['mean_jitter_survival'] * 100.0 for k in j_keys]
            j_lbls = [k.replace('baseline_', '').replace('noisy_ipe_', 'NoisyIPE\n').replace('_s04_', '\n')
                      for k in j_keys]
            xj = np.arange(len(j_keys))
            bars = ax2.bar(xj, j_vals, color=['#95a5a6', '#7f8c8d', '#2980b9', '#8e44ad', '#9b59b6'][:len(j_keys)],
                           width=0.52)
            ax2.set_xticks(xj)
            ax2.set_xticklabels(j_lbls, fontsize=8.5)
            ax2.set_ylim(0, 108)
            ax2.set_ylabel('真实 MuJoCo 抖动存活率 (%)')
            ax2.set_title('Top-1 推荐在真实物理放置噪声 (±4% edge) 下的存活率')
            ax2.grid(axis='y', alpha=0.3)
            for b, v in zip(bars, j_vals):
                ax2.text(b.get_x() + b.get_width() / 2, v + 2.0, f'{v:.1f}%',
                         ha='center', fontsize=9, fontweight='bold')

        fig.tight_layout()
        fig.savefig(out_dir / 'fig3_noisy_ipe_analysis.png', dpi=160)
        plt.close(fig)

    print(f'[plot_v2] 图表已保存到 {out_dir}')


if __name__ == '__main__':
    main()
