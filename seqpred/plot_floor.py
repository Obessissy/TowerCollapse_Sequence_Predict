"""把"模型误差 / 基线误差 / 可预测性地板"画在同一张图上（仅倒塌子集）。

这三个量在同一批测试样本上测：
  * 模型：`eval_test.json`
  * persistence_last：`eval_test.json`
  * 地板：两条独立仿真分支的差异 `branch_divergence.json`

用法：
    python plot_floor.py --runs ../runs/bt_big_attn ../runs/bt_big_mean ../runs/bt_big_meanlast \
        --out ../runs/bt_big_attn/model_vs_floor.png
"""
import argparse
import json
import os


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', nargs='+', required=True)
    ap.add_argument('--floor', default='', help='branch_divergence.json 路径（默认取第一个 run）')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    # 图里带中文，必须换字体，否则中文全是方框（DejaVu Sans 没有 CJK）
    matplotlib.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei',
                                              'Noto Sans CJK SC', 'DejaVu Sans']
    matplotlib.rcParams['axes.unicode_minus'] = False

    floor_path = args.floor or os.path.join(args.runs[0], 'branch_divergence.json')
    floor = json.load(open(floor_path, encoding='utf-8'))

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
    for run in args.runs:
        ev = json.load(open(os.path.join(run, 'eval_test.json'), encoding='utf-8'))
        res = ev['results']
        name = os.path.basename(run.rstrip('/\\')).replace('bt_big_', '')
        t = res['BlockTransformer']['times']
        ax[0].plot(t, res['BlockTransformer']['pos_collapse'], label=f'BlockTransformer ({name})')
        ax[1].plot(t, res['BlockTransformer']['rot_collapse'], label=f'BlockTransformer ({name})')
    t = res['BlockTransformer']['times']
    ax[0].plot(t, res['persistence_last']['pos_collapse'], 'k--', lw=1.4, label='persistence_last')
    ax[1].plot(t, res['persistence_last']['rot_collapse'], 'k--', lw=1.4, label='persistence_last')
    ax[0].plot(floor['times'], floor['pos_collapse'], color='tab:red', lw=2.2,
               label='双分支差异（可预测性地板）')
    ax[1].plot(floor['times'], floor['rot_collapse'], color='tab:red', lw=2.2,
               label='双分支差异（可预测性地板）')
    for a, ylabel, title in ((ax[0], 'normalized position error (÷ block min edge)',
                              'Position error — collapse samples only'),
                             (ax[1], 'rotation error (deg)',
                              'Rotation error — collapse samples only')):
        a.set_xlabel('future time (s)')
        a.set_ylabel(ylabel)
        a.set_title(title)
        a.grid(alpha=0.3)
        a.legend(fontsize=8)
    ax[0].set_ylim(0, None)
    fig.tight_layout()
    fig.savefig(args.out, dpi=140)
    plt.close(fig)
    print('saved', args.out)


if __name__ == '__main__':
    main()
