"""拆开"块间独立更抗噪"里到底是谁在起作用。

Phase 1/2 里 `indep16` 同时改了**两个**变量（`block_mix=none` 和 `dec_cross=self`），
所以它相对 `attn16` 的优势不能归因。这里补上第三格 `block_mix=none + dec_cross=all`，
凑成一个**参数完全相同的单变量消融**（`dec_cross` 只改解码器能看几个块，
不增删任何参数，所以 none/self 与 none/all 的参数量一模一样）。

    A = attn + dec_cross=all      （基准：块间注意力 + 解码器看全部块）
    B = none + dec_cross=all      （去掉**编码器**的块间混合）
    C = none + dec_cross=self     （再把**解码器**的交叉注意力也去掉）

于是：
    B − A  = 编码器块间混合的贡献
    C − B  = 解码器交叉注意力的贡献
    C − A  = 两者合计（这才是 `indep16` 真正的对比对象）

用法：
    python deconfound_blocks.py --json ../runs/noise_deconf/noise_sweep.json
"""
import argparse
import json
import os

TRIOS = {
    '干净训练': ('cl_a16', 'cl_na16', 'cl_i16'),
    'σ=0.05 噪声下重训': ('nz_a16', 'nz_na16', 'nz_i16'),
}
LABEL = {
    'cl_a16': 'attn + all', 'cl_na16': 'none + all', 'cl_i16': 'none + self',
    'nz_a16': 'attn + all', 'nz_na16': 'none + all', 'nz_i16': 'none + self',
}
# 参数量从 history.json 里读，读不到就留空
RUN_OF = {
    'cl_a16': '../runs/cl_a16', 'cl_na16': '../runs/cl_na16',
    'cl_i16': '../runs/cl_i16', 'nz_a16': '../runs/nz_a16',
    'nz_na16': '../runs/nz_na16', 'nz_i16': '../runs/nz_i16',
}


def params_of(name):
    p = os.path.join(RUN_OF.get(name, ''), 'history.json')
    if not os.path.exists(p):
        return None
    with open(p, encoding='utf-8') as f:
        return json.load(f).get('params')


def get(sw, model, x_idx):
    return sw['models'][model][x_idx]['pos_collapse_last']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--json', default='../runs/noise_deconf/noise_sweep.json')
    ap.add_argument('--sweep', default='pos')
    ap.add_argument('--sigma', type=float, default=0.05,
                    help='在这一档位置噪声下做归因（默认 σ=0.05）')
    ap.add_argument('--png', default='')
    args = ap.parse_args()

    with open(args.json, encoding='utf-8') as f:
        d = json.load(f)
    sw = d['sweeps'][args.sweep]
    xs = sw['values']
    j = min(range(len(xs)), key=lambda i: abs(xs[i] - args.sigma))
    print(f'扫描 {args.sweep}，取 σ={xs[j]:g} 这一档（3.0 s 仅倒塌位置误差）\n')

    rows = []
    for regime, (a, b, c) in TRIOS.items():
        ya, yb, yc = (get(sw, m, j) if m in sw['models'] else None
                      for m in (a, b, c))
        print(f'== {regime}')
        for m, y, note in ((a, ya, '基准'), (b, yb, '去掉编码器块间混合'),
                           (c, yc, '再去掉解码器交叉注意力')):
            pa = params_of(m)
            print(f'   {m:8s} {LABEL.get(m, m):13s} '
                  f'{pa if pa else "?":>10}  {y if y is not None else float("nan"):.4f}'
                  f'   {note}')
        if None in (ya, yb, yc):
            print('   （缺少模型，跳过归因）\n')
            continue
        enc = yb - ya
        dec = yc - yb
        tot = yc - ya
        print(f'   归因：编码器块间混合 {enc:+.4f}   解码器交叉注意力 {dec:+.4f}'
              f'   合计 {tot:+.4f}')
        # 合计接近 0 时"占比"没有意义（两条通路互相抵消），只报两个 delta
        if abs(tot) > 0.02:
            print(f'        占比：编码器 {enc / tot:+.0%}，解码器 {dec / tot:+.0%}')
        else:
            print(f'        两条通路**互相抵消**（合计 {tot:+.4f}≈0），'
                  f'占比无意义；看两个 delta：{enc:+.4f} / {dec:+.4f}')
        print()
        rows.append((regime, ya, yb, yc))

    if args.png and rows:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei',
                                           'Noto Sans CJK SC', 'DejaVu Sans']
        plt.rcParams['axes.unicode_minus'] = False
        fig, ax = plt.subplots(figsize=(7.2, 4.2))
        w = 0.26
        for i, (regime, ya, yb, yc) in enumerate(rows):
            ax.bar(i - w, ya, w, color='#7f7f7f', label='attn + all' if i == 0 else None)
            ax.bar(i, yb, w, color='#17becf', label='none + all' if i == 0 else None)
            ax.bar(i + w, yc, w, color='#d62728', label='none + self' if i == 0 else None)
            for dx, y in ((-w, ya), (0, yb), (w, yc)):
                ax.text(i + dx, y + 0.006, f'{y:.3f}', ha='center', fontsize=7.5)
        ax.set_xticks(range(len(rows)))
        ax.set_xticklabels([r[0] for r in rows])
        ax.set_ylabel(f'pos error @ 3.0 s（σ={xs[j]:g}，仅倒塌）')
        ax.set_title('块间信息的两条通路拆开：none/self 与 none/all 参数量完全相同',
                     fontsize=10)
        ax.grid(alpha=0.3, axis='y')
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(args.png, dpi=150)
        print(f'saved {os.path.abspath(args.png)}')


if __name__ == '__main__':
    main()
