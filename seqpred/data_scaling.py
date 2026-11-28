"""data_scaling.py -- fit the data-scaling law for the tall-tower model.

Three points on the SAME frozen test set, same arch (1.42M), only train-set size
differs. Fitting err = a * N^(-alpha) tells us how much data would be needed, which
is the quantitative answer to "should we add data or capacity".

    python data_scaling.py
"""
import numpy as np

# (train samples, test err_pos) -- all measured on splits_v5tall*_grown.json,
# i.e. the SAME 743 test samples every time.
POINTS = [
    (5944, 0.4672),     # 4 batches
    (10920, 0.4421),    # 5 batches
    (20839, 0.4141),    # 6 batches
]


def fit(points):
    n = np.log(np.array([p[0] for p in points], float))
    e = np.log(np.array([p[1] for p in points], float))
    A = np.vstack([n, np.ones_like(n)]).T
    (slope, icpt), *_ = np.linalg.lstsq(A, e, rcond=None)
    return -slope, float(np.exp(icpt))


def main():
    print(f'{"训练样本":>10}{"test err_pos":>14}{"相对上一点":>12}')
    prev = None
    for n, e in POINTS:
        rel = '' if prev is None else f'{(e - prev) / prev * 100:+.1f}%'
        print(f'{n:>10}{e:>14.4f}{rel:>12}')
        prev = e

    alpha, a = fit(POINTS)
    print(f'\n拟合 err = {a:.3f} × N^(-{alpha:.4f})   （幂律指数 α ≈ {alpha:.3f}）')

    # 用拟合外推：想把误差再降 10% / 20% 需要多少数据？
    e_now = POINTS[-1][1]
    n_now = POINTS[-1][0]
    print(f'\n从当前 {n_now} 样本 / {e_now:.4f} 出发，按该指数外推：')
    for target in (0.95, 0.90, 0.80, 0.50):
        need = n_now * (target ** (-1 / alpha))
        print(f'  降到 {e_now * target:.4f}（−{(1 - target) * 100:.0f}%）'
              f' ≈ 需要 {need / 1000:.0f}k 样本（×{need / n_now:.1f}）')

    print('\n注意：这是**单一架构、单一 seed、单一数据分布**的拟合，'
          '指数只是量级参考，不要当成外推承诺。')


if __name__ == '__main__':
    main()
