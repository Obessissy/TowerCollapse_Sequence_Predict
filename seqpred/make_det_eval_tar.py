"""把 perc5_v3 的 395 个测试样本的 views.npz 打成一个 tar，传给 4090 做检测。

为什么只传 views 不传 seg：seg.npz 是 int16 逐像素实例图，395 样本合计 5.3 GB，
传不动也没必要——检测结果（多边形）小几个数量级，回传后在本机对 GT 算 IoU。
"""
import argparse
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent / 'data'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', default=str(ROOT / 'perc5_v3' / 'samples'))
    ap.add_argument('--out', default=str(ROOT / 'det_eval_views.tar'))
    ap.add_argument('--limit', type=int, default=0, help='只打前 N 个样本（0=全部）')
    a = ap.parse_args()

    src = Path(a.src)
    subs = sorted(p for p in src.iterdir() if p.is_dir())
    if a.limit:
        subs = subs[:a.limit]

    out = Path(a.out)
    n = 0
    with tarfile.open(out, 'w') as tf:          # 不压缩：views.npz 已是压缩包
        for s in subs:
            f = s / 'views.npz'
            if not f.exists():
                print(f'[skip] {s.name} 没有 views.npz')
                continue
            tf.add(f, arcname=f'{s.name}/views.npz')
            n += 1
    mb = out.stat().st_size / 1e6
    print(f'打包 {n} 个样本 -> {out}  ({mb:.1f} MB)')


if __name__ == '__main__':
    main()
