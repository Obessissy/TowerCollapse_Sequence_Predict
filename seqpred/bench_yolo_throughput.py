"""测量 YOLOv8-seg 在 4090 上的真实吞吐，判断瓶颈是「显存/batch」还是「数据管线」。

只训练 fraction 比例的数据、关掉 val 与画图，读日志里的 it/s 与显存占用。
可以用来对比 batch / workers / cache 的组合，找出当前 14% GPU 利用率的成因。

用法（远端）：
    python bench_yolo_throughput.py --batch 64 --workers 32 --cache ram --fraction 0.5
"""
import argparse
import re
import time
from pathlib import Path

from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--workers', type=int, default=32)
    ap.add_argument('--cache', default='ram', choices=['false', 'ram', 'disk'])
    ap.add_argument('--imgsz', type=int, default=320)
    ap.add_argument('--fraction', type=float, default=0.5)
    ap.add_argument('--data', default='/root/autodl-tmp/yolo_tower/data.yaml')
    ap.add_argument('--name', default='bench')
    a = ap.parse_args()

    cache = False if a.cache == 'false' else a.cache
    t0 = time.time()
    YOLO('yolov8n-seg.pt').train(
        data=a.data, epochs=1, imgsz=a.imgsz, batch=a.batch,
        workers=a.workers, cache=cache, fraction=a.fraction,
        project='/root/autodl-tmp/yolbench', name=a.name,
        exist_ok=True, plots=False, val=False, verbose=True, seed=0,
    )
    dt = time.time() - t0

    # 从 results.csv 反算吞吐
    csv = Path('/root/autodl-tmp/yolbench') / a.name / 'results.csv'
    print(f'\n[BENCH] batch={a.batch} workers={a.workers} cache={cache} '
          f'fraction={a.fraction} 总耗时 {dt:.1f}s')

    # 提取日志里最后一次 it/s / 显存
    log = Path('/root/autodl-tmp') / f'yolbench_{a.name}.log'
    if log.exists():
        txt = log.read_text(errors='replace')
        its = re.findall(r'([\d.]+)it/s', txt)
        mem = re.findall(r'([\d.]+)G\s+[\d.]+\s+[\d.]+\s+[\d.]+\s+[\d.]+', txt)
        if its:
            v = [float(x) for x in its[-20:]]
            print(f'[BENCH] 稳态 it/s 中位 {sorted(v)[len(v)//2]:.1f}  '
                  f'→ 吞吐 {sorted(v)[len(v)//2] * a.batch:.0f} img/s')
        if mem:
            print(f'[BENCH] 稳态显存 {max(float(x) for x in mem[-20:]):.2f} GB')


if __name__ == '__main__':
    main()
