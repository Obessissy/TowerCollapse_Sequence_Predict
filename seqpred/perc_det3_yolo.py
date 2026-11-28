"""perc_det3_yolo.py —— 导出 YOLOv8-seg 数据集 + 训练/评估封装。

为什么换 YOLOv8-seg（而不是 torchvision 的 Mask R-CNN）：
`download.pytorch.org` 在这台实例上只有 ~20 kB/s（177 MB 要 2.5 小时），而 AutoDL 的
`/etc/network_turbo` 只加速 github/huggingface。YOLOv8-seg 的权重在 GitHub release（6 MB），
走加速是秒级；而且它是**有监督**实例分割，正好吃我们 MuJoCo 免费给的实例掩模。

用法：
    python perc_det3_yolo.py export --perc <数据目录> --out <数据集目录>
    （然后在 <数据集目录> 下用 ultralytics 训练）
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

FRAME = 0


def mask_to_polygon(m, eps_frac=0.01):
    """实例掩模 → 归一化多边形点列（YOLO seg 格式）。"""
    import cv2

    cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)
    if cv2.contourArea(c) < 20:
        return None
    peri = cv2.arcLength(c, True)
    c = cv2.approxPolyDP(c, eps_frac * peri, True).reshape(-1, 2)
    if len(c) < 3:
        return None
    return c


def cmd_export(args):
    with open(os.path.join(args.perc, 'manifest.json'), encoding='utf-8') as f:
        sids = json.load(f)['sample_ids']
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(sids))
    n_val = max(8, int(len(sids) * 0.08))
    val = set(perm[:n_val].tolist())
    for split in ('train', 'val'):
        os.makedirs(os.path.join(args.out, 'images', split), exist_ok=True)
        os.makedirs(os.path.join(args.out, 'labels', split), exist_ok=True)
    t0 = time.perf_counter()
    n_img = n_inst = 0
    for i, sid in enumerate(sids):
        split = 'val' if i in val else 'train'
        with np.load(os.path.join(args.perc, 'samples', sid, 'views.npz')) as z:
            img = z['img'][FRAME]
        with np.load(os.path.join(args.perc, 'samples', sid, 'seg.npz')) as z:
            obj = z['obj'][FRAME]
        for v in range(img.shape[0]):
            H, W = obj[v].shape
            lines = []
            for bid in [int(x) for x in np.unique(obj[v]) if x > 0]:
                poly = mask_to_polygon(obj[v] == bid)
                if poly is None:
                    continue
                pts = []
                for x, y in poly:
                    pts.append(f'{x / W:.6f} {(y) / H:.6f}')
                lines.append('0 ' + ' '.join(pts))
            if not lines:
                continue
            name = f'{sid}_v{v}'
            import cv2
            cv2.imwrite(os.path.join(args.out, 'images', split, name + '.jpg'), img[v][:, :, ::-1])
            with open(os.path.join(args.out, 'labels', split, name + '.txt'), 'w') as f:
                f.write('\n'.join(lines))
            n_img += 1
            n_inst += len(lines)
        if (i + 1) % 500 == 0:
            el = time.perf_counter() - t0
            print(f'[export] {i + 1}/{len(sids)} 图 {n_img} 实例 {n_inst} {el:.0f}s '
                  f'eta={el / (i + 1) * (len(sids) - i - 1):.0f}s', flush=True)
    with open(os.path.join(args.out, 'data.yaml'), 'w') as f:
        f.write(f'path: {os.path.abspath(args.out)}\ntrain: images/train\nval: images/val\n'
                f'names:\n  0: block\n')
    print(f'[export] done: {n_img} 图 / {n_inst} 实例，{time.perf_counter() - t0:.0f}s → {args.out}')


import time  # noqa: E402  (放在后面避免上面 import 顺序干扰)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='mode', required=True)
    p1 = sub.add_parser('export')
    p1.add_argument('--perc', required=True)
    p1.add_argument('--out', required=True)
    args = ap.parse_args()
    if args.mode == 'export':
        cmd_export(args)


if __name__ == '__main__':
    main()
