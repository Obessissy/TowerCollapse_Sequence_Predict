"""make_wan_cond.py —— 从 perc5_v3 导出给 Wan I2V 用的条件图 + 清单。

Wan 的 I2V 只吃**一张**条件图，而我们的观测是 13 帧 × 5 视角。这里取
**第 12 帧（观测窗口末端，0.92 s）**、**az=0 那路侧视**，放大到 Wan 常用的尺寸，
因为纯色块没有纹理，双三次放大不损失信息。

输出：
    <out>/<sid>_v0_f12.png      条件图（RGB）
    <out>/manifest.json         每个样本的 time/块数/是否倒塌，供探针挑样本
    <out>/gt/<sid>.png          GT 的第 30 帧（约 2.4 s 后），用于肉眼比对"生成得像不像"

用法：
    python make_wan_cond.py --n 8 --size 512
"""
import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent / 'data'


def save_png(arr, path, size):
    from PIL import Image
    im = Image.fromarray(np.ascontiguousarray(arr, dtype=np.uint8))
    if size and im.size != (size, size):
        im = im.resize((size, size), Image.BICUBIC)
    im.save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--perc', default=str(ROOT / 'perc5_v3'))
    ap.add_argument('--out', default=str(ROOT / 'wan_probe'))
    ap.add_argument('--n', type=int, default=8, help='导出多少个样本（探针用不了几百个）')
    ap.add_argument('--size', type=int, default=512, help='放大到多少（Wan 常用 480/512/720）')
    ap.add_argument('--view', type=int, default=0, help='用哪个视角（0 = az=0 侧视）')
    ap.add_argument('--frame', type=int, default=12, help='用第几帧当条件图')
    ap.add_argument('--gt-frame', type=int, default=30, help='GT 对照帧（约 2.4 s 后）')
    a = ap.parse_args()

    perc = Path(a.perc)
    out = Path(a.out)
    (out / 'gt').mkdir(parents=True, exist_ok=True)
    sids = sorted(p.name for p in (perc / 'samples').iterdir() if p.is_dir())[:a.n]

    man = []
    for sid in sids:
        d = perc / 'samples' / sid
        with np.load(d / 'views.npz') as z:
            img = z['img']
        T, V = img.shape[0], img.shape[1]
        # 注意：perc5_v3 只有 13 帧（观测窗口 0–1.0 s），所以 GT 对照帧只能夹到窗口末端。
        # 真值里 2.4 s 的画面并没有渲染出来；"生成得像不像"的严格判据要留到
        # 把生成视频回灌我们的检测+关联管线之后（见 wan_probe 的说明）。
        gi = min(a.gt_frame, T - 1)
        with np.load(d / 'labels.npz') as z:
            n_blk = int(z['pos'].shape[1])
            p0 = z['pos'][gi]
            disp = float(np.linalg.norm(p0 - z['pos'][0], axis=-1).max()
                         / float(np.min(z['edge'])))
        save_png(img[a.frame, a.view], out / f'{sid}_v{a.view}_f{a.frame}.png', a.size)
        save_png(img[gi, a.view], out / 'gt' / f'{sid}.png', a.size)
        man.append(dict(sid=sid, n_blocks=n_blk, cond_frame=int(a.frame),
                        gt_frame=int(gi), max_disp_at_gt=round(disp, 3),
                        collapse_like=bool(disp > 0.5)))

    (out / 'manifest.json').write_text(
        json.dumps(dict(n_sample=len(man), size=a.size, view=a.view,
                        cond_frame=a.frame, gt_frame=a.gt_frame, samples=man),
                   ensure_ascii=False, indent=2), encoding='utf-8')
    n_col = sum(m['collapse_like'] for m in man)
    print(f'[wan_cond] {len(man)} 个样本 → {out}')
    print(f'  条件图 {a.size}px、视角 v{a.view}、第 {a.frame} 帧；'
          f'GT 对照帧已夹到观测窗口末端（perc5_v3 只有 13 帧）')
    print(f'  其中 {n_col} 个在对照帧时已有 >0.5×边 的位移（倒塌类），'
          f'{len(man) - n_col} 个基本没动（稳定类）')


if __name__ == '__main__':
    main()
