"""make_wan_cond2.py —— 从 640px 渲染生成「塔填满画面」的 WAN 条件图。

为什么需要这一步：原机位下塔只占画面的 **5.6%**、一个块只有 38 px（320 图）/
61 px（放大到 512）。把这种图喂给视频生成模型，**失败了也说明不了任何问题**
——分不清是"模型理解不了我们的域外数据"还是"物体太小没有足够像素驱动生成"。
这是混淆的测试，必须先排掉。

做法：在 640px 渲染上取**全 13 帧前景的并集包围盒**（保证时间上机位稳定、
不会逐帧抖动），留 1.35 倍边距裁出来，再 LANCZOS 放大到目标尺寸。
"""
import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent / 'data'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--perc', default=str(ROOT / 'perc640_probe'))
    ap.add_argument('--out', default=str(ROOT / 'wan_probe'))
    ap.add_argument('--size', type=int, default=512)
    ap.add_argument('--view', type=int, default=0)
    ap.add_argument('--frame', type=int, default=12)
    ap.add_argument('--margin', type=float, default=1.35)
    a = ap.parse_args()

    from PIL import Image

    perc = Path(a.perc)
    out = Path(a.out)
    (out / 'gt').mkdir(parents=True, exist_ok=True)
    sids = sorted(p.name for p in (perc / 'samples').iterdir() if p.is_dir())

    man, frac_before, frac_after = [], [], []
    for sid in sids:
        d = perc / 'samples' / sid
        with np.load(d / 'views.npz') as z:
            img = z['img']
        with np.load(d / 'seg.npz') as z:
            seg = z['obj']
        H, W = seg.shape[-2], seg.shape[-1]

        # 全 13 帧前景并集，保证裁框在时间上不动
        fg = (seg[:, a.view] > 0).any(axis=0)
        ys, xs = np.nonzero(fg)
        if len(ys) == 0:
            print(f'[skip] {sid} 前景为空')
            continue
        y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
        cy, cx = (y0 + y1) / 2, (x0 + x1) / 2
        half = max(y1 - y0, x1 - x0) * a.margin / 2
        half = max(half, 8)
        y0 = int(max(0, round(cy - half))); y1 = int(min(H, round(cy + half)))
        x0 = int(max(0, round(cx - half))); x1 = int(min(W, round(cx + half)))

        def crop_resize(arr):
            im = Image.fromarray(np.ascontiguousarray(arr, dtype=np.uint8))
            im = im.crop((x0, y0, x1, y1)).resize((a.size, a.size), Image.LANCZOS)
            return im

        crop_resize(img[a.frame, a.view]).save(out / f'{sid}_hero512.png')
        crop_resize(img[a.frame, a.view]).save(out / 'gt' / f'{sid}_cond.png')

        frac_before.append(float(fg.mean()))
        sub = (seg[:, a.view] > 0).any(axis=0)[y0:y1, x0:x1]
        frac_after.append(float(sub.mean()))

        # perc640_probe 是直接渲染出来的，没有 labels.npz；块数从 seg 的编号直接取
        n_blk = int(seg.max())
        man.append(dict(sid=sid, n_blocks=n_blk,
                        crop=[int(x0), int(y0), int(x1), int(y1)],
                        fg_frac_before=round(frac_before[-1], 4),
                        fg_frac_after=round(frac_after[-1], 4)))

    (out / 'manifest_hero.json').write_text(
        json.dumps(dict(size=a.size, view=a.view, cond_frame=a.frame,
                        margin=a.margin, samples=man), ensure_ascii=False, indent=2),
        encoding='utf-8')
    print(f'[hero] {len(man)} 张 → {out}\\<sid>_hero512.png')
    print(f'  前景占画面比例：裁前 {np.mean(frac_before) * 100:.1f}% → '
          f'裁后 {np.mean(frac_after) * 100:.1f}%')
    print(f'  块边长估计：640px 原图约 {np.sqrt(np.mean(frac_after) * 640 * 640 / 4):.0f} px，'
          f'放大到 {a.size} 后约 {np.sqrt(np.mean(frac_after) * a.size * a.size / 4):.0f} px')


if __name__ == '__main__':
    main()
