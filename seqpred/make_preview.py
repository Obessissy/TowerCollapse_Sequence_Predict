"""拼一张预览图：稳定样本 vs 倒塌样本，各取 4 个时刻。"""
import json
import os
import sys

from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset import load_index


def strip(root, row, picks=None):
    folder = os.path.join(root, 'samples', row['sample_id'], 'frames')
    n = len(os.listdir(folder))
    if picks is None:
        picks = sorted({0, n // 3, 2 * n // 3, n - 1})
    imgs = [Image.open(os.path.join(folder, f'{p:05d}.png')).convert('RGB') for p in picks]
    return [i.resize((192, 192)) for i in imgs]


def main():
    root = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else '../data/v1')
    out = sys.argv[2] if len(sys.argv) > 2 else '../results/v1_all/preview_grid.png'
    rows = load_index(root)
    rows = [r for r in rows if os.path.isdir(os.path.join(root, 'samples', r['sample_id'], 'frames'))]
    # 每种材质各取一个倒塌样本和一个稳定样本，顺便证明材质在图上确实能区分
    picked = []
    for mat in ('wood', 'stone', 'metal'):
        for lab in (1, 0):
            cand = [r for r in rows if r['material'] == mat and r['collapse_by_6s'] == lab]
            if cand:
                picked.append(cand[0])
    tile = 192
    canvas = Image.new('RGB', (tile * 4, tile * len(picked)), 'white')
    for r_i, row in enumerate(picked):
        for c, im in enumerate(strip(root, row)):
            canvas.paste(im, (c * tile, r_i * tile))
        d = ImageDraw.Draw(canvas)
        d.text((4, r_i * tile + 4),
               f"{row['sample_id']} {row['tier']} {row['material']} "
               f"n={row['n_blocks']} collapse={row['collapse_by_6s']}",
               fill=(255, 255, 0))
    canvas.save(out)
    print('saved', out)


if __name__ == '__main__':
    main()
