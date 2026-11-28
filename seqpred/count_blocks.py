"""count_blocks.py -- quantify the user's observation on the generated frames.

The point they made: in the 5B side-view result "many blocks cannot be tracked,
several blocks merge into one". That is testable without any model: count how many
distinct block-coloured connected components are visible.

Ground truth: the conditioning tower has N blocks (from the sim). If the generated
final frame shows fewer components, blocks have merged -- which is exactly the
failure a pixel-space generator has and a state-space model does not.

Run: python count_blocks.py <png> [<png> ...]
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image


def block_mask(rgb):
    """Tan/brown blocks vs light-blue sky and light-grey floor.

    Blocks are saturated warm colours (R > G > B with a wide gap); sky is bluish
    (B >= R) and floor is near-neutral (max-min small). Works for both the
    rendered conditioning images and the generated ones, which keeps the
    comparison honest.
    """
    a = rgb.astype(np.int16)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    warm = (r > 90) & (r - b > 35) & (g > 60) & (g < r + 20)
    return warm


def count_components(mask, min_frac=0.004):
    import cv2
    m = (mask.astype(np.uint8)) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    h, w = mask.shape
    keep = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= min_frac * h * w]
    return len(keep), sorted(stats[i, cv2.CC_STAT_AREA] for i in keep)


def main():
    for p in sys.argv[1:]:
        img = np.asarray(Image.open(p).convert('RGB'))
        m = block_mask(img)
        k, areas = count_components(m)
        print(f'{Path(p).name:28s} 可分辨块数={k}  前景占比={m.mean() * 100:5.1f}%  '
              f'各块像素={areas}')


if __name__ == '__main__':
    main()
