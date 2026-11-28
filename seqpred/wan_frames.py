"""wan_frames.py <video> <out_prefix> -- dump a few frames of the generated mp4 to PNG.

We cannot view video inline, so extract first / quarter / half / 3-quarter / last
frames and eyeball those.
"""
import sys

import imageio.v2 as imageio
import numpy as np
from PIL import Image


def main():
    src, out = sys.argv[1], sys.argv[2]
    frames = imageio.mimread(src, memtest=False)
    n = len(frames)
    idxs = sorted(set([0, n // 4, n // 2, (3 * n) // 4, n - 1]))
    for k in idxs:
        Image.fromarray(np.asarray(frames[k])).save(f'{out}_f{k:03d}.png')
    print(f'frames={n} saved={idxs}')
    print(f'shape={np.asarray(frames[0]).shape}')


if __name__ == '__main__':
    main()
