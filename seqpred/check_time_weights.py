"""check_time_weights.py -- sanity-check the time-weighting shapes before training.

A weighting that is too aggressive effectively ignores the early frames, and the
*reported metric* (mean over all 24 frames) would then get worse even if the late
frames improve. So print the actual weight vector and its implied "effective
number of frames" before spending GPU time.
"""
import sys

import numpy as np

sys.path.insert(0, '.')
from train import time_weights  # noqa: E402


def main():
    H = 24
    print(f'{"mode":<8}{"gain":>6}{"gamma":>7}   '
          f'{"首帧":>7}{"中段":>7}{"末帧":>7}{"有效帧数":>10}')
    for mode, gain, gamma in [('none', 2.0, 2.0),
                              ('linear', 2.0, 2.0),
                              ('linear', 3.0, 2.0),
                              ('gamma', 2.0, 1.0),
                              ('gamma', 2.0, 2.0),
                              ('gamma', 3.0, 2.0),
                              ('gamma', 3.0, 3.0)]:
        w = time_weights(H, mode, gain, gamma)
        if w is None:
            v = np.ones(H, np.float32)
        else:
            v = w.numpy().reshape(-1)
        # 有效帧数 = (Σw)² / Σw² —— 权重越集中越小
        eff = v.sum() ** 2 / (v ** 2).sum()
        print(f'{mode:<8}{gain:>6.1f}{gamma:>7.1f}   '
              f'{v[0]:>7.3f}{v[H // 2]:>7.3f}{v[-1]:>7.3f}{eff:>10.1f} / {H}')
    print('\n解读：有效帧数远小于 24 意味着模型几乎只在学后段，'
          '前段（1–1.5 s，很多塔还没开始塌）会被牺牲。')


if __name__ == '__main__':
    main()
