import numpy as np
import sys

for n in ['v3v4_k13_h24_g2', 'v3v4_k73_g2', 'v3v4_k73_g2_p7emp']:
    z = np.load('data/cache/' + n + '.npz', allow_pickle=True)
    print('%-24s N=%6d  obs=%s  y=%s' % (n, z['y'].shape[0], z['obs'].shape, z['y'].shape))
