"""make_splits_file.py -- build a train/val/test split json for a cache.

Why a script: I kept fighting PowerShell quoting on inline python. Usage:
    python make_splits_file.py --cache ..\\data\\cache\\X.npz --out ..\\data\\cache\\splits_X.json
"""
import argparse
import json

import numpy as np

from seqdata import load_cache, make_splits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()

    r = load_cache(a.cache)
    cache = r[0] if isinstance(r, tuple) else r
    ids = [str(s) for s in cache['sample_id']]
    lab = np.asarray(cache['label'])
    sp = make_splits(lab, frac=(0.8, 0.1, 0.1), seed=a.seed)
    out = {k: [ids[i] for i in sp[k]] for k in ('train', 'val', 'test')}
    json.dump(out, open(a.out, 'w'), indent=0)
    te = [lab[ids.index(s)] for s in out['test']]
    print(f"{a.out}: " + ', '.join(f'{k}={len(v)}' for k, v in out.items())
          + f', test 崩塌率 {np.mean(te):.3f}')


if __name__ == '__main__':
    main()
