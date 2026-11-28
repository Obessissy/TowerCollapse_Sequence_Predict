"""grow_split.py -- keep the old test/val fixed, add new samples to train only.

Why: to test "more data helps", the test set must be identical across runs.
This builds a split json from a NEW cache where:
    test  = the old split's test ids (if present in the new cache)
    val   = the old split's val ids
    train = everything else in the new cache (old train + all new samples)

    python grow_split.py --cache ..\\data\\cache\\v5tall5_k13_h24_g2.npz \\
        --old ..\\data\\cache\\splits_v5tall4.json --out ..\\data\\cache\\splits_v5tall5_grown.json
"""
import argparse
import json

import numpy as np

from seqdata import load_cache


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache', required=True)
    ap.add_argument('--old', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()

    r = load_cache(a.cache)
    cache = r[0] if isinstance(r, tuple) else r
    ids = [str(s) for s in cache['sample_id']]
    lab = np.asarray(cache['label'])
    have = set(ids)

    old = json.load(open(a.old, encoding='utf-8'))
    test = [s for s in old['test'] if str(s) in have]
    val = [s for s in old['val'] if str(s) in have]
    keep = set(map(str, test)) | set(map(str, val))
    train = [s for s in ids if s not in keep]

    out = dict(train=train, val=val, test=test)
    json.dump(out, open(a.out, 'w'), indent=0)
    idx = {s: i for i, s in enumerate(ids)}
    te = np.mean([lab[idx[s]] for s in test]) if test else float('nan')
    print(f'{a.out}: train={len(train)} val={len(val)} test={len(test)} '
          f'(test 崩塌率 {te:.3f})')
    print(f'  新增训练样本 {len(train) - len([s for s in old["train"] if s in have])} 个')


if __name__ == '__main__':
    main()
