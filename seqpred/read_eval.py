import json
import sys

p = sys.argv[1] if len(sys.argv) > 1 else 'data/big_remote_eval.json'
j = json.load(open(p, encoding='utf-8'))
for split in ('val', 'test'):
    d = j.get(split) or {}
    print(f"{split}: err_pos={d.get('err_pos'):.4f}  err_rot={d.get('err_rot'):.2f}  "
          f"loss={d.get('loss'):.4f}")
c = (j.get('test') or {}).get('err_pos_curve') or []
if c:
    print('test 每帧 err (1,6,12,18,24):',
          [round(c[i], 4) for i in (0, 5, 11, 17, 23) if i < len(c)])
