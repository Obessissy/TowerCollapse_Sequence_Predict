"""quickstart_v2.py —— Planner Scorer v2 零仿真放前打分与 Noisy IPE 快速演示。

用法（在仓库根目录运行，无需 MuJoCo）：
    python planner/quickstart_v2.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'seqpred'))

from infer_api_v2 import PredictorV2


def main():
    ckpt = ROOT / 'weights' / 'v2_distill_so2.pt'
    p = PredictorV2(str(ckpt))
    print(f'[quickstart_v2] loaded {ckpt.name} on {p.device}')

    bench = ROOT / 'data' / 'decision_bench'
    rows = [json.loads(l) for l in (bench / 'index.jsonl').read_text(encoding='utf-8').splitlines()
            if l.strip()]
    t0_rows = sorted([r for r in rows if r['tid'] == 0 and not r.get('invalid')],
                     key=lambda r: r['k'])
    specs = [json.loads((bench / 'samples' / 't000' / f'cand_{r["k"]}.json').read_text(encoding='utf-8'))
             for r in t0_rows]

    # 1. Clean 放前批打分（0 仿真）
    outs = p.predict_batch(specs)
    print('\n--- Tower t000 (9 个放置候选，严格 0 仿真) ---')
    print(f'{"cand":<6} {"u":>5} {"p_clean":>9} {"disp1s":>8} {"disp3s":>8} '
          f'{"p_noisy":>9} {"q90":>7} {"GT":>4}')
    for r, sp, o in zip(t0_rows, specs, outs):
        n_o = p.predict_noisy(sp, n_samples=24, sigma_xy_frac=0.04, sigma_yaw=0.03, seed=42 + r['k'])
        print(f'k={r["k"]:<4d} {r["cand"]["u"]:5.2f} {o["collapse"]:9.4f} '
              f'{o["max_disp_1s"]:8.3f} {o["max_disp_3s"]:8.3f} '
              f'{n_o["p_mean"]:9.4f} {n_o["p_q90"]:7.3f} {r["collapse_by_6s"]:>4d}')


if __name__ == '__main__':
    main()
