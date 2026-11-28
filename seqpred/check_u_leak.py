"""check_u_leak.py -- does the model add information BEYOND the design offset u?

`static_features` includes `stress_design_param`, which for this benchmark is
literally the candidate's offset u -- the very knob that drives collapse. So a
high AUC could mean "the model reads u", which would be uninteresting (the planner
already knows u because it chose it).

Two checks:
  1. AUC of ranking by u alone, vs AUC of the model score.
  2. AUC *within* each u bucket: if the model still separates safe from unsafe
     candidates that share the same u, it is using geometry/state, not just u.
"""
import json
import sys

import numpy as np

PATH = sys.argv[1] if len(sys.argv) > 1 else 'runs/decision_scores.json'


def auc(score, label):
    score = np.asarray(score, float)
    label = np.asarray(label, int)
    pos, neg = score[label == 1], score[label == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float('nan')
    order = np.argsort(np.concatenate([pos, neg]))
    ranks = np.empty(len(order), float)
    ranks[order] = np.arange(1, len(order) + 1)
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2)
                 / (len(pos) * len(neg)))


def main():
    c = json.load(open(PATH, encoding='utf-8'))['candidates']
    y = np.array([x['collapse_by_6s'] for x in c])
    u = np.array([x['u'] for x in c], float)
    pc = np.array([x['p_collapse'] for x in c], float)
    md = np.array([x['max_disp_pred'] for x in c], float)

    print(f'{len(c)} 个候选，真值会塌 {int(y.sum())}')
    print(f'{"只按 u 排序":<28}AUC {auc(u, y):.4f}')
    print(f'{"模型 p_collapse":<28}AUC {auc(pc, y):.4f}')
    print(f'{"模型 预测最大位移":<28}AUC {auc(md, y):.4f}')

    print('\n同一 u 档内（模型是否还有区分力）：')
    ok = True
    for uu in sorted(set(u.tolist())):
        m = u == uu
        if m.sum() < 6 or len(set(y[m].tolist())) < 2:
            print(f'  u={uu:.2f}  n={int(m.sum())}  单一标签，不可算')
            continue
        a = auc(pc[m], y[m])
        rel = y[m].mean()
        print(f'  u={uu:.2f}  n={int(m.sum()):3d}  会塌 {int(y[m].sum()):2d} '
              f'({rel * 100:.0f}%)   模型 AUC {a:.4f}')
        if a < 0.5:
            ok = False
    print('\n结论：' + ('模型在固定 u 下仍有区分力，不是单纯读 u'
                      if ok else '存在某档 u 内 AUC<0.5，需要检查打分方向'))


if __name__ == '__main__':
    main()
