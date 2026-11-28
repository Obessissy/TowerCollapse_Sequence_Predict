"""check_api.py -- 接口自检：不下载训练缓存也能验证「权重 + 样例 + 接口」是通的。

检查四件事：
  1. 输出形状/键名与文档一致；
  2. 与 `planner/golden/*.npz` 的参考输出逐位吻合（fp32 容差）；
  3. 同一输入跑两次结果完全相同（eval 模式下没有 dropout/随机性）；
  4. 块数超过 n_max 时**报错而不是静默算错**。

    python planner/check_api.py          # 通过时退出码 0

（训练缓存里那份逐位对拍的自检仍然保留在 `seqpred/infer_api.py --selftest`，
 它需要 388 MB 的 `v3v4_k13_h24_g2.npz`，不随仓库分发。）
"""
import json
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / "seqpred"))

from infer_api import Predictor  # noqa: E402

CASES = [
    ("samples/tc_200002", "weights/p7emp_s0.pt", 10, "short_4blocks"),
    ("samples/tc_990004_tall", "weights/v5tall6_base.pt", 28, "tall_18blocks"),
]
ATOL = 1e-4          # 位置单位是米；1e-4 m = 0.1 mm
FAIL = []


def check(cond, label, detail=""):
    print(f"  [{'ok' if cond else 'FAIL'}] {label}{(' — ' + detail) if detail else ''}")
    if not cond:
        FAIL.append(label)


def main():
    for sample, ckpt, n_max, name in CASES:
        folder = REPO / sample
        spec = json.loads((folder / "spec.json").read_text(encoding="utf-8"))
        qpos = np.load(folder / "trajectory.npz")["qpos_primary"]
        golden = np.load(HERE / "golden" / f"{name}.npz")

        print(f"\n=== {name}（{sample}，n_max={n_max}）")
        p = Predictor(str(REPO / ckpt), device="cpu", n_max=n_max)
        out = p.predict(spec, qpos, pred_frames=24)

        n = len(spec["blocks"])
        check(set(out) >= {"pos", "rotvec", "t", "collapse", "mask", "collapse_logit"},
              "输出键名齐全", ",".join(sorted(out)))
        check(out["pos"].shape == (24, n, 3), "pos 形状", str(out["pos"].shape))
        check(out["rotvec"].shape == (24, n, 3), "rotvec 形状", str(out["rotvec"].shape))
        check(out["mask"].all(), "mask 全 True")
        check(np.isfinite(out["pos"]).all(), "pos 全为有限值")

        dp = float(np.abs(out["pos"] - golden["pos"]).max())
        dr = float(np.abs(out["rotvec"] - golden["rotvec"]).max())
        dc = float(abs(out["collapse"] - float(golden["collapse"])))
        check(dp < ATOL, "与参考输出吻合（位置）", f"max|Δ| = {dp:.2e} m")
        check(dr < ATOL, "与参考输出吻合（旋转）", f"max|Δ| = {dr:.2e} rad")
        check(dc < 1e-4, "与参考输出吻合（倒塌概率）", f"max|Δ| = {dc:.2e}")

        again = p.predict(spec, qpos, pred_frames=24)
        check(np.array_equal(out["pos"], again["pos"]), "两次调用逐位相同（确定性）")

    # 块数超过 n_max 必须报错
    spec_tall = json.loads((REPO / "samples/tc_990004_tall/spec.json").read_text(encoding="utf-8"))
    qpos_tall = np.load(REPO / "samples/tc_990004_tall/trajectory.npz")["qpos_primary"]
    p10 = Predictor(str(REPO / "weights/p7emp_s0.pt"), device="cpu", n_max=10)
    try:
        p10.predict(spec_tall, qpos_tall)
        check(False, "块数 > n_max 时报错")
    except ValueError as exc:
        check("n_max" in str(exc), "块数 > n_max 时报错", str(exc)[:40])

    print()
    if FAIL:
        raise SystemExit(f"自检未通过：{FAIL}")
    print("全部通过。可以把这一套接进规划器了。")


if __name__ == "__main__":
    main()
