# 给规划（任务三）同学的接口

> **🆕 推荐使用 v2 零仿真放前打分器（`seqpred/infer_api_v2.py` + `weights/v2_distill_so2.pt`）**：
> - **不需要先跑 1 秒 MuJoCo 仿真**，直接传「已有块真实位姿 + 候选新块拟放位姿」的 `spec`，单次前向（~1.2 ms）同时给出倒塌概率与 `0.083–3.0 s`（含首秒）预测轨迹；
> - 内置独立 **Noisy IPE 容错打分** `predict_noisy()`，在 `decision_bench` 上达到 **AUC `0.9939`、Top-1 `40/40 (100%)`、真实放置抖动存活率 `99.6%`**；
> - 运行演示：`python planner/quickstart_v2.py`（详见根目录 [`README.md`](../README.md) 第 5.2 节）。

---

## 旧版 v1 接口（需先跑 1 秒 MuJoCo）

一句话：**你给一座塔的「初始几何 + 前 1 秒真值状态」，我们给你未来 3 秒（或 6 秒）每一块的位置、朝向，
以及整塔在 6 秒内会塌的概率。** 不需要 MuJoCo 跑满 10 秒，也不需要碰视觉管线。

```
候选放置方案 ──MuJoCo 只跑 1.0 s（13 帧 @12fps）──▶ qpos[601, 7n]
                                                        │
                                    我们的模型（1.4M 参数，CPU 约 10 ms）
                                                        ▼
                        未来 24 帧 × n 块的位置 / 旋转 + 倒塌概率
                                                        │
                        风险分 = 0.7 × 倒塌概率 + 0.3 × 归一化最大位移
                                                        ▼
                                          候选排序 → 只对前几个跑完整仿真
```

---

## 1. 五分钟上手

```python
import json, sys, numpy as np
sys.path.insert(0, "path/to/tower-seqpred/seqpred")   # 或者把这 5 个文件拷进你的工程

from infer_api import Predictor

p = Predictor("path/to/tower-seqpred/weights/p7emp_s0.pt", device="cpu")

spec = json.load(open("samples/tc_200002/spec.json", encoding="utf-8"))
qpos = np.load("samples/tc_200002/trajectory.npz")["qpos_primary"]   # [601, 7n]

out = p.predict(spec, qpos, pred_frames=24)
out["pos"]        # [24, n, 3]  世界坐标（米），每帧每块的中心
out["rotvec"]     # [24, n, 3]  旋转向量（弧度）
out["t"]          # [24]        1.08 … 3.00 秒
out["collapse"]   # float       整塔 6 秒内倒塌的概率（已经过 sigmoid，0–1）
out["mask"]       # [n]         全 True（块数少于 n_max 时用不到补齐位）
```

或者直接看演示：

```bash
python planner/quickstart.py     # 两个样例：4 块稳定塔 / 18 块倒塌塔
python planner/check_api.py      # 自检：与参考输出逐位对拍（不需要 388 MB 缓存）
python planner/run_bench.py      # 复现「40 塔 × 9 候选」的排序质量（AUC 0.9938，40/40）
```

---

## 2. 输入契约

| 字段 | 形状 / 类型 | 说明 |
|---|---|---|
| `spec` | dict | 与数据集 `spec.json` 同格式。**必须有 `blocks[i].dimensions_m`**（我们从中取 `edge = min(dims)` 做归一化）；`physical_profile`（密度/摩擦/材质）、`gravity_m_s2`、`blocks[i].position_m`、`yaw_rad`、`layer` 也要有 |
| `qpos_primary` | `[601, 7n]` float | 60 Hz、10 秒的完整轨迹，**列顺序与 `spec["blocks"]` 一致**，每块 7 个数（x,y,z,qw,qx,qy,qz）。我们只用前 61 个状态（0–1.0 s） |
| `pred_frames` | int | 预测多少帧：24 → 1.08–3.0 s；60 → 1.08–6.0 s（需要 6 秒权重） |

三条硬规矩：

1. **块序必须两处一致**：`spec["blocks"]` 的顺序 = `qpos` 里每 7 个数的顺序。模型对块序等变，
   但指标对齐和「哪块是哪块」靠你保证。
2. **块数 ≤ `n_max`**（默认 10）。少了不用裁剪，内部用 mask 处理；超了直接 `ValueError`，
   不会静默算错。块数多就把 `n_max` 设大（见第 4 节）。
3. **物理量给真值最稳**。密度/摩擦/重力/材质我们没做感知，第一版沿用真值。

---

## 3. 输出契约

| 键 | 形状 | 含义 |
|---|---|---|
| `pos` | `[H, n, 3]` | 世界坐标中心（米）。语义是「相对最后一帧观测的位移，按块最短边归一化后还原」 |
| `rotvec` | `[H, n, 3]` | 旋转向量（rad）。外部统一用 rotvec，不用四元数 |
| `t` | `[H]` | 每帧对应的时刻（秒），从 1.08 起 |
| `collapse` | float | `sigmoid(logit)`，与训练标签 `collapse_by_6s` 同定义（旋转 >30° 或位移 >0.5 边长，保持 0.1 s）|
| `collapse_logit` | float | 原始 logit，想自己校准阈值时用 |
| `mask` | `[n]` bool | 有效块 |

**确定性**：`model.eval()` + 无 dropout，同一输入两次调用逐位相同（`check_api.py` 会验证）。

---

## 4. 用哪个权重

| 权重 | 预测窗 | 适用 | 备注 |
|---|---|---|---|
| `weights/p7emp_s0.pt` | 3 秒 | **默认**，你真值状态输入 | 误差 0.1362（×块最短边，395 个测试样本） |
| `weights/k73_g2_p7emp_s0.pt` | 6 秒 | 想看彻底塌完的样子 | `pred_frames=60`；误差 0.1689 |
| `weights/perc_mix_s0.pt` | 3 秒 | 干净输入下最稳、对异常输入最宽容 | 基准打分器用的就是它（AUC 0.9938）|
| `weights/v5tall6_base.pt` | 3 秒 | 高塔（7–28 块），配 `n_max=28` | 短塔上不如上面三个 |

关于 `n_max`：模型**没有按块的嵌入**，所以同一份权重可以喂任意块数，只要 `n_max ≥ 块数`。
例如 `v5tall6_base` 用 `n_max=28` 喂 18 块的塔是正常的；把 `p7emp_s0` 的 `n_max` 调到 28 也能跑，
但**它只在小塔上训练过，大塔精度未验证**——要做大塔请用高塔权重。

---

## 5. 接进规划器

```python
from risk import displacement, rank_candidates          # planner/risk.py，只有 numpy

cands = []
for plan in plans:                                     # 9 个候选放置方案
    qpos = mujoco_rollout_1s(plan)                     # 只跑 1.0 s
    out = p.predict(plan_as_spec(plan), qpos, pred_frames=24)
    last = np.asarray(qpos[60])[:, :3]                 # 观测窗最后一帧
    disp = displacement(out["pos"], last, plan_as_spec(plan))     # [H, n]
    cands.append(dict(name=plan["name"], p_collapse=out["collapse"],
                      max_disp=float(disp.max())))

for risk, c in rank_candidates(cands):                 # 风险从低到高
    print(f"{c['name']}  风险 {risk:.3f}  倒塌概率 {c['p_collapse']:.3f}")
```

成本（本机实测）：完整 10 秒仿真约 **0.24 s/候选**；只跑 1 秒约 **0.024 s**，再加一次前向
**CPU 10 ms / GPU 2 ms**（4 块塔；18 块塔约 20 ms）。所以 9 个候选从 ~2.2 s 降到 ~0.3 s，
排序质量见下。

**排序质量（仓库自带 360 个候选，`planner/run_bench.py` 可复现）：**

```
模型 p_collapse                 AUC 0.9938
模型 风险分 0.7p + 0.3disp      AUC 0.9938
模型 预测最大位移               AUC 0.9374
基线 margin_top                 AUC 0.6115
基线 margin_all                 AUC 0.5734
每塔推荐：本来存在安全方案的 40 个塔里命中 40/40
同一 u 档内部：AUC 1.0000 / 1.0000 / 0.9873   （排除「模型只是在读设计参数」）
```

> 风险分的第二项是**候选之间**的相对量（除以这一批的最大值）。想让它在跨塔之间也可比，
> 就传一个固定尺度给 `risk_score(..., reference=3.0)`。

---

## 6. 自检三步

| 命令 | 检查什么 | 需要什么 |
|---|---|---|
| `python planner/check_api.py` | 形状/键名/确定性/`n_max` 报错 + 与参考输出逐位一致 | 只要仓库内容 |
| `python planner/run_bench.py` | 排序质量与交付文档对得上（AUC 0.9938、40/40） | 只要仓库内容 |
| `python seqpred/infer_api.py --ckpt ... --selftest` | 特征组装与训练缓存**逐位对拍** | 需要 388 MB 训练缓存（不随仓库发） |

**第一条必须过。** 接口一旦和训练口径错开，预测会静默地错——不报错、只是不准。

---

## 7. 边界与失效条件

1. **超出训练分布不可信**：训练塔 3–10 块、方形块、边长 0.16–0.20 m；块数/材质/摩擦大幅偏离时请重训。
2. **只用于 6 秒内**。6 秒后误差走平是因为塔已经塌完静止，不代表预测准。
3. **`collapse` 是分类辅助头，不是校准过的概率**。做风险排序够用，做概率断言不行。
4. **不要用它替代 MuJoCo**。它是加速器/先验：先用它剪枝，再对前几个候选跑完整仿真。
5. **没有不确定性估计**：单点预测。多峰（同一秒观测对应多种塌法）这件事我们还没有量出来。
6. **感知那一套不在本接口里**：我们的视觉链路（检测→跨视角对应→外观头）只用于评估「真实感知下掉多少分」
   （3 秒 0.1517、6 秒 0.1634），规划器拿真值状态就行，不需要它。

---

## 8. 常见错误

| 现象 | 原因 |
|---|---|
| `ValueError: 塔有 18 块，超过 n_max=10` | 调大 `n_max`（换高塔权重） |
| `KeyError: 'dimensions_m'` | `spec["blocks"][i]` 缺尺寸，归一化用它 |
| 预测全为零位移、`collapse` 很低 | 多半是 `qpos` 只给了 1 帧或不是 60 Hz；`qpos` 必须是 `[601, 7n]` |
| 预测方向反了/全乱 | `spec["blocks"]` 与 `qpos` 的块序不一致 |
| 结果和文档差很多 | 用错权重：短塔用 `p7emp_s0`/`perc_mix_s0`，高塔用 `v5tall6_base` |

接不上或者对不上数，在小组群里喊一声即可。
