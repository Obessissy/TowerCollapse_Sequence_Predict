# TowerCollapse · 塔的序列预测（Sequence Prediction）

给定一座积木塔最初 1 秒的观测（13 帧 @12 Hz），一次性预测未来 3–6 秒内每一块的三维位置、朝向（旋转向量）以及整塔 6 秒内的倒塌概率。

本仓库包含子任务二（塔的序列预测）的完整代码、已训练与微调权重、可直接复现评测的缓存数据与全套 MuJoCo 数据生成脚本。

---

## 1. 仓库结构

```text
tower-seqpred/
├── seqpred/                         核心研究代码（数据生成、缓存构建、训练、SO(2) 微调、评测、可视化）
│   ├── generate.py                  低塔（3–10 块）MuJoCo 数据生成
│   ├── generate_tall.py             高塔（7–28 块）MuJoCo 数据生成
│   ├── generate_v9_mujoco.py        多样 13 家族（6–60 块）MuJoCo 数据生成（支持完整 3D 四元数）
│   ├── v9_families/                 纯 NumPy 13 家族几何生成器（families.py / geometry.py，零外部依赖）
│   ├── seqdata.py                   原始轨迹 → 训练/评测 .npz 缓存构建
│   ├── block_transformer.py         Block-Transformer 主模型（1.42M 参数）
│   ├── train.py                     从头训练（AdamW + 余弦退火 + 每轮验证 + best.pt + 早停）
│   ├── finetune_so2.py              在线 SO(2) 旋转增强与跨家族混合微调（方案 A / 方案 B）
│   ├── eval_model.py                标准测试集评测（对比同窗基线）
│   ├── eval_v9_mujoco.py            13 家族 × 3 档复杂度评测 + SO(2) 朝向对齐诊断 + 自动出图
│   ├── viz_v9_compare_gif.py        微调前后四栏同步对比 GIF / 关键帧拼图渲染
│   └── ...                          感知前端、消融、基线等全部实验脚本
├── weights/                         7 个训练/微调权重（各 5.43 MB，详见第 2 节）
├── data/                            内置可直接复现的缓存与元数据（详见第 3 节）
│   ├── cache/                       低塔全量缓存、高塔冻结测试缓存、13 家族微调/测试缓存及划分文件
│   ├── v9_mj_test/                  13 家族封存测试集元信息（index.jsonl / meta.json）
│   └── v9_mj_seen_train/            9 已见家族微调集元信息（index.jsonl / meta.json）
├── samples/                         两个原始轨迹样例（spec.json + trajectory.npz + labels.json）
├── docs/                            数据格式、指标口径与实验阶段记录
├── planner/                         面向下游规划任务的轻量推理 API 与自检脚本（见 planner/README.md）
├── report/                          课程报告源码与 PDF
└── slides/                          课程展示文稿
```

---

## 2. 权重清单（`weights/`）

所有权重均为 `Block-Transformer`（约 1.42M 参数，单文件 5.43 MB，推理与块数无关）：

| 权重文件 | 预测窗 | 训练/微调配置 | 适用场景 |
|---|---:|---|---|
| `weights/g2_s28.pt` | 3.0 s (24 帧) | 低塔全量 `v3+v4`（15,748 例），干净真值状态 | 低塔（3–10 块）真值状态主基线 |
| `weights/p7emp_s0.pt` | 3.0 s (24 帧) | 低塔 `v3+v4` + 经验感知误差增强 | 低塔 3 秒，对视觉感知噪声鲁棒 |
| `weights/k73_g2_p7emp_s0.pt` | 6.0 s (60 帧) | 低塔 `v3+v4` 6 秒窗 + 经验感知误差增强 | 低塔 6 秒长时域预测 |
| `weights/perc_mix_s0.pt` | 3.0 s (24 帧) | 低塔干净/感知混合训练 | 低塔通用干净与噪声输入 |
| `weights/v5tall6_base.pt` | 3.0 s (24 帧) | 高塔全量 `v5_tall`..`v5_tall6`（22,325 例，7–28 块） | 高塔微调前基线（小偏航分布） |
| `weights/v5tall6_so2.pt` | 3.0 s (24 帧) | **方案 A**：从 `v5tall6_base` 热启动，仅在 `v5tall6` 上做在线 $SO(2)$ 绕 $z$ 轴随机旋转微调 | 具备全局旋转等变性，零高塔遗忘 |
| `weights/v5tall6_so2_v9seen.pt` | 3.0 s (24 帧) | **方案 B（推荐）**：从 `v5tall6_so2` 继续热启动，`v5tall6` + `v9_mj_seen_train`（仅 9 个已见族，严格留出 4 个未见族）+ 在线 $SO(2)$ 微调 | **综合泛化最强**：覆盖高塔、低塔及 13 类复杂几何家族（6–60 块） |

---

## 3. 数据清单（`data/`）与 GitHub 容量说明

受 GitHub 单文件 **100 MB** 硬上限与仓库体积限制，所有 `< 100 MB` 的最终缓存已直接入库；超限的原始轨迹与高塔全量缓存通过仓库内置脚本完整复现：

| 数据组 | 规模与块数 | 仓库内已包含 | 未直接上传部分与复现方式 |
|---|---|---|---|
| **最终低塔** (`v3_scale3` + `v4_big`) | 15,748 塔，3–10 块 | `data/cache/v3v4_k13_h24_g2.npz`（54.3 MB，完整训练/验证/测试缓存）<br>`data/cache/splits_v3test.json`（冻结 395 例测试划分） | 原始轨迹 1.56 GB（61,851 文件）→ 用 `seqpred/generate.py` 生成 |
| **高塔** (`v5_tall`..`v5_tall6`) | 22,325 塔，7–28 块 | `data/cache/v5tall6_test743_k13_h24_g2.npz`（11.2 MB，冻结 743 例测试集缓存）<br>`data/cache/splits_v5tall6_grown.json`（冻结划分索引） | 原始轨迹 3.47 GB、全量缓存 388 MB（超 100 MB 上限）→ 用 `seqpred/generate_tall.py` + `seqpred/seqdata.py` 生成 |
| **多样 13 家族** (`v9` 家族 × MuJoCo) | 测试 596 塔（13 族）<br>微调 849 塔（仅 9 已见族）<br>6–60 块，任意 360° 朝向 | `data/cache/v9_mj_test_k13_h24.npz`（11.3 MB）<br>`data/cache/v9_mj_seen_train_k13_h24.npz`（16.5 MB）<br>`data/v9_mj_test/{index.jsonl,meta.json}`<br>`data/v9_mj_seen_train/{index.jsonl,meta.json}` | 原始轨迹 329 MB（仅渲染 3D GIF 需要）→ 用 `seqpred/generate_v9_mujoco.py` 生成（内置 `v9_families/`，不依赖外部仓库） |

---

## 4. 核心结果速览

主指标：**逐块三维位移误差 ÷ 该块最短边**（先在有效块上平均，再在样本上平均）。由于稳定塔几乎不动，主指标重点报告**仅倒塌子集**，同时给出稳定子集与倒塌分类 AUROC。

### 4.1 低塔与高塔基线结果

| 实验设置 | 3.0s 倒塌位移 | 备注 |
|---|---:|---|
| 低塔真值状态（`g2_s28`，395 测试例） | **0.2014** | 持久性基线 0.4575 的 1/2.3 |
| 低塔完整视觉感知链路（像素输入） | **0.2596**（全体 0.1517） | 感知端到端代价 +11% |
| 低塔 6 秒窗一次性预测（`k73_g2_p7emp_s0`） | **0.1639** | 2.5 s 后趋稳不发散 |
| 高塔冻结测试集（7–28 块，743 例） | **0.7350**（`v5tall6_so2`） / **0.7338**（`v5tall6_so2_v9seen`） | 稳定子集 0.0012–0.0025，AUROC 0.9985+，微调零遗忘 |

### 4.2 多样 13 家族（596 封存测试集，任意 360° 初始朝向）微调前后对比

| 模型 / 基线 | 总体 3.0s 倒塌 | 总体 3.0s 稳定 | 3.0s 旋转(°) | 倒塌 AUROC | `seen` 9 族 AUROC | `unseen` 4 族 AUROC | SO(2) 对齐前后 AUROC 差 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `v5tall6_base`（微调前） | 3.3524 | 3.5074 | 34.26 | 0.5967 | 0.6001 | 0.5942 | +0.2131（严重朝向敏感） |
| `v5tall6_so2`（方案 A） | 2.7099 | 1.6772 | 31.08 | 0.8348 | 0.8360 | 0.8308 | +0.0066（已基本等变） |
| `v5tall6_so2_v9seen`（方案 B） | **1.6555** | **0.1498** | **25.13** | **0.9607** | **0.9906** | **0.8566** | −0.0038（零朝向差） |
| `persistence_last`（同窗基线） | 3.1155 | 0.0027 | 28.39 | — | — | — | — |

> 注：在完全未参与微调的 4 个留出家族上，方案 B 在 `corbel_arch`（AUROC **1.0000**）、`mobile_balance`（**0.9974**）、`inverted_pedestal`（**0.9922**）均实现大幅跨家族泛化；`leaning_planks`（三维斜靠初态）为当前模型的结构性边界。

---

## 5. 完整复现指南

### 5.1 环境配置

```bash
# 1. 核心训练与评测依赖（纯 CPU/GPU 推理与缓存训练仅需这两个包）
pip install -r requirements.txt

# 2. 如需运行 MuJoCo 数据生成、自动出图或渲染对比 GIF，再安装：
pip install mujoco matplotlib scipy Pillow
```

> 约定：下列所有训练/评测命令均默认在 `seqpred/` 目录下执行（脚本内部相对路径基于 `seqpred/`）。

---

### 5.2 快速评测（使用仓库内置权重与缓存，无需 MuJoCo）

```bash
cd seqpred

# 1) 在多样 13 家族封存测试集（596 例）上复现微调前后全表与 4 张对比图
python eval_v9_mujoco.py \
  --cache ../data/cache/v9_mj_test_k13_h24.npz \
  --index ../data/v9_mj_test/index.jsonl \
  --out ../results/v9_mujoco_ft \
  --ckpts Base=../weights/v5tall6_base.pt \
          PlanA_SO2=../weights/v5tall6_so2.pt \
          PlanB_SO2_v9=../weights/v5tall6_so2_v9seen.pt

# 2) 在高塔冻结 743 例测试集上评测（微调前 / 方案 A / 方案 B 任选其一）
python eval_model.py \
  --cache ../data/cache/v5tall6_test743_k13_h24_g2.npz \
  --ckpt ../weights/v5tall6_so2_v9seen.pt \
  --split all \
  --out ../results/eval_v5tall6_test743

# 3) 在低塔 15,748 例缓存上验证（如需与论文冻结 395 例测试集逐位一致，见 5.4 节 --splits-file）
python eval_model.py \
  --cache ../data/cache/v3v4_k13_h24_g2.npz \
  --ckpt ../weights/g2_s28.pt \
  --out ../results/eval_v3v4_g2_s28
```

---

### 5.3 从零生成数据与构建缓存（需要 `mujoco`）

```bash
cd seqpred

# --- A. 最终低塔（v3_scale3 + v4_big，共 16,000 请求 → 清洗后 15,748 例） ---
python generate.py --out ../data/v3_scale3 --samples 4000  --workers 6 --scale 3.0 --seed0 200001
python generate.py --out ../data/v4_big    --samples 12000 --workers 6 --scale 3.0 --seed0 300001
python seqdata.py  --data ../data/v3_scale3 ../data/v4_big \
  --out ../data/cache/v3v4_k13_h24_g2.npz --obs-steps 13 --pred-start 13 --pred-end 37

# --- B. 高塔全量（v5_tall .. v5_tall6 六批次累加，清洗后 22,325 例，7–28 块） ---
python generate_tall.py --out ../data/v5_tall  --samples 1200  --layers 7  10 --u_lo 0.02  --u_hi 0.35 --seed0 950000  --workers 6
python generate_tall.py --out ../data/v5_tall2 --samples 1500  --layers 10 13 --u_lo 0.01  --u_hi 0.28 --seed0 980000  --workers 6
python generate_tall.py --out ../data/v5_tall3 --samples 2500  --layers 12 16 --u_lo 0.005 --u_hi 0.22 --seed0 990000  --workers 6
python generate_tall.py --out ../data/v5_tall4 --samples 3000  --layers 14 18 --u_lo 0.003 --u_hi 0.18 --seed0 995000  --workers 6
python generate_tall.py --out ../data/v5_tall5 --samples 6000  --layers 14 18 --u_lo 0.003 --u_hi 0.18 --seed0 1010000 --workers 6
python generate_tall.py --out ../data/v5_tall6 --samples 12000 --layers 14 18 --u_lo 0.003 --u_hi 0.18 --seed0 1030000 --workers 6
python seqdata.py --data ../data/v5_tall ../data/v5_tall2 ../data/v5_tall3 ../data/v5_tall4 ../data/v5_tall5 ../data/v5_tall6 \
  --out ../data/cache/v5tall6_k13_h24_g2.npz --obs-steps 13 --pred-start 13 --pred-end 37

# --- C. 多样 13 家族 × MuJoCo（自包含 v9_families/，无需外部仓库） ---
# C1) 封存 13 家族测试集（596 例，含 9 seen + 4 unseen）
python generate_v9_mujoco.py --out ../data/v9_mj_test \
  --target-each 8 --max-attempts 65 --seed0 20261207 --workers 12
python seqdata.py --data ../data/v9_mj_test \
  --out ../data/cache/v9_mj_test_k13_h24.npz --obs-steps 13 --pred-start 13 --pred-end 37

# C2) 仅 9 个已见家族的微调训练集（849 例，与测试集种子完全不重叠，0 未见族）
python generate_v9_mujoco.py --out ../data/v9_mj_seen_train \
  --families column_stack spiral_stair crane_counterweight space_truss bay_frame jenga_lattice tree_fork composite aspect_mix \
  --target-each 16 --max-attempts 90 --seed0 20269901 --workers 12
python seqdata.py --data ../data/v9_mj_seen_train \
  --out ../data/cache/v9_mj_seen_train_k13_h24.npz --obs-steps 13 --pred-start 13 --pred-end 37
```

---

### 5.4 从头训练与 SO(2) 微调

所有训练脚本均包含 `AdamW`、`CosineAnnealing` 调度、每轮验证保留 `best.pt` 与早停机制：

```bash
cd seqpred

# 1) 低塔主模型（直接可用仓库内置的 v3v4_k13_h24_g2.npz）
python train.py \
  --cache ../data/cache/v3v4_k13_h24_g2.npz \
  --splits-file ../data/cache/splits_v3test.json \
  --epochs 200 --patience 30 --batch 64 --static-dims 28 \
  --out ../runs/g2_s28

# 2) 高塔基线模型（需先按 5.3B 构建 v5tall6_k13_h24_g2.npz）
python train.py \
  --cache ../data/cache/v5tall6_k13_h24_g2.npz \
  --splits-file ../data/cache/splits_v5tall6_grown.json \
  --epochs 200 --patience 30 --batch 64 --static-dims 28 \
  --out ../runs/v5tall6_base

# 3) 方案 A：在线 SO(2) 旋转等变微调（不引入任何新家族数据）
python finetune_so2.py \
  --init-ckpt ../weights/v5tall6_base.pt \
  --cache ../data/cache/v5tall6_k13_h24_g2.npz \
  --splits-file ../data/cache/splits_v5tall6_grown.json \
  --epochs 40 --patience 10 --batch 64 --lr 2e-4 --warmup-epochs 2 \
  --out ../runs/v5tall6_so2

# 4) 方案 B：SO(2) + 9 个已见家族联合微调（严格留出 4 个未见族与测试集）
python finetune_so2.py \
  --init-ckpt ../runs/v5tall6_so2/best.pt \
  --cache ../data/cache/v5tall6_k13_h24_g2.npz \
  --splits-file ../data/cache/splits_v5tall6_grown.json \
  --extra-cache ../data/cache/v9_mj_seen_train_k13_h24.npz \
  --extra-val-frac 0.15 --extra-repeat 4 --extra-batch 24 \
  --epochs 25 --patience 8 --batch 64 --lr 2e-4 --warmup-epochs 2 \
  --out ../runs/v5tall6_so2_v9seen
```

---

### 5.5 渲染微调前后对比动图（需先按 5.3C1 生成原始 `data/v9_mj_test`）

```bash
cd seqpred
python viz_v9_compare_gif.py --auto-pick \
  --data ../data/v9_mj_test \
  --ckpts Base=../weights/v5tall6_base.pt \
          PlanA_SO2=../weights/v5tall6_so2.pt \
          PlanB_SO2_v9=../weights/v5tall6_so2_v9seen.pt
```

输出位于 `viz/`（同步四栏对比 `.gif`、四关键帧拼图 `.png` 与案例清单 `v9_compare_manifest.json`）。

---

## 6. 致谢与说明

- 本仓库物理数据均由 MuJoCo 生成；`seqpred/v9_families/` 中的 13 家族纯 NumPy 几何生成器复用自课程小组的 v9 跨家族塔生成方案，仅用于跨家族 MuJoCo 评测与微调验证。
- 详细的数据格式、指标定义与推理 API 契约见 [`docs/数据格式与指标.md`](docs/数据格式与指标.md) 与 [`planner/README.md`](planner/README.md)。
