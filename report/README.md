# 报告工程（TowerCollapse 子任务二）

两个交付物都在这个目录里：

| 交付物 | 位置 |
|---|---|
| 报告 PDF（56 页） | `report/main.pdf` |
| 讲解用 PPT（51 页） | `work/小组讨论_20261127_详细版.pptx` |

## 1. 报告：编译

`main.tex` 是入口，用 **XeLaTeX**（不是 pdfLaTeX，`config.tex` 里走 ctex/xeCJK）。

```powershell
cd D:\大四上\Cognitive_Reasoning\Project\work\report
xelatex -interaction=nonstopmode main.tex
bibtex main
xelatex -interaction=nonstopmode main.tex
xelatex -interaction=nonstopmode main.tex
```

| 文件 | 作用 |
|---|---|
| `main.tex` | 入口：标题、摘要、各节 `\input`、参考文献、附录 |
| `sections/*.tex` | 正文各节（`08a`/`08b` 是感知支线的两半） |
| `config.tex` `template22.sty` | 课程模板（中文变体，抄自 `D:\大四上\AIDR\hw\report\`） |
| `reference.bib` | 18 条参考文献 |
| `figures/*.png` | 十张图（见下） |
| `figures/equations/eq_*.png` | 14 条公式（真 LaTeX 排版，供幻灯片用） |

## 2. 图与公式：三个脚本

| 脚本 | 产出 | 数据来源 |
|---|---|---|
| `make_paper_figures.py` | `fig1`–`fig7`：阶梯、曲线、块数、幂律、敏感性、机制、六秒 | `work/runs/*.json` |
| `make_tower_figures.py` | `fig8_towers`（短塔）、`fig9_tall`（高塔）、`fig10_views`（五视角+掩模） | 本机 MuJoCo 渲染 + `work/data/perc5_v3` |
| `make_equations.py` | `figures/equations/eq_*.png`（14 条公式，latex + dvipng，500 dpi 透明底） | 本文件 `EQUATIONS` 字典 |

改图之后先跑对应脚本，再编译三遍（交叉引用要两遍才稳）。

## 3. PPT：改稿子即可重出

PPT 由内容稿**自动生成**，不要手工改 pptx：

```powershell
cd D:\大四上\Cognitive_Reasoning\Project\work\report
C:\ProgramData\anaconda3\python.exe make_equations.py            # 公式图（改了公式才要跑）
C:\ProgramData\anaconda3\python.exe make_pptx_deck.py            # 51 页详解版
C:\ProgramData\anaconda3\python.exe make_pptx_deck.py --preset 29  # 35 页含公式版
```

- 内容源：`幻灯片_内容稿_详细版.md`（51 页，每页给标题/画面/正文/备注/页脚）
- 版式约束：白底无装饰、全篇楷体、字号只有 30/18/12 三档、不放封面与致谢页；
  脚本末尾会自校验这几条
- 带图的页：图的宽高比 ≥1.55 时图占右侧 7.45 英寸并竖直居中，否则窄图靠右

## 4. 两个约定

1. **数字只认 `work/runs/*.json` 与 `work/*.md`。** 正文里的每个数都能在那些文件里查到；
   如果改了 run 或缓存，先改那些 md，再回来改本节。
2. **口径必须带名字。** 同一个 `persistence` 在三套协议下是 1.0253 / 1.3232 / 0.4575，
   所以引用基线时一律标注 `k7` 或 `k13`，否则读起来会自相矛盾（见 §3 末段）。
