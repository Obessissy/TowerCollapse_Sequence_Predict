"""make_equations.py -- 把报告里的关键公式渲染成透明 PNG，供幻灯片使用。

用本机 TeX Live 的 latex + dvipng（真 LaTeX 排版，和报告同一套字形），
输出到 figures/equations/eq_<name>.png，并在 meta.json 里记下每张图的
像素尺寸与对应 LaTeX 源，方便核对。

    python make_equations.py
"""
import json
import pathlib
import shutil
import subprocess
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE / 'figures' / 'equations'
OUT.mkdir(parents=True, exist_ok=True)

DPI = 500

# 名字 -> LaTeX 正文（不含 $$；不要写中文，article 默认没有中文字库）
EQUATIONS = {
    'metric': r"""\mathrm{pos\_err}(t)=\frac{1}{|\mathcal S|}\sum_{s\in\mathcal S}\frac{1}{|\mathcal B_s|}
\sum_{b\in\mathcal B_s}\frac{\lVert \hat p_b(t)-p_b(t)\rVert}{\min(w_b,d_b,h_b)}""",

    'rot': r"""\mathrm{rot\_err}(t)=\frac{1}{|\mathcal S|}\sum_{s}\frac{1}{|\mathcal B_s|}\sum_{b}
2\arccos\bigl\lvert\langle \hat q_b(t),\,q_b(t)\rangle\bigr\rvert""",

    'geom': r"""w\in[0.075,0.135]\cdot s,\qquad d\in[0.78,1.00]\cdot w,\qquad
h\in[0.60,1.00]\cdot\min(w,d)""",

    'token': r"""h_{i,k}=\mathrm{MLP}_{\mathrm{state}}\bigl(\mathrm{obs}_{k,i}\bigr)
+\mathrm{Fourier}(t_k)+\mathrm{MLP}_{\mathrm{static}}\bigl(\mathrm{static}_i\bigr)""",

    'arch': r"""c_i=\mathrm{BlockAttn}\Bigl(\operatorname*{Pool}_{k=1..13} h_{i,k}\Bigr),
\qquad \hat y_{i,t}=\mathrm{Dec}\bigl(q_{i,t},\,\{c_j\}_{j=1}^{n}\bigr)""",

    'loss': r"""\mathcal L=\underbrace{\frac{1}{|B|}\sum_b\frac{1}{H}\sum_h w_h
\frac{\lVert\hat p-p\rVert_1}{\mathrm{edge}}}_{\mathrm{position}}
+\lambda_r\underbrace{\frac{1}{|B|}\sum_b\frac{1}{H}\sum_h
2\arccos\lvert\langle\hat q,q\rangle\rvert}_{\mathrm{rotation}}
+\lambda_{\mathrm{aux}}\,\mathcal L_{\mathrm{aux}}""",

    'timew': r"""w_h=1+(g-1)\left(\frac{h}{H}\right)^{\gamma},
\qquad \frac{1}{H}\sum_h w_h = 1""",

    'noise': r"""v_t=\Delta p_t-\Delta p_{t-1}\ \Longrightarrow\ \sigma_v=\sqrt{2}\,\sigma,
\qquad
\varepsilon_t=\rho\,\varepsilon_{t-1}+\sqrt{1-\rho^{2}}\,\eta_t""",

    'ode': r"""\dot s=f_\theta(s,c),\quad s=(\Delta p,\,v,\,q,\,\omega),\quad
\dot p=v,\quad \dot q=\tfrac12\,[0,\omega]\otimes q""",

    'iou': r"""\mathcal L=\underbrace{\bigl(1-\mathrm{IoU}(\mathrm{box}_v,M_v)\bigr)}_{\mathrm{recall}}
+\underbrace{\Bigl(1-\mathrm{IoU}\bigl(\mathrm{box}_v,\textstyle\bigcup_k M_{k,v}\bigr)\Bigr)}_{\mathrm{precision}}""",

    'proj': r"""u=f\cdot\frac{x}{-z}+\frac{W}{2},\qquad v=\frac{H}{2}-f\cdot\frac{y}{-z}""",

    'power': r"""\mathrm{err}=1.079\cdot N^{-0.096}
\qquad\Longrightarrow\qquad 0.4141\ (N=20\,839),\ 0.4421\ (10\,920),\ 0.4672\ (5\,944)""",

    'risk': r"""\mathrm{risk}=\underbrace{0.7\,p_{\mathrm{collapse}}}_{\mathrm{model}}
+\underbrace{0.3\,\frac{\max_h\lVert \hat p_h-p_0\rVert/\mathrm{edge}}
{\max_{\mathrm{cand}}\bigl(\max_h\lVert\hat p_h-p_0\rVert/\mathrm{edge}\bigr)}}_{\mathrm{displacement}}""",

    'sens': r"""\Delta(t)=\frac{\bigl\lVert p^{(1)}(t)-p^{(2)}(t)\bigr\rVert}{\mathrm{edge}}""",
}

HEAD = r"""\documentclass[12pt]{article}
\usepackage{amsmath,amssymb}
\usepackage{bm}
\pagestyle{empty}
\setlength{\textwidth}{22cm}
\begin{document}
\noindent$%s$
\end{document}
"""


def render(name, body):
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        tex = tmp / 'eq.tex'
        tex.write_text(HEAD % body, encoding='utf-8')
        r = subprocess.run(['latex', '-interaction=nonstopmode', '-halt-on-error', 'eq.tex'],
                           cwd=tmp, capture_output=True, text=True, timeout=180)
        if r.returncode != 0:
            print(f'  [fail] {name}: latex 失败\n{r.stdout[-800:]}')
            return None
        r = subprocess.run(['dvipng', '-D', str(DPI), '-T', 'tight', '-bg', 'Transparent',
                            '-o', str(OUT / f'eq_{name}.png'), 'eq.dvi'],
                           cwd=tmp, capture_output=True, text=True, timeout=180)
        if r.returncode != 0:
            print(f'  [fail] {name}: dvipng 失败\n{r.stderr[-500:]}')
            return None
    return OUT / f'eq_{name}.png'


def main():
    meta = {}
    try:
        from PIL import Image
    except ModuleNotFoundError:
        Image = None
    for name, body in EQUATIONS.items():
        path = render(name, body)
        if path is None:
            continue
        size = None
        if Image is not None:
            with Image.open(path) as im:
                size = im.size
        meta[name] = dict(file=f'eq_{name}.png', px=size, dpi=DPI,
                          latex='$' + body.replace('\n', ' ') + '$')
        print(f'  [ok] {name:8s} {size}')
    (OUT / 'meta.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'\n{len(meta)}/{len(EQUATIONS)} 张公式图 -> {OUT}')


if __name__ == '__main__':
    main()
