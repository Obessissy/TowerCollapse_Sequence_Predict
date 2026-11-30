"""make_pptx_deck.py -- 把内容稿渲染成「白板」风格的 PPT（支持 LaTeX 公式图）。

设计约束（沿用上一版）：
  * 白底、无模板装饰、不放封面/目录/致谢页
  * 全部文字用楷体（KaiTi），latin 与 east-asian 两个字体槽都设，否则中文不生效
  * 统一字号：标题 30 pt、正文 18 pt、页脚 12 pt，末尾会校验
  * 版面只用文本框 + 图片；公式是 `make_equations.py` 渲出来的透明 PNG

两份内容稿共用这个脚本：

    python make_pptx_deck.py                    # 详细版 51 页
    python make_pptx_deck.py --preset 29        # 29 页版（35 页，含 14 条公式）

生成器与内容稿分离，改稿子即可重出。
"""
import argparse
import json
import pathlib
import re

from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN

HERE = pathlib.Path(__file__).resolve().parent          # work/report/
FIGS = HERE / 'figures'
EQ_DIR = FIGS / 'equations'

PRESETS = {
    'detail': dict(src=HERE / '幻灯片_内容稿_详细版.md',
                   out=HERE.parent / '小组讨论_20261127_详细版.pptx'),
    '29': dict(src=HERE / '幻灯片_内容稿_29页版.md',
               out=HERE.parent / '小组讨论_20261129_35页版.pptx'),
}

FONT = 'KaiTi'
SZ_TITLE, SZ_BODY, SZ_FOOT = 30, 18, 12
INK = RGBColor(0x1a, 0x1a, 0x1a)
GREY = RGBColor(0x66, 0x66, 0x66)

SLIDE_W, SLIDE_H = 13.333, 7.5
TITLE_TOP, TITLE_H = 0.45, 1.45
BODY_TOP = 2.10
BODY_H = 4.35
FOOT_TOP = 6.90

# 公式图是 12 pt 排版、500 dpi 渲染的；按 18 pt 显示 → 缩放 18/12
EQ_DPI = 500
EQ_SCALE = SZ_BODY / 12
EQ_MAX_W = 11.6
EQ_TOP = 1.80
EQ_GAP = 0.16


def _clean(t):
    """去掉 markdown 的行内反引号与多余空白。"""
    return re.sub(r'\s+', ' ', t.replace('`', '')).strip()


def parse(md_path):
    text = md_path.read_text(encoding='utf-8')
    chunks = re.split(r'^### 第 (\d+) 页\s*$', text, flags=re.M)
    pages = []
    for i in range(1, len(chunks), 2):
        no, body = int(chunks[i]), chunks[i + 1]
        m = re.search(r'\*\*标题\*\*\s*\n>\s*(.+)', body)
        if not m:
            continue
        title = _clean(m.group(1))

        mb = re.search(r'\*\*正文（不超过四条）\*\*\s*\n(.*?)\*\*备注', body, re.S)
        items = []
        if mb:
            for line in mb.group(1).splitlines():
                line = line.strip()
                if line.startswith('- '):
                    items.append(_clean(line[2:]))

        mf = re.search(r'\*\*页脚\*\*\s*\n-\s*(.+)', body)
        footer = _clean(mf.group(1)) if mf else f'第 {no} 页'

        fig = None
        mfig = re.search(r'figures/(fig\d+_[a-z0-9_]+\.png)', body)
        if mfig and (FIGS / mfig.group(1)).exists():
            fig = FIGS / mfig.group(1)

        # 公式：**公式** 块里每行一个 `- name`，映射到 figures/equations/eq_<name>.png
        eqs = []
        meq = re.search(r'\*\*公式\*\*\s*\n(.*?)(?:\n\*\*|$)', body, re.S)
        if meq:
            for line in meq.group(1).splitlines():
                line = line.strip()
                if line.startswith('- '):
                    name = _clean(line[2:])
                    path = EQ_DIR / f'eq_{name}.png'
                    if path.exists():
                        eqs.append(path)
                    else:
                        print(f'  [!] 第 {no} 页公式 {name} 不存在：{path}')
        pages.append(dict(no=no, title=title, body=items, footer=footer, fig=fig, eqs=eqs))
    return pages


def set_font(run, size, color=INK, bold=False):
    """同时设置 latin 与 east-asian 字体槽；只设 font.name 中文不会变楷体。"""
    f = run.font
    f.size = Pt(size)
    f.bold = bold
    f.color.rgb = color
    f.name = FONT
    rPr = run._r.get_or_add_rPr()
    ns = '{http://schemas.openxmlformats.org/drawingml/2006/main}'
    for tag in ('latin', 'ea', 'cs'):
        el = rPr.find(ns + tag)
        if el is None:
            from lxml import etree
            el = etree.SubElement(rPr, ns + tag)
        el.set('typeface', FONT)


def add_text(slide, left, top, width, height, lines, size, color=INK,
             bold=False, space_after=10, line_spacing=1.35):
    box = slide.shapes.add_textbox(Inches(left), Inches(top),
                                   Inches(width), Inches(height))
    tf = box.text_frame
    tf.word_wrap = True
    for k, line in enumerate(lines):
        p = tf.paragraphs[0] if k == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.LEFT
        if line.startswith('· '):
            pPr = p._p.get_or_add_pPr()
            pPr.set('marL', str(int(Inches(0.30))))
            pPr.set('indent', str(-int(Inches(0.30))))
        p.space_after = Pt(space_after)
        p.line_spacing = line_spacing
        run = p.add_run()
        set_font(run, size, color, bold)
        run.text = line
    return box


def add_picture(slide, path, left, top, width, height):
    return slide.shapes.add_picture(str(path), Inches(left), Inches(top),
                                    Inches(width), Inches(height))


def fig_aspect(path):
    from PIL import Image
    with Image.open(path) as im:
        w, h = im.size
    return w / max(h, 1)


def place_figure(slide, path, fig_left, fig_w, fig_h, top=None):
    ar = fig_aspect(path)
    w, h = fig_w, fig_w / ar
    if h > fig_h:
        h, w = fig_h, fig_h * ar
    if top is None:
        avail = FOOT_TOP - 0.20 - BODY_TOP
        top = BODY_TOP + max(0.0, (avail - h) / 2.0)
    return add_picture(slide, path, fig_left, top, w, h)


def place_equations(slide, paths):
    """公式居中竖排；返回最后一条的下边缘（英寸）。"""
    from PIL import Image
    sizes = []
    for p in paths:
        with Image.open(p) as im:
            w_px, h_px = im.size
        sizes.append((w_px / EQ_DPI * EQ_SCALE, h_px / EQ_DPI * EQ_SCALE))

    scale = min(1.0, EQ_MAX_W / max(w for w, _ in sizes))
    sizes = [(w * scale, h * scale) for w, h in sizes]
    total = sum(h for _, h in sizes) + EQ_GAP * (len(sizes) - 1)

    # 竖直方向：从 EQ_TOP 开始，若超出 4.55 英寸就整体缩小
    limit = 4.55 - EQ_TOP
    if total > limit:
        k = limit / total
        sizes = [(w * k, h * k) for w, h in sizes]
        total *= k

    y = EQ_TOP
    for path, (w, h) in zip(paths, sizes):
        add_picture(slide, path, (SLIDE_W - w) / 2, y, w, h)
        y += h + EQ_GAP
    return y - EQ_GAP, total


def build(pages, out_path):
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(SLIDE_W), Inches(SLIDE_H)
    blank = prs.slide_layouts[6]

    for pg in pages:
        s = prs.slides.add_slide(blank)
        add_text(s, 0.7, TITLE_TOP, 11.9, TITLE_H, [pg['title']], SZ_TITLE,
                 INK, bold=True, space_after=0, line_spacing=1.12)

        body_top, body_w, fig_args = BODY_TOP, 11.9, None
        loose = False
        if pg['eqs']:
            bottom, _ = place_equations(s, pg['eqs'])
            body_top = min(5.0, bottom + 0.45)
            loose = True
        if pg['fig'] is not None:
            ar = fig_aspect(pg['fig'])
            if ar >= 1.55:
                body_w, fig_left, fig_w, fig_h = 4.85, 5.45, 7.45, 4.55
            else:
                body_w, fig_left, fig_w, fig_h = 5.60, 6.65, 6.05, 4.55
            fig_args = (pg['fig'], fig_left, fig_w, fig_h)

        add_text(s, 0.7, body_top, body_w, FOOT_TOP - 0.25 - body_top,
                 ['· ' + t for t in pg['body']], SZ_BODY,
                 space_after=16 if loose else 10, line_spacing=1.6 if loose else 1.35)
        if fig_args:
            place_figure(s, *fig_args)
        add_text(s, 0.7, FOOT_TOP, 11.9, 0.35, [pg['footer']], SZ_FOOT, GREY,
                 space_after=0, line_spacing=1.0)

    prs.save(out_path)
    return prs


def audit(prs, pages):
    sizes, fonts, bad = set(), set(), []
    for i, s in enumerate(prs.slides, 1):
        for sh in s.shapes:
            if not sh.has_text_frame:
                continue
            for p in sh.text_frame.paragraphs:
                for r in p.runs:
                    if r.font.size:
                        sizes.add(int(r.font.size.pt))
                    if r.font.name:
                        fonts.add(r.font.name)
                    if any(w in r.text for w in ('谢谢', '致谢', '目录')):
                        bad.append((i, r.text))
    titles = [p['title'] for p in pages]
    long_body = [(p['no'], len(p['body'])) for p in pages if len(p['body']) > 4]
    print(f'  幻灯片 {len(prs.slides)} 页')
    print(f'  带图 {sum(1 for p in pages if p["fig"])} 页，带公式 {sum(1 for p in pages if p["eqs"])} 页'
          f'（共 {sum(len(p["eqs"]) for p in pages)} 条式子）')
    print(f'  字号集合 {sorted(sizes)}  （应只有 {SZ_TITLE}/{SZ_BODY}/{SZ_FOOT}）')
    print(f'  字体集合 {sorted(fonts)}  （应只有 {FONT}）')
    if bad:
        print(f'  [!] 出现致谢/目录类文字：{bad}')
    if long_body:
        print(f'  [!] 正文超过四条：{long_body}')
    if len(set(titles)) != len(titles):
        print('  [!] 标题重复')
    ok = (sizes <= {SZ_TITLE, SZ_BODY, SZ_FOOT} and fonts == {FONT}
          and not bad and not long_body)
    print(f'  校验 {"通过" if ok else "未通过"}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--preset', choices=sorted(PRESETS), default='detail')
    ap.add_argument('--src', default=None)
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    cfg = PRESETS[a.preset]
    src = pathlib.Path(a.src) if a.src else cfg['src']
    out = pathlib.Path(a.out) if a.out else cfg['out']

    pages = parse(src)
    n_eq = sum(len(p['eqs']) for p in pages)
    print(f'[pptx] {src.name} -> {len(pages)} 页，其中 {sum(1 for p in pages if p["fig"])} 页带图、'
          f'{sum(1 for p in pages if p["eqs"])} 页带公式（{n_eq} 条）')
    prs = build(pages, out)
    print(f'[pptx] 写入 {out}  ({out.stat().st_size / 1024:.0f} KB)')
    audit(prs, pages)


if __name__ == '__main__':
    main()
