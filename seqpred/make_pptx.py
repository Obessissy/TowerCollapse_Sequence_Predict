"""make_pptx.py -- 把内容稿渲染成"白板"风格的 PPT。

设计约束（按要求）：
  * 白底、无模板装饰、不放封面/目录/致谢页
  * 全部文字用**楷体**（KaiTi），同时设置 latin 与 east-asian 两个字体槽，否则中文不生效
  * **统一字号**：标题 30 pt、正文 18 pt、页脚 12 pt —— 只有这三档，脚本末尾会校验
  * 版面只用文本框 + 图片，不做任何图形装饰

数据源是内容稿 markdown 本身（`小组讨论_内容稿_全量_20261126.md`），
所以改稿子即可重出 PPT，不必两处维护。

    python make_pptx.py
"""
import pathlib
import re

from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN

ROOT = pathlib.Path(__file__).resolve().parent.parent          # work/
SRC = ROOT / '小组讨论_内容稿_全量_20261126.md'
OUT = ROOT / '小组讨论_20261126.pptx'
FIGS = ROOT / 'figs'

FONT = 'KaiTi'
SZ_TITLE, SZ_BODY, SZ_FOOT = 30, 18, 12
INK = RGBColor(0x1a, 0x1a, 0x1a)
GREY = RGBColor(0x66, 0x66, 0x66)


def _clean(t):
    """去掉 markdown 的行内反引号与多余空白——它们不该出现在幻灯片上。"""
    return re.sub(r'\s+', ' ', t.replace('`', '')).strip()


def parse(md_path):
    """解析内容稿：返回 [dict(no, title, body[list], footer, fig)]"""
    text = md_path.read_text(encoding='utf-8')
    chunks = re.split(r'^### 第 (\d+) 页\s*$', text, flags=re.M)
    pages = []
    for i in range(1, len(chunks), 2):
        no, body = int(chunks[i]), chunks[i + 1]
        m = re.search(r'\*\*标题\*\*\s*\n>\s*(.+)', body)
        if not m:
            continue
        title = _clean(m.group(1))

        # 正文：介于「正文」与「备注」之间、以 - 开头的行
        mb = re.search(r'\*\*正文（不超过三条）\*\*\s*\n(.*?)\*\*备注', body, re.S)
        items = []
        if mb:
            for line in mb.group(1).splitlines():
                line = line.strip()
                if line.startswith('- '):
                    items.append(_clean(line[2:]))

        mf = re.search(r'\*\*页脚\*\*\s*\n-\s*(.+)', body)
        footer = _clean(mf.group(1)) if mf else f'第 {no} 页'

        # 画面里若提到 figs/xxx.png 就把图放上去
        fig = None
        mfig = re.search(r'figs/(fig\d+_[a-z0-9_]+\.png)', body)
        if mfig and (FIGS / mfig.group(1)).exists():
            fig = FIGS / mfig.group(1)
        pages.append(dict(no=no, title=title, body=items, footer=footer, fig=fig))
    return pages


def set_font(run, size, color=INK, bold=False):
    """同时设置 latin 与 east-asian 字体槽；只设 font.name 中文不会变楷体。"""
    f = run.font
    f.size = Pt(size)
    f.bold = bold
    f.color.rgb = color
    f.name = FONT
    rPr = run._r.get_or_add_rPr()
    for tag in ('a:latin', 'a:ea', 'a:cs'):
        el = rPr.find('{http://schemas.openxmlformats.org/drawingml/2006/main}'
                      + tag.split(':')[1])
        if el is None:
            from lxml import etree
            el = etree.SubElement(rPr, '{http://schemas.openxmlformats.org/'
                                       'drawingml/2006/main}' + tag.split(':')[1])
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
        p.space_after = Pt(space_after)
        p.line_spacing = line_spacing
        set_font(p.add_run() and p.runs[0] or p.add_run(), size, color, bold)
        p.runs[-1].text = line
    return box


def build(pages):
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
    blank = prs.slide_layouts[6]

    for pg in pages:
        s = prs.slides.add_slide(blank)
        # 标题（论点句）
        add_text(s, 0.7, 0.45, 11.9, 1.35, [pg['title']], SZ_TITLE,
                 INK, bold=True, space_after=0, line_spacing=1.15)
        # 正文与图片
        has_fig = pg['fig'] is not None
        body_w = 5.7 if has_fig else 11.9
        add_text(s, 0.7, 2.15, body_w, 4.3,
                 ['· ' + t for t in pg['body']], SZ_BODY)
        if has_fig:
            pic = s.shapes.add_picture(str(pg['fig']), Inches(6.75), Inches(2.05))
            if pic.width > Inches(6.0):
                r = Inches(6.0) / pic.width
                pic.width, pic.height = Inches(6.0), int(pic.height * r)
            if pic.height > Inches(4.6):
                r = Inches(4.6) / pic.height
                pic.width, pic.height = int(pic.width * r), Inches(4.6)
        # 页脚
        add_text(s, 0.7, 6.85, 11.9, 0.4, [pg['footer']], SZ_FOOT, GREY,
                 space_after=0, line_spacing=1.0)

    prs.save(OUT)
    return prs


def audit(prs):
    """校验：只有三档字号；字体全为楷体；无封面/目录/致谢页。"""
    sizes, fonts, bad_words = set(), set(), []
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
                        bad_words.append((i, r.text))
    print(f'  幻灯片 {len(prs.slides)} 页')
    print(f'  字号集合 {sorted(sizes)}  （应只有 {SZ_TITLE}/{SZ_BODY}/{SZ_FOOT}）')
    print(f'  字体集合 {sorted(fonts)}  （应只有 {FONT}）')
    if bad_words:
        print(f'  ⚠ 出现致谢/目录类文字：{bad_words}')
    ok = (sizes <= {SZ_TITLE, SZ_BODY, SZ_FOOT}) and fonts == {FONT} and not bad_words
    print(f'  校验 {"通过" if ok else "未通过"}')


def main():
    pages = parse(SRC)
    print(f'[pptx] 解析到 {len(pages)} 页，其中 {sum(1 for p in pages if p["fig"])} 页带图')
    prs = build(pages)
    print(f'[pptx] 写入 {OUT}  ({OUT.stat().st_size / 1024:.0f} KB)')
    audit(prs)


if __name__ == '__main__':
    main()
