"""Add setup / usage / interface instructions aimed at 6th-graders to
CV_presentation.pptx, matching the existing theme (navy #0D3174, teal #00ADB9,
accent pink #E10056, yellow #FDC300, Segoe UI)."""
from __future__ import annotations

import copy
import sys

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches, Pt

SRC = "/home/arch/Downloads/CV_presentation.pptx"
OUT = sys.argv[1] if len(sys.argv) > 1 else SRC
UI_SHOT = "/tmp/opencode/ui_shot.png"

NAVY = RGBColor(0x0D, 0x31, 0x74)
TEAL = RGBColor(0x00, 0xAD, 0xB9)
TEAL_D = RGBColor(0x00, 0x81, 0x8A)
PINK = RGBColor(0xE1, 0x00, 0x56)
YELLOW = RGBColor(0xFD, 0xC3, 0x00)
GREY = RGBColor(0x85, 0x85, 0x85)
LIGHT = RGBColor(0xEA, 0xF6, 0xF7)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
FONT = "Segoe UI"

prs = Presentation(SRC)
TITLE_ONLY = prs.slide_masters[0].slide_layouts[42]  # '21_Custom Layout' (title)
BLANK = prs.slide_masters[0].slide_layouts[42]


def add_slide(title):
    s = prs.slides.add_slide(TITLE_ONLY)
    # remove any placeholder except title
    for ph in list(s.placeholders):
        if ph.placeholder_format.idx != 0:
            ph._element.getparent().remove(ph._element)
    t = s.shapes.title
    t.left, t.top = Inches(0.55), Inches(0.35)
    t.width, t.height = prs.slide_width - Inches(1.1), Inches(0.9)
    tf = t.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = ""
    r = p.add_run()
    r.text = title
    r.font.size = Pt(30)
    r.font.bold = True
    r.font.name = FONT
    r.font.color.rgb = NAVY
    p.alignment = PP_ALIGN.LEFT
    # teal underline bar
    bar = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.6), Inches(1.22),
                             Inches(1.6), Inches(0.09))
    bar.fill.solid(); bar.fill.fore_color.rgb = TEAL
    bar.line.fill.background(); bar.shadow.inherit = False
    return s


def card(s, l, t, w, h, fill=LIGHT, line=None, radius=0.06):
    box = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(l), Inches(t),
                             Inches(w), Inches(h))
    try:
        box.adjustments[0] = radius
    except Exception:
        pass
    box.fill.solid(); box.fill.fore_color.rgb = fill
    if line is None:
        box.line.fill.background()
    else:
        box.line.color.rgb = line; box.line.width = Pt(1.5)
    box.shadow.inherit = False
    box.text_frame.text = ""
    return box


def text(s, l, t, w, h, lines, size=16, color=NAVY, bold=False,
         bullet=False, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP,
         space_after=4, line_spacing=1.05):
    """lines: list of str | (str, dict) | ('__gap__',) for spacing."""
    tb = s.shapes.add_textbox(Inches(l), Inches(t), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = Inches(0.08); tf.margin_right = Inches(0.08)
    first = True
    for item in lines:
        if isinstance(item, tuple) and item and item[0] == "__gap__":
            p = tf.paragraphs[0] if first else tf.add_paragraph()
            p.text = ""; p.size = Pt(item[1] if len(item) > 1 else 6)
            first = False
            continue
        opts = {}
        if isinstance(item, tuple):
            item, opts = item
        # embedded newlines -> one paragraph per line (a raw newline inside a
        # run collapses into a vertical tab that renders one glyph per line).
        parts = str(item).split("\n")
        for k, part in enumerate(parts):
            p = tf.paragraphs[0] if first else tf.add_paragraph()
            first = False
            prefix = "•  " if (bullet and not opts.get("nobullet") and k == 0) else ""
            r = p.add_run(); r.text = prefix + part
            r.font.size = Pt(opts.get("size", size))
            r.font.bold = opts.get("bold", bold)
            r.font.name = FONT
            r.font.color.rgb = opts.get("color", color)
            p.alignment = opts.get("align", align)
            p.space_after = Pt(0 if k < len(parts) - 1 else space_after)
            p.line_spacing = line_spacing
    return tb


def num_badge(s, l, t, n, d=0.62, fill=TEAL):
    c = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(l), Inches(t),
                           Inches(d), Inches(d))
    c.fill.solid(); c.fill.fore_color.rgb = fill
    c.line.fill.background(); c.shadow.inherit = False
    tf = c.text_frame
    tf.margin_top = 0; tf.margin_bottom = 0
    p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
    r = p.add_run(); r.text = str(n)
    r.font.size = Pt(20); r.font.bold = True; r.font.name = FONT
    r.font.color.rgb = WHITE
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    return c


def key_cap(s, l, t, label, w=1.0, h=0.5, fill=NAVY, txtcolor=WHITE):
    b = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(l), Inches(t),
                           Inches(w), Inches(h))
    try:
        b.adjustments[0] = 0.22
    except Exception:
        pass
    b.fill.solid(); b.fill.fore_color.rgb = fill
    b.line.fill.background(); b.shadow.inherit = False
    tf = b.text_frame; tf.margin_top = 0; tf.margin_bottom = 0
    p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
    r = p.add_run(); r.text = label
    r.font.size = Pt(15); r.font.bold = True; r.font.name = FONT
    r.font.color.rgb = txtcolor
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    return b


new = []

# ---------------------------------------------------------------- 1. Quick start
s = add_slide("Быстрый старт: установка и запуск")
card(s, 0.55, 1.55, 6.0, 5.35)
text(s, 0.8, 1.7, 5.6, 0.5, ["1.  Что нужно из программ"], size=19, bold=True, color=TEAL_D)
text(s, 0.8, 2.2, 5.6, 1.5, [
    "Python 3 и библиотеки из requirements.txt:",
    ("chess, opencv-python, numpy, torch, torchvision, Pillow",
     {"color": GREY, "size": 15}),
], size=16)
text(s, 0.8, 3.15, 5.6, 0.5, ["2.  Установка (в папке проекта)"], size=19, bold=True, color=TEAL_D)
card(s, 0.8, 3.62, 5.5, 0.62, fill=NAVY)
text(s, 0.95, 3.7, 5.3, 0.5, ["pip install -r requirements.txt"],
     size=15, color=WHITE, bold=True)
text(s, 0.8, 4.45, 5.6, 0.5, ["3.  Запуск судьи"], size=19, bold=True, color=TEAL_D)
card(s, 0.8, 4.92, 5.5, 0.62, fill=NAVY)
text(s, 0.95, 5.0, 5.3, 0.5, ["python LIVE_OCC.py"],
     size=15, color=WHITE, bold=True)
text(s, 0.8, 5.65, 5.6, 0.9, [
    ("Если камера не первая:  python LIVE_OCC.py --cam 1",
     {"color": GREY, "size": 14}),
    ("Без окна (проверка):  --no-window", {"color": GREY, "size": 14}),
], size=14)

card(s, 6.85, 1.55, 5.95, 5.35, fill=WHITE, line=TEAL)
text(s, 7.1, 1.7, 5.5, 0.5, ["Что такое LIVE_OCC.py?"], size=19, bold=True, color=TEAL_D)
text(s, 7.1, 2.2, 5.5, 4.4, [
    "Это «живой» шахматный судья. Он смотрит на настоящую доску",
    "через камеру и сам понимает, какой ход был сделан.",
    ("__gap__", 8),
    "Слева — картинка с камеры (то, что «видит» программа).",
    "Справа — доска, которую она распознала.",
    ("__gap__", 8),
    ("Совет: камера должна видеть всю доску целиком, а свет — быть ровным.",
     {"color": PINK, "size": 15, "bold": True}),
    ("__gap__", 6),
    ("Проверка без камеры:  python LIVE_DEMO.py --src videos/v4.mp4 --out out.mp4",
     {"color": GREY, "size": 13}),
], size=16, bullet=False)
new.append(s)

# ---------------------------------------------------------------- 2. Interface
s = add_slide("Интерфейс: что где находится")
s.shapes.add_picture(UI_SHOT, Inches(0.55), Inches(1.5),
                     width=Inches(12.23))
# labels under image
card(s, 0.55, 6.05, 6.0, 1.0, fill=LIGHT)
text(s, 0.75, 6.12, 5.7, 0.85, [
    ("СЛЕВА — камера", {"bold": True, "color": TEAL_D, "size": 16}),
    ("Зелёный контур = программа нашла доску", {"size": 13, "color": NAVY}),
], size=14)
card(s, 6.8, 6.05, 6.0, 1.0, fill=LIGHT)
text(s, 7.0, 6.12, 5.7, 0.85, [
    ("СПРАВА — доска судьи", {"bold": True, "color": TEAL_D, "size": 16}),
    ("Зелёным подсвечен последний ход; внизу — статус", {"size": 13, "color": NAVY}),
], size=14)
new.append(s)

# ---------------------------------------------------------------- 3. Controls
s = add_slide("Управление: всего 4 клавиши")
keys = [
    ("ПРОБЕЛ", "Сделать снимок доски и проверить ход", TEAL),
    ("U", "Отменить последний ход (undo)", NAVY),
    ("R", "Начать партию заново (reset)", GREY),
    ("Q  /  ESC", "Выйти из программы", PINK),
]
y = 1.65
for k, desc, col in keys:
    card(s, 0.6, y, 12.1, 1.05, fill=LIGHT)
    key_cap(s, 0.95, y + 0.24, k, w=2.3, h=0.58, fill=col)
    text(s, 3.6, y + 0.2, 8.8, 0.7, [desc], size=20, color=NAVY,
         anchor=MSO_ANCHOR.MIDDLE)
    y += 1.28
text(s, 0.6, y + 0.05, 12.1, 0.6, [
    ("Порядок: сначала ПРОБЕЛ на стартовой позиции, потом — после каждого хода.",
     {"color": PINK, "bold": True, "size": 16}),
], size=16)
new.append(s)

# ---------------------------------------------------------------- 4. Step by step
s = add_slide("Как играть: пошагово")
steps = [
    ("Поставьте доску так, чтобы камера видела её целиком.\nБелые — слева (ближе к камере), чёрные — справа."),
    ("Запустите программу. Дождитесь зелёного контура вокруг доски — значит, доска найдена."),
    ("Нажмите ПРОБЕЛ один раз на стартовой позиции — это «запоминание» начала."),
    ("Сделайте ход рукой и уберите руку с доски."),
    ("Нажмите ПРОБЕЛ — программа сравнит и покажет ваш ход справа."),
    ("Ошиблись? Нажмите U (отменить) и повторите ход. R — начать заново."),
]
y = 1.6
for i, txt in enumerate(steps, 1):
    card(s, 0.6, y, 12.1, 0.82, fill=(LIGHT if i % 2 else WHITE), line=(TEAL if i % 2 == 0 else None))
    num_badge(s, 0.8, y + 0.1, i)
    text(s, 1.65, y + 0.08, 10.8, 0.7, [txt], size=16,
         anchor=MSO_ANCHOR.MIDDLE)
    y += 0.9
new.append(s)

# ---------------------------------------------------------------- 5. Verdict meaning
s = add_slide("Что показывает правая панель")
card(s, 0.6, 1.6, 5.95, 4.9, fill=WHITE, line=TEAL)
text(s, 0.85, 1.75, 5.5, 0.5, ["Ход принят  ✔"], size=20, bold=True, color=TEAL_D)
text(s, 0.85, 2.25, 5.5, 4.0, [
    "Внизу справа появляется ход, например:  e4  или  Nf3",
    ("__gap__", 6),
    "Клетки «откуда» и «куда» подсвечиваются зелёным.",
    ("__gap__", 6),
    "Значит, ход по правилам — фигура так ходить может.",
], size=16)

card(s, 6.8, 1.6, 5.95, 4.9, fill=WHITE, line=PINK)
text(s, 7.05, 1.75, 5.5, 0.5, ["Ход не принят  ✘"], size=20, bold=True, color=PINK)
text(s, 7.05, 2.25, 5.5, 4.0, [
    "Написано «no move» — доска справа НЕ меняется.",
    ("__gap__", 6),
    "Причины: фигура так не ходит, король под шахом,",
    "поле занято своей фигурой и т. п.",
    ("__gap__", 6),
    ("Совет: поправьте фигуру и нажмите ПРОБЕЛ снова.",
     {"color": GREY, "size": 14}),
], size=16)
text(s, 0.6, 6.62, 12.1, 0.5, [
    ("Если рука попала в кадр — просто уберите её и повторите ПРОБЕЛ.",
     {"color": NAVY, "size": 15}),
], size=15)
new.append(s)

# ---------------------------------------------------------------- 6. Rules of setup
s = add_slide("Правила хорошего снимка")
tips = [
    ("Свет", "Ровный, без резких теней и бликов на доске."),
    ("Камера", "Стоит неподвижно и видит все 4 угла доски."),
    ("Рука", "Убирайте руку с доски перед нажатием ПРОБЕЛ."),
    ("Фигуры", "Стоят ровно в центре клеток, не на границе."),
]
x = 0.6
for i, (h, d) in enumerate(tips):
    card(s, x, 1.75, 2.9, 3.4, fill=LIGHT)
    num_badge(s, x + 1.1, 1.95, i + 1, fill=TEAL)
    text(s, x + 0.2, 2.75, 2.5, 0.5, [h], size=20, bold=True,
         color=TEAL_D, align=PP_ALIGN.CENTER)
    text(s, x + 0.2, 3.3, 2.5, 1.7, [d], size=15, color=NAVY,
         align=PP_ALIGN.CENTER)
    x += 3.05
text(s, 0.6, 5.5, 12.1, 1.2, [
    ("Главное правило:  один ход  →  убрать руку  →  один ПРОБЕЛ.",
     {"color": PINK, "bold": True, "size": 22}),
], size=22, align=PP_ALIGN.CENTER)
new.append(s)


# ---------------------------------------------------------------- reorder
# Desired order: original title(0) roles(1) how(2), then the six new slides,
# then the closing "Спасибо" slide last.
sldIdLst = prs.slides._sldIdLst
ids = list(sldIdLst)
orig = ids[:3]          # 0,1,2
closing = ids[3]        # the original last slide (Спасибо)
added = ids[4:]         # newly appended slides
for sid in list(sldIdLst):
    sldIdLst.remove(sid)
for sid in orig + added + [closing]:
    sldIdLst.append(sid)

prs.save(OUT)
print("saved", OUT, "slides:", len(prs.slides))
