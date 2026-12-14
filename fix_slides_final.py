"""Edit the current deck:
1) Slide 3 ("Как всё работает"): remove the misaligned grid image and its
   caption; keep the real camera frame with the detected board, recount the
   rest as text so the slide has no empty half.
2) Insert a new "Известные ограничения" slide before the final "Спасибо".
"""
from __future__ import annotations

import sys

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE, MSO_SHAPE_TYPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

DECK = sys.argv[1] if len(sys.argv) > 1 else "/home/arch/Downloads/CV_presentation.pptx"

NAVY = RGBColor(0x0D, 0x31, 0x74)
TEAL = RGBColor(0x00, 0xAD, 0xB9)
TEAL_D = RGBColor(0x00, 0x81, 0x8A)
PINK = RGBColor(0xE1, 0x00, 0x56)
YELLOW = RGBColor(0xFD, 0xC3, 0x00)
GREY = RGBColor(0x85, 0x85, 0x85)
LIGHT = RGBColor(0xEA, 0xF6, 0xF7)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
FONT = "Segoe UI"

prs = Presentation(DECK)
TITLE_ONLY = prs.slide_masters[0].slide_layouts[42]


def add_slide(title):
    s = prs.slides.add_slide(TITLE_ONLY)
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
    r = p.add_run(); r.text = title
    r.font.size = Pt(30); r.font.bold = True
    r.font.name = FONT; r.font.color.rgb = NAVY
    p.alignment = PP_ALIGN.LEFT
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
        for k, part in enumerate(str(item).split("\n")):
            p = tf.paragraphs[0] if first else tf.add_paragraph()
            first = False
            prefix = "•  " if (bullet and not opts.get("nobullet") and k == 0) else ""
            r = p.add_run(); r.text = prefix + part
            r.font.size = Pt(opts.get("size", size))
            r.font.bold = opts.get("bold", bold)
            r.font.name = FONT
            r.font.color.rgb = opts.get("color", color)
            p.alignment = opts.get("align", align)
            p.space_after = Pt(0 if k < len(str(item).split("\n")) - 1 else space_after)
            p.line_spacing = line_spacing
    return tb


# ---------------------------------------------------------------- slide 3 edit
s3 = prs.slides[2]
assert s3.shapes.title.text_frame.text == "Как всё работает"
# remove the grid picture (square 640x640) and the caption that describes it
for sh in list(s3.shapes):
    if sh.shape_type == MSO_SHAPE_TYPE.PICTURE:
        w, h = sh.width, sh.height
        if abs(w - h) < Inches(0.05):          # the 640x640 grid image
            sh._element.getparent().remove(sh._element)
# remove the "2. Читаем клетки..." caption (right column)
for sh in list(s3.shapes):
    if sh.has_text_frame and sh.text_frame.text.startswith("2. Читаем клетки"):
        sh._element.getparent().remove(sh._element)
# remove the two old bottom explanation blocks; we re-lay the slide cleanly.
for sh in list(s3.shapes):
    if sh.has_text_frame and (sh.text_frame.text.startswith("Каждая клетка:")
                              or sh.text_frame.text.startswith("Ход — среди легальных")):
        sh._element.getparent().remove(sh._element)

# re-lay: left = camera frame (already there), right = text about stage 2
# enlarge the remaining camera image a bit and put a caption under it
pics = [sh for sh in s3.shapes if sh.shape_type == MSO_SHAPE_TYPE.PICTURE]
if pics:
    pic = pics[0]
    pic.left, pic.top = Inches(0.6), Inches(2.35)
    pic.width = Inches(6.3)
    pic.height = Inches(6.3 * 720 / 1280)

# caption under the camera image (stage 1)
for sh in list(s3.shapes):
    if sh.has_text_frame and sh.text_frame.text.startswith("1. Находим доску"):
        sh._element.getparent().remove(sh._element)
text(s3, 0.6, 5.95, 6.3, 0.5, [
    ("1. Находим доску и выпрямляем её в квадрат 8×8",
     {"color": TEAL, "size": 15, "bold": True}),
], size=15)

# right column: stage 2 explained in text (no grid image)
card(s3, 7.2, 2.35, 5.5, 3.35, fill=LIGHT)
text(s3, 7.45, 2.55, 5.05, 3.0, [
    ("2. Сравниваем с прошлой позицией", {"color": TEAL_D, "size": 16, "bold": True}),
    ("__gap__", 4),
    ("Каждая клетка: пусто / занято.", {"size": 14, "color": NAVY}),
    ("__gap__", 3),
    ("Два чистых кадра — до и после хода — дают карту изменений:",
     {"size": 14, "color": NAVY}),
    ("что опустело, что заполнилось.", {"size": 14, "color": NAVY}),
    ("__gap__", 8),
    ("Ход — среди легальных (python-chess)", {"color": TEAL_D, "size": 16, "bold": True}),
    ("__gap__", 4),
    ("Единственный ход, объясняющий изменения, — ответ;",
     {"size": 14, "color": NAVY}),
    ("тип фигуры знать не обязательно.", {"size": 14, "color": TEAL}),
], size=14)

# ------------------------------------------------------------------ bug slide
bug = add_slide("Известные ограничения (что пока не идеально)")
text(bug, 0.6, 1.35, 12.1, 0.9, [
    ("Мы честно показываем, где ошибаемся — и что делаем, чтобы это починить.",
     {"size": 16, "bold": True, "color": NAVY}),
], size=16)

bugs = [
    ("Распознавание хода на видео",
     "Иногда путает клетки (например, видит a3 вместо Nf3). Работаем над "
     "надёжным сравнением «до/после».", PINK),
    ("Свет и тени",
     "Резкие тени и блики меняют яркость клеток и мешают сравнению. Нужен "
     "ровный свет.", TEAL),
    ("Камера должна стоять",
     "Если сдвинуть камеру или доску — надо заново нажать ПРОБЕЛ на стартовой "
     "позиции.", TEAL_D),
    ("Рука в кадре",
     "Если рука или тень попали в снимок, ход может не распознаться — "
     "появится «no move». Уберите руку и повторите ПРОБЕЛ.", NAVY),
]
y = 2.35
for title, desc, col in bugs:
    card(bug, 0.6, y, 12.1, 1.02, fill=LIGHT)
    badge = bug.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.6), Inches(y),
                                 Inches(0.16), Inches(1.02))
    badge.fill.solid(); badge.fill.fore_color.rgb = col
    badge.line.fill.background(); badge.shadow.inherit = False
    text(bug, 0.95, y + 0.10, 11.6, 0.4, [(title, {"bold": True, "size": 15,
                                                    "color": NAVY})], size=15)
    text(bug, 0.95, y + 0.44, 11.6, 0.55, [(desc, {"size": 12.5, "color": GREY})],
         size=12.5)
    y += 1.13

# move the bug slide to just before the final "Спасибо" slide
xml_slides = prs.slides._sldIdLst
ids = list(xml_slides)
# after add_slide the bug slide is the last id
bug_id = ids[-1]
xml_slides.remove(bug_id)
xml_slides.insert(len(list(xml_slides)) - 1, bug_id)

prs.save(DECK)
print("saved", DECK)
for i, sl in enumerate(prs.slides):
    print(i, repr((sl.shapes.title.text_frame.text if sl.shapes.title else "?")[:45]))
