"""Rewrite slide 3 ("Как всё работает") so it matches what the code actually
does, and replace the old single-piece debug screenshots with real board
detection / warp images."""
from __future__ import annotations

import sys

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE_TYPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches, Pt

SRC = "/home/arch/Downloads/CV_presentation.pptx"
OUT = sys.argv[1] if len(sys.argv) > 1 else SRC
LEFT = "/tmp/opencode/s3_left.png"
RIGHT = "/tmp/opencode/s3_right.png"

NAVY = RGBColor(0x0D, 0x31, 0x74)
TEAL = RGBColor(0x00, 0xAD, 0xB9)
TEAL_D = RGBColor(0x00, 0x81, 0x8A)
PINK = RGBColor(0xE1, 0x00, 0x56)
GREY = RGBColor(0x85, 0x85, 0x85)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
FONT = "Segoe UI"

prs = Presentation(SRC)
s = prs.slides[2]

# --- remove everything except the title placeholder ---
title = s.shapes.title
keep_id = title.shape_id if title is not None else None
for sh in list(s.shapes):
    if sh.shape_id != keep_id:
        sh._element.getparent().remove(sh._element)

# title stays; keep its look


def tb(l, t, w, h, lines, size=15, color=WHITE, bold=False, space=4):
    box = s.shapes.add_textbox(Inches(l), Inches(t), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.05); tf.margin_right = Inches(0.05)
    first = True
    for item in lines:
        opts = {}
        if isinstance(item, tuple):
            item, opts = item
        parts = str(item).split("\n")
        for k, part in enumerate(parts):
            p = tf.paragraphs[0] if first else tf.add_paragraph()
            first = False
            r = p.add_run(); r.text = part
            r.font.size = Pt(opts.get("size", size))
            r.font.bold = opts.get("bold", bold)
            r.font.name = FONT
            r.font.color.rgb = opts.get("color", color)
            p.alignment = opts.get("align", PP_ALIGN.LEFT)
            p.space_after = Pt(space)
    return box


# Intro line (updated, honest)
tb(0.6, 1.35, 12.1, 1.25, [
    ("Два этапа: (1) по кадру восстановить позицию на доске, "
     "(2) проверить, что ход — один и легальный.", {"bold": True, "size": 17}),
], size=17)

# Left image + caption  (frame is 1280x720)
s.shapes.add_picture(LEFT, Inches(0.6), Inches(2.5), width=Inches(5.6))
tb(0.6, 5.82, 5.6, 0.4, [
    ("1. Находим доску и выпрямляем её в квадрат 8×8",
     {"color": TEAL, "size": 14, "bold": True}),
])

# Right image + caption  (square 640x640 -> size by height)
s.shapes.add_picture(RIGHT, Inches(7.0), Inches(2.45), height=Inches(3.2))
tb(7.0, 5.82, 5.6, 0.4, [
    ("2. Читаем клетки и сравниваем с прошлой позицией",
     {"color": TEAL, "size": 14, "bold": True}),
])

# Bottom explanation, two columns
tb(0.6, 6.35, 5.9, 1.0, [
    ("Каждая клетка: пусто / занято",
     {"size": 13, "color": TEAL, "bold": True}),
    ("Два чистых кадра — до и после хода — дают карту",
     {"size": 12, "color": WHITE}),
    ("изменений: что опустело, что заполнилось.",
     {"size": 12, "color": WHITE}),
], size=12)

tb(7.0, 6.35, 5.6, 1.0, [
    ("Ход — среди легальных (python-chess)",
     {"size": 13, "color": TEAL, "bold": True}),
    ("Единственный ход, объясняющий изменения, — ответ;",
     {"size": 12, "color": WHITE}),
    ("тип фигуры знать не обязательно.",
     {"size": 12, "color": TEAL}),
], size=12)

prs.save(OUT)
print("saved", OUT)
