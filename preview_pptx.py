"""Rough PNG preview of the pptx slides (shapes, text, pictures) with PIL so
layout issues (overflow/overlap) can be eyeballed without an office suite."""
from __future__ import annotations

import sys

from PIL import Image, ImageDraw, ImageFont
from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE
from pptx.util import Emu

SRC = sys.argv[1]
OUT = sys.argv[2]
SCALE = 96 / 914400  # EMU -> px at 96 dpi

FONT_REG = "/usr/share/fonts/TTF/DejaVuSans.ttf"
FONT_BOLD = "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf"

prs = Presentation(SRC)
W = int(prs.slide_width * SCALE)
H = int(prs.slide_height * SCALE)


def px(v):
    return int(v * SCALE)


def font(size_pt, bold=False):
    # 1pt at 96dpi = 1.333px
    return ImageFont.truetype(FONT_BOLD if bold else FONT_REG,
                              max(6, int(size_pt * 96 / 72)))


def run_color(r, default=(13, 49, 116)):
    try:
        if r.font.color and r.font.color.type is not None:
            c = r.font.color.rgb
            return (c[0], c[1], c[2])
    except Exception:
        pass
    return default


def wrap(draw, text, fnt, max_w):
    words = text.split()
    lines, cur = [], ""
    for w in words:
        t = (cur + " " + w).strip()
        if draw.textlength(t, font=fnt) <= max_w or not cur:
            cur = t
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


slides_out = []
for si, slide in enumerate(prs.slides):
    img = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(img)
    for sh in slide.shapes:
        l, t = px(sh.left), px(sh.top)
        w, h = px(sh.width), px(sh.height)
        if sh.shape_type == MSO_SHAPE_TYPE.PICTURE:
            try:
                import io
                im = Image.open(io.BytesIO(sh.image.blob)).convert("RGB")
                im = im.resize((max(1, w), max(1, h)))
                img.paste(im, (l, t))
            except Exception:
                d.rectangle([l, t, l + w, t + h], outline=(200, 200, 200))
            continue
        # shape fill / outline
        try:
            fill = None
            if sh.fill.type is not None and sh.fill.type == 1:
                c = sh.fill.fore_color.rgb
                fill = (c[0], c[1], c[2])
        except Exception:
            fill = None
        line = None
        try:
            if sh.line.color and sh.line.color.type is not None:
                c = sh.line.color.rgb
                line = (c[0], c[1], c[2])
        except Exception:
            line = None
        is_shape = sh.shape_type in (MSO_SHAPE_TYPE.AUTO_SHAPE,
                                     MSO_SHAPE_TYPE.FREEFORM)
        if is_shape:
            rad = 10 if "ROUND" in str(sh.shape_type) or True else 0
            # rounded-ish
            d.rounded_rectangle([l, t, l + w, t + h], radius=min(14, h // 2),
                                fill=fill, outline=line, width=2)
        if not sh.has_text_frame:
            continue
        tf = sh.text_frame
        cy = t + px(tf.margin_top or 0)
        for para in tf.paragraphs:
            txt = "".join(r.text for r in para.runs)
            if not txt:
                sz = 8
                cy += int(sz * 96 / 72)
                continue
            r0 = para.runs[0]
            size = r0.font.size.pt if r0.font.size else 16
            bold = bool(r0.font.bold)
            col = run_color(r0)
            fnt = font(size, bold)
            maxw = w - px(tf.margin_left or 0) - px(tf.margin_right or 0)
            lines = wrap(d, txt, fnt, maxw)
            for ln in lines:
                # alignment
                tw = d.textlength(ln, font=fnt)
                align = str(para.alignment)
                if "CENTER" in align:
                    x = l + (w - tw) / 2
                elif "RIGHT" in align:
                    x = l + w - tw - px(tf.margin_right or 0)
                else:
                    x = l + px(tf.margin_left or 0)
                d.text((x, cy), ln, font=fnt, fill=col)
                cy += int(size * 96 / 72 * 1.18)
            cy += 4
    slides_out.append(img)

cols = 1
rowh = H
out = Image.new("RGB", (W, H * len(slides_out) + 10 * (len(slides_out) - 1)),
                (120, 120, 120))
for i, im in enumerate(slides_out):
    out.paste(im, (0, i * (H + 10)))
out.save(OUT)
print("saved", OUT, "slides", len(slides_out), "size", out.size)
