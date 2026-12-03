"""Детектор фигуры, устойчивый к текстуре стола и руке.

Идея: фон стола — это медианная яркость кадра. Фигура (белая или чёрная)
сильно отличается от медианы. Древесные волокна дают слабый контраст и
отсекаются порогом. Рука обычно входит из края кадра — отбрасываем объекты,
прилипшие к границе. Выбираем самый «фигуро-подобный» объект:
вертикальный, компактный, не у края.
"""
from __future__ import annotations

import cv2
import numpy as np


def find_piece_box(frame_bgr, min_area_ratio=0.004, thresh=110):
    """Возвращает (x, y, w, h) главной фигуры или None.

    thresh оставлен для совместимости, но фактически используется
    адаптивный порог контраста относительно медианы фона.
    """
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (7, 7), 0)
    h, w = gray.shape[:2]
    frame_area = h * w


    median = float(np.median(gray))
    diff = np.abs(gray.astype(np.int16) - median).astype(np.uint8)

    diff_thr = max(35, int(np.percentile(diff, 85)))
    mask = (diff > diff_thr).astype(np.uint8) * 255

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=3)

    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    best = None
    best_score = -1.0
    border = 0.06

    for c in contours:
        x, y, bw, bh = cv2.boundingRect(c)
        area = bw * bh
        if area < min_area_ratio * frame_area:
            continue
        if area > 0.15 * frame_area:
            continue


        touches = 0
        if x <= w * border:
            touches += 1
        if y <= h * border:
            touches += 1
        if x + bw >= w * (1 - border):
            touches += 1
        if y + bh >= h * (1 - border):
            touches += 1
        if touches >= 2:
            continue


        ar = bw / max(1, bh)
        if ar > 0.9:
            continue


        cnt_area = cv2.contourArea(c)
        solidity = cnt_area / max(1.0, float(area))
        if solidity < 0.4:
            continue


        height_score = bh / h
        cx = (x + bw / 2) / w
        cy = (y + bh / 2) / h
        center_dist = ((cx - 0.5) ** 2 + (cy - 0.5) ** 2) ** 0.5
        center_score = max(0.0, 1.0 - center_dist / 0.5)
        score = (
            height_score * solidity * center_score
            * (1.0 / (1.0 + abs(ar - 0.55)))
        )
        if score > best_score:
            best_score = score
            best = (x, y, bw, bh)

    return best


def feedback(box, w, h):
    """Подсказка пользователю, если объект найден/не найден."""
    return box is not None
