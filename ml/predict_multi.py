"""Распознавание НЕСКОЛЬКИХ фигур на доске (до 16) в реальном времени.

Подход: детекция объектов классическим CV (без эталона пустой доски —
фигуры могут стоять постоянно), затем каждый найденный объект
классифицируется нашей моделью.

Запуск:
    .venv/bin/python -m ml.predict_multi
    .venv/bin/python -m ml.predict_multi --cam 0 --max 16

Управление:
    + / -       порог чувствительности детекции
    [ / ]       минимальная площадь объекта
    q / Esc     выход

Ограничения: фон должен быть контрастнее фигур (доска подходит),
объекты не должны касаться друг друга. Это прототип; настоящий
детектор (YOLO) потребует разметки рамок.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from .classes import ru_label
from .predict import DEFAULT_MODEL, load_model


def _find_boxes(frame_bgr, min_area_ratio, thresh):
    """Находит кандидатов-фигуры по контурам, отдельно светлые и тёмные.

    Фигуры примерно вертикальные: выше, чем шире. Это отсекает клетчатый
    фон и прочие квадратные паттерны.
    """
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    h, w = gray.shape[:2]
    frame_area = h * w

    boxes = []
    masks = []

    _, light = cv2.threshold(gray, thresh, 255, cv2.THRESH_BINARY)
    _, dark = cv2.threshold(gray, thresh, 255, cv2.THRESH_BINARY_INV)
    masks.append(light)
    masks.append(dark)

    block = max(31, (min(h, w) // 12) * 2 + 1)
    ad_light = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, block, -8,
    )
    ad_dark = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, block, -8,
    )
    masks.append(ad_light)
    masks.append(ad_dark)

    for mask in masks:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=3)
        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        for c in contours:
            x, y, bw, bh = cv2.boundingRect(c)
            area = bw * bh
            if area < min_area_ratio * frame_area:
                continue
            if area > 0.12 * frame_area:
                continue
            ar = bw / max(1, bh)

            if ar > 0.95 or ar < 0.25:
                continue

            cnt_area = cv2.contourArea(c)
            if area > 0 and cnt_area / area < 0.35:
                continue

            if bh < 0.08 * h:
                continue
            boxes.append((x, y, bw, bh))
    return boxes


def _merge_boxes(boxes, overlap_thr=0.2):
    """Объединяет сильно пересекающиеся рамки."""
    boxes = list(boxes)
    merged = True
    while merged:
        merged = False
        out = []
        while boxes:
            a = boxes.pop()
            ax1, ay1, aw, ah = a
            ax2, ay2 = ax1 + aw, ay1 + ah
            for i, b in enumerate(boxes):
                bx1, by1, bw, bh = b
                bx2, by2 = bx1 + bw, by1 + bh
                ix1, iy1 = max(ax1, bx1), max(ay1, by1)
                ix2, iy2 = min(ax2, bx2), min(ay2, by2)
                inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
                small = min((ax2 - ax1) * (ay2 - ay1), (bx2 - bx1) * (by2 - by1))
                if small > 0 and inter / small > overlap_thr:
                    nx1, ny1 = min(ax1, bx1), min(ay1, by1)
                    nx2, ny2 = max(ax2, bx2), max(ay2, by2)
                    a = (nx1, ny1, nx2 - nx1, ny2 - ny1)
                    ax1, ay1, aw, ah = a
                    ax2, ay2 = ax1 + aw, ay1 + ah
                    boxes.pop(i)
                    merged = True
                    break
            out.append(a)
        boxes = out
    return boxes


def _pad_box(box, w, h, pad=0.08):
    x, y, bw, bh = box
    px, py = int(bw * pad), int(bh * pad)
    x1 = max(0, x - px)
    y1 = max(0, y - py)
    x2 = min(w, x + bw + px)
    y2 = min(h, y + bh + py)
    return x1, y1, x2, y2


def main() -> None:
    ap = argparse.ArgumentParser(description="Распознавание нескольких фигур")
    ap.add_argument("--cam", type=int, default=0)
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--max", type=int, default=16, help="максимум фигур")
    ap.add_argument("--min-area", type=float, default=0.004,
                    help="мин. площадь объекта (доля кадра)")
    ap.add_argument("--thresh", type=int, default=110,
                    help="порог бинаризации (80-160)")
    ap.add_argument("--min-conf", type=float, default=0.5)
    args = ap.parse_args()

    if not args.model.exists():
        raise SystemExit(f"Нет модели {args.model}. Сначала -m ml.train")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, classes, tf = load_model(args.model, device)
    print(f"Модель: {args.model} ({len(classes)} классов, {device})")

    cap = cv2.VideoCapture(args.cam)
    if not cap.isOpened():
        raise SystemExit(f"Не открыть камеру {args.cam}")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    cv2.namedWindow("multi - [+/-]thresh [ [ ] ]minarea [q]uit", cv2.WINDOW_NORMAL)

    min_area = args.min_area
    thresh = args.thresh
    last_t = 0.0
    infer_every = 0.08
    results = []

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        now = time.time()

        if now - last_t >= infer_every:
            boxes = _find_boxes(frame, min_area, thresh)
            boxes = _merge_boxes(boxes)

            boxes.sort(key=lambda b: b[2] * b[3], reverse=True)
            boxes = boxes[: args.max]

            results = []
            if boxes:
                crops = []
                coords = []
                for b in boxes:
                    x1, y1, x2, y2 = _pad_box(b, w, h)
                    if x2 - x1 < 5 or y2 - y1 < 5:
                        continue
                    crop = frame[y1:y2, x1:x2]
                    img = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
                    crops.append(tf(img))
                    coords.append((x1, y1, x2, y2))
                if crops:
                    batch = torch.stack(crops).to(device)
                    with torch.no_grad():
                        probs = torch.softmax(model(batch), dim=1)
                    confs, idxs = probs.max(dim=1)
                    for (x1, y1, x2, y2), conf, idx in zip(
                        coords, confs.cpu(), idxs.cpu()
                    ):
                        if conf.item() < args.min_conf:
                            results.append(
                                (x1, y1, x2, y2, "не уверен", conf.item())
                            )
                        else:
                            results.append(
                                (x1, y1, x2, y2, ru_label(classes[idx.item()]),
                                 conf.item())
                            )
            last_t = now

        view = frame.copy()
        for x1, y1, x2, y2, label, conf in results:
            color = (0, 255, 0) if label != "не уверен" else (0, 165, 255)
            cv2.rectangle(view, (x1, y1), (x2, y2), color, 2)
            text = f"{label} {conf * 100:.0f}%"
            (tw, th), _ = cv2.getTextSize(
                text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
            )
            ty = max(0, y1 - th - 6)
            cv2.rectangle(view, (x1, ty), (x1 + tw + 6, y1), color, -1)
            cv2.putText(view, text, (x1 + 3, y1 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2, cv2.LINE_AA)

        cv2.putText(
            view, f"pieces: {len(results)}/{args.max}  "
                  f"thresh={thresh}  minArea={min_area:.3f}",
            (20, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2,
            cv2.LINE_AA,
        )
        cv2.putText(
            view, "[+/-]thresh  [[ ]]minarea  [q]uit", (20, h - 20),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (220, 220, 220), 1, cv2.LINE_AA,
        )
        cv2.imshow("multi - [+/-]thresh [ [ ] ]minarea [q]uit", view)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        elif key in (ord("+"), ord("=")):
            thresh = min(200, thresh + 5)
        elif key in (ord("-"), ord("_")):
            thresh = max(40, thresh - 5)
        elif key == ord("]"):
            min_area = min(0.1, min_area + 0.002)
        elif key == ord("["):
            min_area = max(0.0005, min_area - 0.002)

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
