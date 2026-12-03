"""Съёмка фигур с камеры для датасета.

Запуск:
    .venv/bin/python -m ml.capture
    .venv/bin/python -m ml.capture --cam 0

Управление:
    1..6        выбрать тип фигуры (пешка конь слон ладья ферзь король)
    c           переключить цвет (белый / чёрный)
    пробел      сделать снимок (сохраняется кроп + полный кадр)
    + / -       увеличить / уменьшить рамку
    q / Esc     выход

Снимки складываются в:
    dataset/<цвет>_<тип>/NNN.jpg     — вырезанная рамка (то, что видит модель)
    dataset/_full/<цвет>_<тип>/NNN.jpg — полный кадр (на случай переcъёмки/перекадрирования)
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np

from .classes import RU

CAPTURE_KEYS = {
    ord("1"): "pawn",
    ord("2"): "knight",
    ord("3"): "bishop",
    ord("4"): "rook",
    ord("5"): "queen",
    ord("6"): "king",
}


def _next_index(folder: Path, prefix: str = "") -> int:
    if not folder.exists():
        return 0
    nums = []
    for p in folder.glob("*.jpg"):
        stem = p.stem
        if prefix:
            if stem.startswith(prefix + "_"):
                tail = stem[len(prefix) + 1:]
                if tail.isdigit():
                    nums.append(int(tail))
        elif stem.isdigit():
            nums.append(int(stem))
    return max(nums) + 1 if nums else 0


def _pad_square(img):
    """Дополняет кроп до квадрата, повторяя крайние пиксели."""
    h, w = img.shape[:2]
    if h == w:
        return img
    side = max(h, w)
    top = (side - h) // 2
    bottom = side - h - top
    left = (side - w) // 2
    right = side - w - left
    return cv2.copyMakeBorder(
        img, top, bottom, left, right, cv2.BORDER_REPLICATE
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Съёмка фигур для датасета")
    ap.add_argument("--cam", type=int, default=0)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "dataset",
    )
    ap.add_argument(
        "--tag",
        default="",
        help="метка фона/сессии, попадёт в имя файла: <tag>_000.jpg",
    )
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.cam)
    if not cap.isOpened():
        raise SystemExit(f"Не удалось открыть камеру {args.cam}")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)


    piece_type = "knight"
    color = "white"
    roi_scale = 0.70
    shot_flash_until = 0.0
    saved = 0

    win = "capture - [1-6] piece  [c] color  [space] shoot  [q] quit"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Кадр не получен, выхожу")
            break

        h, w = frame.shape[:2]
        roi_h = int(h * roi_scale)
        roi_w = int(roi_h * 0.62)
        cx, cy = w // 2, h // 2
        x1, x2 = cx - roi_w // 2, cx + roi_w // 2
        y1, y2 = cy - roi_h // 2, cy + roi_h // 2

        cls = f"{color}_{piece_type}"
        view = frame.copy()
        cv2.rectangle(view, (x1, y1), (x2, y2), (0, 220, 0), 2)


        mask = view.copy()
        mask[:] = (view * 0.35).astype(view.dtype)
        mask[y1:y2, x1:x2] = view[y1:y2, x1:x2]
        view = mask


        folder = args.out / cls
        n = _next_index(folder, args.tag)

        cv2.putText(
            view,
            f"{RU[color]} {RU[piece_type]}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            view,
            f"class: {cls}   in folder: {n}",
            (20, 78),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            view,
            "[1-6]piece [c]color [space]shoot [+/-]size [q]quit",
            (20, h - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (220, 220, 220),
            1,
            cv2.LINE_AA,
        )

        if time.time() < shot_flash_until:
            cv2.rectangle(view, (0, 0), (w - 1, h - 1), (0, 255, 255), 12)

        cv2.imshow(win, view)
        key = cv2.waitKey(1) & 0xFF

        if key in (ord("q"), 27):
            break
        elif key in CAPTURE_KEYS:
            piece_type = CAPTURE_KEYS[key]
        elif key == ord("c"):
            color = "black" if color == "white" else "white"
        elif key in (ord("+"), ord("=")):
            roi_scale = min(0.95, roi_scale + 0.05)
        elif key in (ord("-"), ord("_")):
            roi_scale = max(0.30, roi_scale - 0.05)
        elif key == ord(" "):
            crop = frame[y1:y2, x1:x2].copy()
            if crop.size == 0:
                continue
            folder.mkdir(parents=True, exist_ok=True)
            full_dir = args.out / "_full" / cls
            full_dir.mkdir(parents=True, exist_ok=True)

            idx = _next_index(folder, args.tag)
            while (folder / f"{args.tag + '_' if args.tag else ''}{idx:03d}.jpg").exists():
                idx += 1
            name = f"{args.tag + '_' if args.tag else ''}{idx:03d}.jpg"
            cv2.imwrite(str(folder / name), _pad_square(crop))
            cv2.imwrite(str(full_dir / name), frame)

            saved += 1
            shot_flash_until = time.time() + 0.15
            print(f"  saved {cls}/{name}  (всего за сессию: {saved})")

    cap.release()
    cv2.destroyAllWindows()
    print(f"\nГотово. Снимков за сессию: {saved}. Датасет: {args.out}")


if __name__ == "__main__":
    main()
