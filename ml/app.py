"""Единая программа: кликнул 4 края доски -> сразу распознавание.

Запуск:
    QT_QPA_PLATFORM=xcb .venv/bin/python -m ml.app

Сценарий:
    1. Окно показывает камеру. Кликни 4 угла доски по часовой стрелке
       (левый-верхний, правый-верхний, правый-нижний, левый-нижний).
       Убери фигуры (пустая доска) перед кликами — она же станет эталоном.
    2. Программа запоминает пустую доску и переходит в распознавание.
    3. Нажми 's' — зафиксировать текущую расстановку как стартовую.
       Дальше она сама ловит ходы и проверяет их легальность.
    4. 'r' — заново задать 4 угла (если доска/камера сдвинулись).

Управление:
    ЛКМ x4      задать углы (в режиме калибровки)
    r           перекалибровать
    s           зафиксировать стартовую позицию
    t           сбросить стартовую позицию
    1/2/3/4     ориентация доски
    +/-         порог diff
    [ ]         дробь пятна
    q / Esc     выход
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import chess
import cv2
import numpy as np
import torch
from PIL import Image

from .classes import ru_label
from .predict import DEFAULT_MODEL, load_model
from .predict_board import (
    CLASS_TO_SYMBOL,
    HI,
    HI_CELL,
    SIZE,
    board_to_fen,
    cell_mask_and_bbox,
    compare_positions,
    correct_brightness,
    find_matching_legal_move,
    square_name,
    tight_crop,
    warp_frame,
)

HERE = Path(__file__).resolve().parent


def order_corners(pts):
    pts = np.array(pts, dtype=np.float32)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()
    return np.array(
        [
            pts[np.argmin(s)],
            pts[np.argmin(d)],
            pts[np.argmax(s)],
            pts[np.argmax(d)],
        ],
        dtype=np.float32,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Доска: калибровка + распознавание")
    ap.add_argument("--cam", type=int, default=0)
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--frac", type=float, default=0.05)
    ap.add_argument("--diff", type=int, default=45)
    ap.add_argument("--min-conf", type=float, default=0.45)
    ap.add_argument("--stable", type=int, default=3)
    args = ap.parse_args()

    if not args.model.exists():
        raise SystemExit(f"Нет модели {args.model}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, classes, tf = load_model(args.model, device)
    print(f"Модель {args.model} ({len(classes)} классов, {device})")

    cap = cv2.VideoCapture(args.cam)
    if not cap.isOpened():
        raise SystemExit(f"Не открыть камеру {args.cam}")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    win = "app - click 4 corners -> auto  [r]ecal [s]tart [q]uit"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)

    points: list[tuple[int, int]] = []
    corners = None
    empty_hi = None

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and corners is None and len(points) < 4:
            points.append((x, y))

    cv2.setMouseCallback(win, on_mouse)

    diff_thr = args.diff
    frac_thr = args.frac
    orient = 0
    last_t = 0.0
    infer_every = 0.12

    placement = {}
    results = []
    warped_show = np.zeros((SIZE, SIZE, 3), np.uint8)
    draw_scale = SIZE / HI

    start_board = None
    stable_placement = None
    stable_count = 0
    status = "кликни 4 угла доски (пустой, по часовой)"
    status_color = (0, 200, 255)

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        now = time.time()


        if corners is None:
            view = frame.copy()
            for i, (x, y) in enumerate(points):
                cv2.circle(view, (x, y), 6, (0, 255, 0), -1)
                cv2.putText(view, str(i + 1), (x + 8, y - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            if len(points) == 4:
                corners = order_corners(points)

                warped = warp_frame(frame, corners, HI)
                empty_hi = warped.copy()
                status = "калибровка готова. поставь фигуры, жми 's' для старта"
                status_color = (0, 255, 0)
                print("Калибровка готова.")
            cv2.putText(view, status, (20, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)
            cv2.imshow(win, view)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key == ord("r"):
                points.clear()
                corners = None
                empty_hi = None
            continue


        if now - last_t >= infer_every:
            warped = warp_frame(frame, corners, HI)
            warped = correct_brightness(warped, empty_hi)

            occupied = []
            for r in range(8):
                for c in range(8):
                    y1, y2 = r * HI_CELL, (r + 1) * HI_CELL
                    x1, x2 = c * HI_CELL, (c + 1) * HI_CELL
                    cell_img = warped[y1:y2, x1:x2]
                    occ, bbox = cell_mask_and_bbox(
                        cell_img, edge_thr=diff_thr, frac_thr=frac_thr
                    )
                    if not occ:
                        continue
                    crop = tight_crop(cell_img, bbox)
                    sq = square_name(r, c, orient)
                    occupied.append((x1, y1, x2, y2, crop, sq))

            placement = {}
            results = []
            if occupied:
                tensors = []
                for *_, crop, sq in occupied:
                    img = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
                    tensors.append(tf(img))
                batch = torch.stack(tensors).to(device)
                with torch.no_grad():
                    probs = torch.softmax(model(batch), dim=1)
                confs, idxs = probs.max(dim=1)
                for (x1, y1, x2, y2, _, sq), conf, idx in zip(
                    occupied, confs.cpu(), idxs.cpu()
                ):
                    if conf.item() < args.min_conf:
                        label, sym = "не уверен", None
                    else:
                        cls = classes[idx.item()]
                        label = ru_label(cls)
                        sym = CLASS_TO_SYMBOL.get(cls)
                    results.append((x1, y1, x2, y2, label, conf.item()))
                    if sym:
                        placement[sq] = sym

            warped_show = cv2.resize(warped, (SIZE, SIZE))

            if start_board is not None:
                if placement == stable_placement:
                    stable_count += 1
                else:
                    stable_placement = dict(placement)
                    stable_count = 1
                if stable_count == args.stable:
                    official = {}
                    for sq in chess.SQUARES:
                        p = start_board.piece_at(sq)
                        if p:
                            official[chess.square_name(sq)] = p.symbol()
                    changed = compare_positions(official, placement)
                    if changed:
                        move, mism = find_matching_legal_move(
                            start_board, placement, changed
                        )
                        if move is not None and mism <= 1:
                            start_board.push(move)
                            status = f"ход {start_board.peek().san()} — легален"
                            status_color = (0, 255, 0)
                        else:
                            status = (
                                f"НЕЛЕГАЛЬНЫЙ ход: изменение {sorted(changed)}"
                            )
                            status_color = (0, 0, 255)
                            placement = dict(official)
            last_t = now


        view = warped_show.copy()
        for x1, y1, x2, y2, label, conf in results:
            sx1, sy1 = int(x1 * draw_scale), int(y1 * draw_scale)
            sx2, sy2 = int(x2 * draw_scale), int(y2 * draw_scale)
            color = (255, 0, 0) if label != "не уверен" else (0, 165, 255)
            cv2.rectangle(view, (sx1, sy1), (sx2, sy2), color, 2)
            cv2.putText(view, f"{label} {conf * 100:.0f}%",
                        (sx1 + 2, sy1 + 13),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1,
                        cv2.LINE_AA)
        cv2.putText(view, status, (6, 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, status_color, 2, cv2.LINE_AA)
        cv2.putText(view, f"pieces={len(placement)} orient={orient} "
                          f"fen={board_to_fen(placement)}",
                    (6, SIZE - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.32,
                    (200, 200, 200), 1)

        cv2.imshow(win, cv2.resize(view, (760, 760)))
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        elif key == ord("r"):
            points.clear()
            corners = None
            empty_hi = None
            start_board = None
            status = "кликни 4 угла доски (пустой, по часовой)"
            status_color = (0, 200, 255)
        elif key == ord("s"):
            fen = board_to_fen(placement) + " w - - 0 1"
            try:
                start_board = chess.Board(fen)
                stable_placement = dict(placement)
                stable_count = 0
                status = "стартовая позиция зафиксирована"
                status_color = (0, 255, 0)
                print("FEN:", fen)
            except Exception as e:
                status = f"не смог зафиксировать: {e}"
                status_color = (0, 0, 255)
        elif key == ord("t"):
            start_board = None
            status = "стартовая позиция сброшена"
            status_color = (0, 200, 255)
        elif key in (ord("1"), ord("2"), ord("3"), ord("4")):
            orient = key - ord("1")
        elif key in (ord("+"), ord("=")):
            diff_thr = min(120, diff_thr + 3)
        elif key in (ord("-"), ord("_")):
            diff_thr = max(3, diff_thr - 3)
        elif key == ord("]"):
            frac_thr = min(0.5, frac_thr + 0.02)
        elif key == ord("["):
            frac_thr = max(0.005, frac_thr - 0.02)

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
