"""Распознавание фигур на доске + проверка легальности ходов.

Требует калибровки (камера/доска неподвижны):
    QT_QPA_PLATFORM=xcb .venv/bin/python -m ml.calibrate

Логика:
    - кадр выпрямляется в вид сверху по 4 углам из калибровки;
    - каждая клетка сравнивается с эталоном пустой доски -> занятость;
    - внутри занятой клетки берётся плотный кроп по пятну отличий (как в
      датасете) и распознаётся классификатором;
    - из распознанных клеток собирается позиция (FEN);
    - нажатием 's' текущая позиция фиксируется как стартовая;
    - дальше программа следит за ходами и проверяет их легальность по
      правилам (python-chess), объясняя причину, если ход нелегален.

Управление:
    s           зафиксировать текущую позицию как стартовую
    t           сбросить стартовую позицию (просто следить за доской)
    1/2/3/4     ориентация доски (поворот отображения)
    +/-         порог разницы с эталоном (diff)
    [ ]         доля пятна (frac)
    q / Esc     выход
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import chess
import cv2
import numpy as np
import torch
from PIL import Image

from .classes import ru_label
from .predict import DEFAULT_MODEL, load_model

HERE = Path(__file__).resolve().parent
CALIB_DIR = HERE / "calibration"

SIZE = 640
HI = 1024
HI_CELL = HI // 8


CLASS_TO_SYMBOL = {
    "white_pawn": "P", "white_knight": "N", "white_bishop": "B",
    "white_rook": "R", "white_queen": "Q", "white_king": "K",
    "black_pawn": "p", "black_knight": "n", "black_bishop": "b",
    "black_rook": "r", "black_queen": "q", "black_king": "k",
}


def load_calibration():
    cj = CALIB_DIR / "corners.json"
    ep = CALIB_DIR / "empty.png"
    if not cj.exists() or not ep.exists():
        raise SystemExit(
            "Нет калибровки. Сначала: QT_QPA_PLATFORM=xcb "
            ".venv/bin/python -m ml.calibrate"
        )
    data = json.loads(cj.read_text(encoding="utf-8"))
    corners = np.array(data["corners"], dtype=np.float32)
    empty = cv2.imread(str(ep))
    return corners, empty


def correct_brightness(warped, empty):
    """Компенсирует изменение экспозиции: выравниваем среднее и контраст."""
    out = warped.astype(np.float32)
    e = empty.astype(np.float32)
    for ch in range(3):
        mu_w, sd_w = out[..., ch].mean(), out[..., ch].std() + 1e-6
        mu_e, sd_e = e[..., ch].mean(), e[..., ch].std() + 1e-6
        out[..., ch] = (out[..., ch] - mu_w) * (sd_e / sd_w) + mu_e
    return np.clip(out, 0, 255).astype(np.uint8)


def warp_frame(frame, corners, size):
    dst = np.array(
        [[0, 0], [size - 1, 0], [size - 1, size - 1], [0, size - 1]],
        dtype=np.float32,
    )
    M = cv2.getPerspectiveTransform(corners.astype(np.float32), dst)
    return cv2.warpPerspective(frame, M, (size, size))


def cell_mask_and_bbox(cell_bgr, emp_bgr=None, edge_thr=45, frac_thr=0.06,
                       border=0.10):
    """Занята ли клетка — по плотности краёв (не зависит от яркости).

    Пустая клетка плоская -> мало краёв. Фигура -> много краёв.
    Возвращает (занята?, bbox пятна в координатах клетки).
    """
    gray = cv2.cvtColor(cell_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    mask = (mag > edge_thr).astype(np.uint8)

    ch, cw = gray.shape[:2]
    bx, by = int(cw * border), int(ch * border)

    mask[:by, :] = 0
    mask[-by:, :] = 0
    mask[:, :bx] = 0
    mask[:, -bx:] = 0

    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=2)

    if int(mask.sum()) == 0:
        return False, None
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    if n <= 1:
        return False, None
    areas = stats[1:, cv2.CC_STAT_AREA]
    idx = 1 + int(np.argmax(areas))
    frac = int(areas.max()) / float(mask.size)
    if frac < frac_thr:
        return False, None
    x = int(stats[idx, cv2.CC_STAT_LEFT])
    y = int(stats[idx, cv2.CC_STAT_TOP])
    w = int(stats[idx, cv2.CC_STAT_WIDTH])
    h = int(stats[idx, cv2.CC_STAT_HEIGHT])
    return True, (x, y, w, h)


def tight_crop(cell_img, bbox, pad_ratio=0.15):
    """Кроп по контуру фигуры с полями (как обучающие кадры)."""
    x, y, w, h = bbox
    ch, cw = cell_img.shape[:2]
    px = int(w * pad_ratio) + 2
    py = int(h * pad_ratio) + 2
    x1 = max(0, x - px)
    y1 = max(0, y - py)
    x2 = min(cw, x + w + px)
    y2 = min(ch, y + h + py)
    crop = cell_img[y1:y2, x1:x2]
    return crop if crop.size else cell_img


def square_name(row, col, orient):
    """(row, col) в выпрямленном изображении -> имя клетки.

    orient: 0 = top-left это a8 (обычный вид за белых),
            1 = поворот 180, 2 = отражение по горизонтали, 3 = по вертикали.
    """
    r, c = row, col
    if orient == 1:
        r, c = 7 - r, 7 - c
    elif orient == 2:
        c = 7 - c
    elif orient == 3:
        r = 7 - r
    file_idx = c
    rank = 8 - r
    return chr(ord("a") + file_idx) + str(rank)


def board_to_fen(placement):
    """placement: dict square_name -> piece_symbol. Собирает FEN (без хода)."""
    rows = []
    for rank in range(8, 0, -1):
        empty = 0
        row = ""
        for f in range(8):
            sq = chr(ord("a") + f) + str(rank)
            p = placement.get(sq)
            if p:
                if empty:
                    row += str(empty)
                    empty = 0
                row += p
            else:
                empty += 1
        if empty:
            row += str(empty)
        rows.append(row)
    return "/".join(rows)


def compare_positions(a, b):
    """Возвращает список квадратов, где позиции отличаются."""
    squares = set(a) | set(b)
    return {s for s in squares if a.get(s) != b.get(s)}


def find_matching_legal_move(board, new_placement, changed):
    """Ищет легальный ход, который приводит к new_placement.

    Сравнение терпимо к мелкому шуму распознавания вне изменившихся клеток.
    """
    best = None
    best_mismatch = 999
    for move in board.legal_moves:
        board.push(move)
        trial = {}
        for sq in chess.SQUARES:
            p = board.piece_at(sq)
            if p:
                trial[chess.square_name(sq)] = p.symbol()
        board.pop()

        mism = sum(
            1 for s in set(trial) | set(new_placement)
            if trial.get(s) != new_placement.get(s)
        )

        if move.from_square != move.to_square:
            fr = chess.square_name(move.from_square)
            to = chess.square_name(move.to_square)
            if fr not in changed and to not in changed:
                continue
        if mism < best_mismatch:
            best_mismatch = mism
            best = move
    return best, best_mismatch


def main() -> None:
    ap = argparse.ArgumentParser(description="Доска: распознавание и ходы")
    ap.add_argument("--cam", type=int, default=0)
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--frac", type=float, default=0.05)
    ap.add_argument("--diff", type=int, default=45)
    ap.add_argument("--min-conf", type=float, default=0.45)
    ap.add_argument("--stable", type=int, default=3,
                    help="сколько подряд одинаковых кадров нужно для хода")
    args = ap.parse_args()

    if not args.model.exists():
        raise SystemExit(f"Нет модели {args.model}")

    corners, empty = load_calibration()
    empty_hi = cv2.resize(empty, (HI, HI), interpolation=cv2.INTER_LINEAR)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, classes, tf = load_model(args.model, device)
    print(f"Модель {args.model} ({len(classes)} классов, {device})")

    cap = cv2.VideoCapture(args.cam)
    if not cap.isOpened():
        raise SystemExit(f"Не открыть камеру {args.cam}")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    win = "board - [s]tart [1-4]orient [+/-]diff [q]uit"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)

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
    status = "поставь фигуры и нажми 's'"
    status_color = (0, 200, 255)

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        now = time.time()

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
                        label = "не уверен"
                        sym = None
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
                                f"НЕЛЕГАЛЬНЫЙ ход: изменение {sorted(changed)} "
                                "не соответствует правилам"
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


        for i in range(8):
            f = chr(ord("a") + i)
            cv2.putText(view, f, (int((i + 0.5) * SIZE / 8) - 4, SIZE - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
        cv2.putText(view, status, (6, 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, status_color, 2, cv2.LINE_AA)
        cv2.putText(view, f"pieces={len(placement)} orient={orient} "
                          f"fen={board_to_fen(placement)}",
                    (6, SIZE - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.32, (200, 200, 200), 1)

        cv2.imshow(win, cv2.resize(view, (760, 760)))
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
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
