from __future__ import annotations

import chess
import cv2
import numpy as np

PIECE_LETTER = {
    chess.PAWN: "P", chess.KNIGHT: "N", chess.BISHOP: "B",
    chess.ROOK: "R", chess.QUEEN: "Q", chess.KING: "K",
}


def draw_board(fen: str, size: int, highlight=None, bad=False) -> np.ndarray:
    board = chess.Board(fen)
    img = np.zeros((size, size, 3), np.uint8)
    cell = size // 8
    for r in range(8):
        for c in range(8):
            x0, y0 = c * cell, r * cell
            light = (r + c) % 2 == 0
            img[y0:y0 + cell, x0:x0 + cell] = (225, 225, 215) if light else (110, 150, 110)
    if highlight is not None:
        col = (0, 0, 230) if bad else (0, 190, 0)
        for sq in highlight:
            f = chess.square_file(sq)
            r = 7 - chess.square_rank(sq)
            cv2.rectangle(img, (f * cell, r * cell), ((f + 1) * cell, (r + 1) * cell), col, 4)
    for r in range(8):
        for c in range(8):
            p = board.piece_at(chess.square(c, 7 - r))
            if p is None:
                continue
            cx = c * cell + cell // 2
            cy = r * cell + cell // 2
            white = p.color == chess.WHITE
            fill = (245, 245, 245) if white else (45, 45, 45)
            border = (30, 30, 30) if white else (230, 230, 230)
            txt = (20, 20, 20) if white else (245, 245, 245)
            cv2.circle(img, (cx, cy), int(cell * 0.36), fill, -1, cv2.LINE_AA)
            cv2.circle(img, (cx, cy), int(cell * 0.36), border, 2, cv2.LINE_AA)
            letter = PIECE_LETTER[p.piece_type]
            fs = cell / 55.0
            (tw, th), _ = cv2.getTextSize(letter, cv2.FONT_HERSHEY_SIMPLEX, fs, 2)
            cv2.putText(img, letter, (cx - tw // 2, cy + th // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, fs, txt, 2, cv2.LINE_AA)
    return img
