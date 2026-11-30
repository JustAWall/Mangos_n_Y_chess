"""
Часть проверки легальности хода по двум позициям: до, и после.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import chess

class Verdict:
    status: str
    message: str
    san: str | None = None
    move: chess.Move | None = None
    candidates: list[str] = field(default_factory=list)

def parse_observation(text: str) -> chess.Board:
    """Принимает полный FEN или расстановку"""
    text = text.strip()
    if len(text.split()) == 1:
        text = f"{text} w - - 0 1"
    return chess.Board(text)


def _diff(a: chess.Board, b: chess.Board) -> list[str]:
    out = []
    for sq in chess.SQUARES:
        pa, pb = a.piece_at(sq), b.piece_at(sq)
        sa = pa.symbol() if pa else "."
        sb = pb.symbol() if pb else "."
        if sa != sb:
            out.append(f"{chess.square_name(sq)}: {sa}->{sb}")
    return out