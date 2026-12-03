"""Классы фигур: 12 штук (цвет + тип).

Порядок фиксирован: он же порядок выходов модели и порядок папок в dataset/.
"""
from __future__ import annotations

PIECES = ["pawn", "knight", "bishop", "rook", "queen", "king"]
COLORS = ["white", "black"]


CLASSES = [f"{c}_{p}" for c in COLORS for p in PIECES]


RU = {
    "pawn": "пешка",
    "knight": "конь",
    "bishop": "слон",
    "rook": "ладья",
    "queen": "ферзь",
    "king": "король",
    "white": "белый",
    "black": "чёрный",
}


def ru_label(class_name: str) -> str:
    color, piece = class_name.split("_", 1)
    return f"{RU[color]} {RU[piece]}"


def class_index(name: str) -> int:
    return CLASSES.index(name)
