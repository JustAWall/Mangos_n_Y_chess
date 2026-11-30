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