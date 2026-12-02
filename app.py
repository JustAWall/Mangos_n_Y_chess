"""Шахматный судья по реальной доске.

Точка входа. Собирает вместе:
  chess_rules.Referee       - проверка легальности хода
  board_vision.BoardVision  - камера/фото -> расстановка
Команды:
  python app.py selftest
  python app.py calibrate  - кликнуть 4 угла + снять пустую доску
  python app.py calibrate --empty - только переснять пустую доску
  python app.py play  [--fen FEN] [--camera 0]
  python app.py check --image photo.jpg [--fen FEN]
В игре: Enter - проверить ход, u - отменить ход, r - сброс, q - выход.
"""
from __future__ import annotations
import argparse
import subprocess
import sys
from pathlib import Path
import chess

from board_vision import BoardVision
from chess_rules import Referee