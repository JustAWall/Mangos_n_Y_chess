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
import cv2

from board_vision import BoardVision
from chess_rules import Referee

# утилиты

def open_camera(index: int):
    """Открыть камеру; бросить RuntimeError, если она недоступна."""

    cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        raise RuntimeError(
            f"Не удалось открыть камеру {index}. "
            "Проверьте подключение и что индекс не занят другой программой."
        )
    return cap


def grab_frame(cap):
    """Снять один кадр; бросить RuntimeError, если камера не отдала кадр."""
    ok, frame = cap.read()
    if not ok or frame is None:
        raise RuntimeError("Камера не отдала кадр. Попробуйте ещё раз.")
    return frame


def report_unknowns(vision: BoardVision, grid) -> bool:
    """Проверить, что все клетки распознаны.

    Возвращает True, если доска распознана полностью.
    Если есть '?' — печатает список клеток и возвращает False:
    проверку нужно отменить, ручного ввода фигур здесь нет.
    """
    cells = vision.unknowns(grid)
    if not cells:
        return True

    shown = ", ".join(cells[:12]) + (" ..." if len(cells) > 12 else "")
    print(f"❔ Не удалось распознать {len(cells)} клетки: {shown}")
    print("   Проверка отменена. Поправьте свет, метки ArUco или калибровку")
    print("   и повторите снимок.")
    return False