"""Шахматный судья по реальной доске.

Точка входа. Собирает вместе:
  chess_rules.Referee       - проверка легальности хода
  board_vision.BoardVision  - камера/фото -> расстановка (CNN, точный режим)
  LIVE_OCC                  - живой рефeree по занятости клеток (окно)

Команды:
  python app.py selftest
  python app.py calibrate  - кликнуть 4 угла + снять пустую доску
  python app.py calibrate --empty - только переснять пустую доску
  python app.py play  [--camera 0]        - ЖИВОЙ режим (окно, как в демо)
  python app.py play --cnn [--fen FEN]    - старый консольный режим (CNN)
  python app.py check --image photo.jpg [--fen FEN]

Живой режим: ПРОБЕЛ — снимок (первый = базовая позиция), U — отмена,
R — сброс, Q/ESC — выход.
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
    Если есть ? — печатает список клеток и возвращает False:
    проверку нужно отменить, ручного ввода фигур здесь нет.
    """
    cells = vision.unknowns(grid)
    if not cells:
        return True

    shown = ", ".join(cells[:12]) + (" ..." if len(cells) > 12 else "")
    print(f"? Не удалось распознать {len(cells)} клетки: {shown}")
    print("   Проверка отменена. Поправьте свет, метки ArUco или калибровку")
    print("   и повторите снимок.")
    return False

# команды

def cmd_selftest(args) -> int:
    """Прогнать тест шахматной логики"""
    path = Path(__file__).with_name("chess_rules.py")
    if not path.exists():
        print(f"Файл не найден: {path}")
        return 1
    return subprocess.call([sys.executable, str(path)])


def cmd_calibrate(args) -> int:
    """Калибровка: 4 угла доски."""
    cap = open_camera(args.camera)
    vision = BoardVision(args.calib, args.ref)
    try:
        if not args.empty:
            frame = grab_frame(cap)
            points = BoardVision.click_corners(frame)
            if len(points) != 4:
                print("Калибровка отменена: нужно отметить ровно 4 угла.")
                return 1
            vision.save_calibration(points)
            print(f"Углы доски сохранены в {args.calib}")

        print("Уберите все фигуры с доски и нажмите Enter...")
        input()
        warped = vision.warp(grab_frame(cap))
        vision.save_empty_reference(warped)
        print(f"Эталон пустой доски сохранён в {args.ref}")
        return 0
    finally:
        cap.release()

def cmd_play(args) -> int:
    """Живой режим по умолчанию — окно OCC (камера + доска + статус).

    `--cnn` сохраняет старый консольный путь через нейросеть (BoardVision)."""
    if not getattr(args, "cnn", False):
        import LIVE_OCC
        return LIVE_OCC.run_live(args.camera, seed=args.seed or "",
                                 window=not getattr(args, "no_window", False))
    # --- старый CNN-путь (консоль): снимок -> FEN -> Referee ---
    cap = open_camera(args.camera)
    vision = BoardVision(args.calib, args.ref)
    referee = Referee(args.fen)

    print("Команды: Enter — проверить ход, u — отменить ход,")
    print("         r — сброс партии, q — выход.")
    try:
        while True:
            try:
                cmd = input("> ").strip().lower()
            except EOFError:
                return 0

            if cmd in ("q", "quit", "exit"):
                return 0

            if cmd in ("r", "reset"):
                referee.reset()
                print("Партия сброшена в начальную позицию.")
                continue

            if cmd in ("u", "undo"):
                print("Ход отменён." if referee.undo() else "Отменять нечего.")
                continue

            if cmd not in ("", "p", "check"):
                print("Неизвестная команда. Enter — проверка, u, r, q.")
                continue

            try:
                grid = vision.read_grid(grab_frame(cap))
            except RuntimeError as exc:
                print(f"{exc}")
                continue

            if not report_unknowns(vision, grid):
                continue

            verdict = referee.observe(BoardVision.grid_to_fen(grid))
            print(verdict.message)
            if verdict.san:
                print(f"   ход: {verdict.san}")
    except KeyboardInterrupt:
        print()
        return 0
    finally:
        cap.release()


def cmd_check(args) -> int:
    """Разовая проверка позиции по сохранённому фото."""

    img = cv2.imread(args.image)
    if img is None:
        print(f"Не удалось прочитать изображение: {args.image}")
        return 1

    vision = BoardVision(args.calib, args.ref)
    grid = vision.read_grid(img)

    print("Распознанная доска:")
    for row in grid:
        print("  " + " ".join(row))

    if not report_unknowns(vision, grid):
        return 2

    referee = Referee(args.fen)
    verdict = referee.observe(BoardVision.grid_to_fen(grid))
    print(verdict.message)
    return 0 if verdict.status == "legal" else 3

# нейрочасть
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="app.py",
        description="Шахматный судья по реальной доске",
    )
    sub = p.add_subparsers(dest="command")

    def add_common(sp):
        sp.add_argument("--calib", default="calibration/corners.json",
                        help="файл с 4 углами доски (по умолчанию "
                             "calibration/corners.json)")
        sp.add_argument("--ref", default="calibration/empty.png",
                        help="эталон пустой доски (по умолчанию "
                             "calibration/empty.png)")
        sp.add_argument("--fen", default=chess.STARTING_FEN,
                        help="стартовая позиция в FEN")
        sp.add_argument("--camera", type=int, default=0,
                        help="индекс камеры (по умолчанию 0)")

    sp = sub.add_parser("selftest", help="проверить логику без камеры")
    sp.set_defaults(func=cmd_selftest)

    sp = sub.add_parser("calibrate", help="калибровка доски")
    sp.add_argument("--empty", action="store_true",
                    help="только переснять пустую доску, углы не менять")
    sp.add_argument("--calib", default="calibration/corners.json")
    sp.add_argument("--ref", default="calibration/empty.png")
    sp.add_argument("--camera", type=int, default=0)
    sp.set_defaults(func=cmd_calibrate)

    sp = sub.add_parser("play", help="живой режим: окно, камера + доска")
    add_common(sp)
    sp.add_argument("--cnn", action="store_true",
                    help="старый консольный режим через нейросеть (FEN)")
    sp.add_argument("--seed", default="",
                    help="стартовые ходы UCI через пробел (живой режим)")
    sp.add_argument("--no-window", action="store_true",
                    help="без окна (для тестов живого режима)")
    sp.set_defaults(func=cmd_play)

    sp = sub.add_parser("check", help="разовая проверка по фото")
    sp.add_argument("--image", required=True, help="путь к фото доски")
    add_common(sp)
    sp.set_defaults(func=cmd_check)

    return p


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "func", None):
        parser.print_help()
        return 2
    return args.func(args)

if __name__ == "__main__":
    raise SystemExit(main())