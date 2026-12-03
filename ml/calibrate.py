"""Калибровка доски: 4 угла + эталон пустой доски.

Запуск:
    QT_QPA_PLATFORM=xcb .venv/bin/python -m ml.calibrate

Порядок работы:
    1. Поставь камеру над доской и НЕ двигай её дальше.
    2. Кликни 4 угла доски по часовой стрелке:
       левый-верхний, правый-верхний, правый-нижний, левый-нижний.
    3. Убери все фигуры с доски и нажми 'e' — сохранится эталон пустой доски.
    4. 'r' — сбросить углы, 'q' — выход.

Сохраняется в ml/calibration/: corners.json + empty.png
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "calibration"
WARP = 640


def order_corners(pts):
    """Приводит 4 точки к порядку: TL, TR, BR, BL."""
    pts = np.array(pts, dtype=np.float32)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()
    tl = pts[np.argmin(s)]
    br = pts[np.argmax(s)]
    tr = pts[np.argmin(d)]
    bl = pts[np.argmax(d)]
    return np.array([tl, tr, br, bl], dtype=np.float32)


def warp_frame(frame, corners):
    dst = np.array(
        [[0, 0], [WARP - 1, 0], [WARP - 1, WARP - 1], [0, WARP - 1]],
        dtype=np.float32,
    )
    M = cv2.getPerspectiveTransform(corners.astype(np.float32), dst)
    return cv2.warpPerspective(frame, M, (WARP, WARP))


def main() -> None:
    ap = argparse.ArgumentParser(description="Калибровка доски")
    ap.add_argument("--cam", type=int, default=0)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(args.cam)
    if not cap.isOpened():
        raise SystemExit(f"Не открыть камеру {args.cam}")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    win = "calibrate: 4 corners (clockwise)  [r]eset  [e]mpty  [q]uit"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    points: list[tuple[int, int]] = []
    cur = {"frame": None}

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
            points.append((x, y))

    cv2.setMouseCallback(win, on_mouse)

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        cur["frame"] = frame
        view = frame.copy()

        for i, (x, y) in enumerate(points):
            cv2.circle(view, (x, y), 6, (0, 255, 0), -1)
            cv2.putText(view, str(i + 1), (x + 8, y - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        if len(points) == 4:
            corners = order_corners(points)
            for i in range(4):
                cv2.line(view, tuple(corners[i].astype(int)),
                         tuple(corners[(i + 1) % 4].astype(int)),
                         (255, 0, 0), 2)
            warped = warp_frame(frame, corners)
            small = cv2.resize(warped, (300, 300))
            view[0:300, view.shape[1] - 300:view.shape[1]] = small
            cv2.putText(view, "put empty board, press e",
                        (view.shape[1] - 300, 320),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

        cv2.putText(view, f"corners: {len(points)}/4  [r]eset [e]mpty [q]uit",
                    (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (255, 255, 255), 2)
        cv2.imshow(win, view)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        elif key == ord("r"):
            points.clear()
        elif key == ord("e") and len(points) == 4:
            corners = order_corners(points)
            warped = warp_frame(cur["frame"], corners)
            cv2.imwrite(str(OUT_DIR / "empty.png"), warped)
            data = {
                "corners": corners.tolist(),
                "warp": WARP,
                "resolution": [args.width, args.height],
            }
            (OUT_DIR / "corners.json").write_text(
                json.dumps(data, indent=2), encoding="utf-8"
            )
            print(f"Сохранено: {OUT_DIR/'empty.png'} и {OUT_DIR/'corners.json'}")
            print("Готово. Теперь можно запускать -m ml.predict_board")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
