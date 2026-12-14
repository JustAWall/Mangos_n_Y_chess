"""BoardVision - камера/фото -> расстановка фигур на доске.

Совместим с интерфейсом, который ожидает app.py:
    vision = BoardVision(calib_path, ref_path)
    points = BoardVision.click_corners(frame)
    vision.save_calibration(points)
    warped = vision.warp(frame)
    vision.save_empty_reference(warped)
    grid = vision.recognize(frame)
    vision.unknowns(grid)

Калибровка: автоматически по шахматному узору (49 внутренних углов),
с запасным вариантом - 4 угла доски вручную.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from ml.classes import ru_label
from ml.predict import DEFAULT_MODEL, load_model
from ml.predict_board import (
    CLASS_TO_SYMBOL,
    HI,
    board_to_fen,
    square_name,
)

HERE = Path(__file__).resolve().parent
DEFAULT_CALIB = HERE / "calibration" / "corners.json"
DEFAULT_REF = HERE / "calibration" / "empty.png"

YOLO_SYMBOL = {
    "wP": "P", "wN": "N", "wB": "B", "wR": "R", "wQ": "Q", "wK": "K",
    "bP": "p", "bN": "n", "bB": "b", "bR": "r", "bQ": "q", "bK": "k",
}
PIECE_NAMES = {
    "P": "pawn", "N": "knight", "B": "bishop",
    "R": "rook", "Q": "queen", "K": "king",
}


def order_corners(points) -> np.ndarray:
    pts = np.array(points, dtype=np.float32)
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


def _order_pts(pts) -> np.ndarray:
    pts = np.array(pts, dtype=np.float32)
    s = pts.sum(axis=1)
    d = pts[:, 0] - pts[:, 1]
    return np.array(
        [pts[np.argmin(s)], pts[np.argmax(d)], pts[np.argmax(s)], pts[np.argmin(d)]],
        dtype=np.float32,
    )


def _quad_checker_score(frame, quad, size: int = 200) -> float:
    dst = np.array(
        [[0, 0], [size - 1, 0], [size - 1, size - 1], [0, size - 1]],
        dtype=np.float32,
    )
    M = cv2.getPerspectiveTransform(_order_pts(quad), dst)
    w = cv2.warpPerspective(frame, M, (size, size))
    g = cv2.cvtColor(w, cv2.COLOR_BGR2GRAY).astype(np.float32)
    cell = size / 8.0
    meds = np.array(
        [
            [
                np.median(
                    g[
                        int((r + 0.3) * cell):int((r + 0.7) * cell),
                        int((c + 0.3) * cell):int((c + 0.7) * cell),
                    ]
                )
                for c in range(8)
            ]
            for r in range(8)
        ]
    )
    parity = np.add.outer(np.arange(8), np.arange(8)) % 2
    return float(abs(meds[parity == 0].mean() - meds[parity == 1].mean()))


def _field_masks(frame):
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    g = cv2.GaussianBlur(g, (5, 5), 0)
    v = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)[:, :, 2]
    yield (v < 70).astype(np.uint8)
    yield cv2.adaptiveThreshold(
        g, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 51, 10
    )
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    h = hsv[:, :, 0].astype(int)
    s = hsv[:, :, 1].astype(int)
    for s_min in (70, 50, 90):
        yield ((h >= 100) & (h <= 135) & (s >= s_min)).astype(np.uint8)


def _quad_from_blob(frame, mask):
    fh, fw = frame.shape[:2]
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    quads = []
    for i in range(1, n):
        x, y, w, hh, area = stats[i]
        if w < 0.25 * fw or hh < 0.25 * fh:
            continue
        if w >= 0.92 * fw and hh >= 0.92 * fh:
            continue
        pts = np.column_stack(np.where(labels == i))[:, ::-1].astype(np.float32)
        hull = cv2.convexHull(pts)
        peri = cv2.arcLength(hull, True)
        for eps in np.arange(0.01, 0.12, 0.01):
            ap = cv2.approxPolyDP(hull, eps * peri, True)
            if len(ap) == 4:
                quads.append(ap.reshape(-1, 2).astype(np.float32))
                break
        quads.append(cv2.boxPoints(cv2.minAreaRect(pts)).astype(np.float32))
        quads.append(
            np.array(
                [[x, y], [x + w, y], [x + w, y + hh], [x, y + hh]],
                dtype=np.float32,
            )
        )
    return quads


def _drop_border_components(frame, mask):
    fh, fw = frame.shape[:2]
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    out = np.zeros_like(mask)
    for i in range(1, n):
        x, y, w, hh, area = stats[i]
        if x <= 2 or y <= 2 or x + w >= fw - 2 or y + hh >= fh - 2:
            continue
        out[labels == i] = 255
    return out


def find_field_quad(frame):
    best_score = -1.0
    best_quad = None
    for mask in _field_masks(frame):
        mask = _drop_border_components(frame, mask)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
        for quad in _quad_from_blob(frame, mask):
            score = _quad_checker_score(frame, quad)
            if score > best_score:
                best_score = score
                best_quad = quad
    if best_quad is None or best_score < 40:
        return None
    return _order_pts(best_quad)


def find_board_homography(frame, size: int):
    scale = 1.0
    work = frame
    max_side = max(frame.shape[:2])
    if max_side > 900:
        scale = 900.0 / max_side
        work = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    quad = find_field_quad(work)
    if quad is None:
        return None
    quad = quad / scale
    dst = np.array(
        [[0, 0], [size - 1, 0], [size - 1, size - 1], [0, size - 1]],
        dtype=np.float32,
    )
    H, _ = cv2.findHomography(_order_pts(quad), dst, 0)
    return H


class BoardVision:
    WARP = HI

    def __init__(
        self,
        calib_path: str | Path = DEFAULT_CALIB,
        ref_path: str | Path = DEFAULT_REF,
        model_path: str | Path = DEFAULT_MODEL,
        edge_thr: int = 45,
        frac_thr: float = 0.05,
        min_conf: float = 0.45,
        diff_thr: int = 35,
        piece_thr: float = 55.0,
        yolo_path: str | Path | None = None,
        yolo_conf: float = 0.30,
    ):
        self.calib_path = Path(calib_path)
        self.ref_path = Path(ref_path)
        self.model_path = Path(model_path)
        self.edge_thr = edge_thr
        self.frac_thr = frac_thr
        self.min_conf = min_conf
        self.diff_thr = diff_thr
        self.piece_thr = piece_thr
        self.yolo_path = Path(yolo_path) if yolo_path else (HERE / "ml" / "chess_yolo.pt")
        self.yolo_conf = yolo_conf
        self._yolo = None
        self._yolo_names = None
        self.corners: np.ndarray | None = None
        self.homography: np.ndarray | None = None
        self._cached_H: np.ndarray | None = None
        self._cached_frame_shape = None
        self.empty: np.ndarray | None = None
        self._model = None
        self._classes = None
        self._tf = None
        self._device = None
        self.load()

    def load(self) -> None:
        if self.calib_path.exists():
            data = json.loads(self.calib_path.read_text(encoding="utf-8"))
            if data.get("homography") is not None:
                self.homography = np.array(data["homography"], dtype=np.float32)
            if data.get("corners") is not None:
                self.corners = np.array(data["corners"], dtype=np.float32)
        if self.ref_path.exists():
            self.empty = cv2.imread(str(self.ref_path))

    def _ensure_model(self) -> None:
        if self._model is not None:
            return
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._model, self._classes, self._tf = load_model(
            self.model_path, self._device
        )

    def _ensure_yolo(self) -> bool:
        if self._yolo is not None:
            return True
        if not self.yolo_path.exists():
            return False
        try:
            from ultralytics import YOLO

            self._yolo = YOLO(str(self.yolo_path))
            self._yolo_names = self._yolo.names
        except Exception:
            self._yolo = None
            return False
        return True

    @staticmethod
    def click_corners(frame) -> list[tuple[int, int]]:
        win = "corners: 4 clicks clockwise  [r]eset  [q]uit"
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        points: list[tuple[int, int]] = []

        def on_mouse(event, x, y, flags, param):
            if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
                points.append((x, y))

        cv2.setMouseCallback(win, on_mouse)
        while True:
            view = frame.copy()
            for i, (x, y) in enumerate(points):
                cv2.circle(view, (x, y), 6, (0, 255, 0), -1)
                cv2.putText(view, str(i + 1), (x + 8, y - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.putText(view, f"corners {len(points)}/4  [r]eset [q]uit",
                        (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        (255, 255, 255), 2)
            cv2.imshow(win, view)
            key = cv2.waitKey(1) & 0xFF
            if len(points) == 4:
                break
            if key in (ord("q"), 27):
                break
            if key == ord("r"):
                points.clear()
        cv2.destroyWindow(win)
        return points

    def save_calibration(self, points=None, homography=None) -> np.ndarray:
        data: dict = {"warp": self.WARP}
        if homography is not None:
            self.homography = np.asarray(homography, dtype=np.float32)
            self.corners = None
            data["homography"] = self.homography.tolist()
        else:
            self.corners = order_corners(points)
            self.homography = None
            data["corners"] = self.corners.tolist()
        self.calib_path.parent.mkdir(parents=True, exist_ok=True)
        self.calib_path.write_text(
            json.dumps(data, indent=2), encoding="utf-8"
        )
        return self.homography if homography is not None else self.corners

    def auto_calibrate(self, frame) -> bool:
        H = find_board_homography(frame, self.WARP)
        if H is None:
            return False
        self.save_calibration(homography=H)
        return True

    def save_empty_reference(self, warped) -> None:
        self.ref_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(self.ref_path), warped)
        self.empty = warped

    def _homography_for(self, frame):
        H = find_board_homography(frame, self.WARP)
        if H is not None:
            self._cached_H = H
            return H
        if self._cached_H is not None:
            return self._cached_H
        if self.homography is not None:
            return self.homography
        if self.corners is not None:
            dst = np.array(
                [[0, 0], [self.WARP - 1, 0],
                 [self.WARP - 1, self.WARP - 1], [0, self.WARP - 1]],
                dtype=np.float32,
            )
            return cv2.getPerspectiveTransform(self.corners.astype(np.float32), dst)
        return None

    def warp(self, frame):
        H = self._homography_for(frame)
        if H is None:
            raise RuntimeError("Не удалось найти доску на кадре")
        return cv2.warpPerspective(frame, H, (self.WARP, self.WARP))

    def _cell_stats(self, warped, frac: float = 0.4):
        g = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY).astype(np.float32)
        cell = self.WARP / 8.0
        meds = np.zeros((8, 8))
        stds = np.zeros((8, 8))
        for r in range(8):
            for c in range(8):
                y0 = int((r + 0.5 - frac / 2) * cell)
                y1 = int((r + 0.5 + frac / 2) * cell)
                x0 = int((c + 0.5 - frac / 2) * cell)
                x1 = int((c + 0.5 + frac / 2) * cell)
                p = g[y0:y1, x0:x1]
                meds[r, c] = np.median(p)
                stds[r, c] = p.std()
        return meds, stds

    def _find_piece_cell(self, warped):
        meds, stds = self._cell_stats(warped)
        parity = np.add.outer(np.arange(8), np.arange(8)) % 2
        light = np.median(meds[parity == 0])
        dark = np.median(meds[parity == 1])
        expected = np.where(parity == 0, light, dark)
        dev = np.abs(meds - expected)
        score = dev + 0.6 * stds
        r, c = divmod(int(np.argmax(score)), 8)
        return r, c, float(score[r, c]), float(dev[r, c])

    def _warp_crop(self, warped, r, c):
        cell = self.WARP / 8.0
        y0 = int(max(0, (r - 2.5) * cell))
        y1 = int(min(self.WARP, (r + 1) * cell))
        x0 = int(max(0, (c - 0.2) * cell))
        x1 = int(min(self.WARP, (c + 1.2) * cell))
        return warped[y0:y1, x0:x1], (x0, y0, x1, y1)

    def _orig_crop(self, frame, homography, r, c):
        cell = self.WARP / 8.0
        r0, r1 = r - 2.5, r + 1
        c0, c1 = c - 0.2, c + 1.2
        pts = np.array(
            [
                [c0 * cell, r0 * cell],
                [c1 * cell, r0 * cell],
                [c1 * cell, r1 * cell],
                [c0 * cell, r1 * cell],
            ],
            np.float32,
        ).reshape(-1, 1, 2)
        inv = np.linalg.inv(homography)
        orig = cv2.perspectiveTransform(pts, inv).reshape(-1, 2)
        x0, y0 = orig.min(axis=0)
        x1, y1 = orig.max(axis=0)
        fh, fw = frame.shape[:2]
        x0 = int(max(0, np.floor(x0)))
        y0 = int(max(0, np.floor(y0)))
        x1 = int(min(fw, np.ceil(x1)))
        y1 = int(min(fh, np.ceil(y1)))
        return frame[y0:y1, x0:x1], (x0, y0, x1, y1)

    def _classify(self, crop):
        img = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        x = self._tf(img).unsqueeze(0).to(self._device)
        with torch.no_grad():
            probs = torch.softmax(self._model(x), dim=1)[0]
        conf, idx = probs.max(0)
        if conf.item() < self.min_conf:
            return "?", "не уверен", conf.item()
        cls = self._classes[idx.item()]
        return CLASS_TO_SYMBOL.get(cls), ru_label(cls), conf.item()

    def _yolo_detect(self, warped):
        res = self._yolo.predict(
            warped, conf=self.yolo_conf, imgsz=640,
            agnostic_nms=True, verbose=False,
        )[0]
        h, w = warped.shape[:2]
        cell_x = w / 8.0
        cell_y = h / 8.0
        best = {}
        for b in res.boxes:
            conf = float(b.conf)
            name = self._yolo_names[int(b.cls)]
            if name == "Hand":
                continue
            x1, y1, x2, y2 = b.xyxy[0].tolist()
            cx = (x1 + x2) / 2.0 / cell_x
            cy = (y1 + y2) / 2.0 / cell_y
            c = min(7, max(0, int(cx)))
            r = min(7, max(0, int(cy)))
            key = (r, c)
            if key not in best or conf > best[key][0]:
                best[key] = (conf, name, (x1, y1, x2, y2))
        return best

    def recognize_warped(self, warped, orient: int = 0, frame=None, homography=None):
        if self._ensure_yolo():
            return self._recognize_warped_yolo(
                warped, orient=orient, frame=frame, homography=homography
            )
        self._ensure_model()
        grid: list[list[str]] = [["."] * 8 for _ in range(8)]
        detections = []
        r, c, score, dev = self._find_piece_cell(warped)
        if score < self.piece_thr:
            return grid, detections
        bbox = None
        if frame is not None and homography is not None:
            crop, obox = self._orig_crop(frame, homography, r, c)
            if crop.size:
                bbox = obox
        if bbox is None:
            crop, bbox = self._warp_crop(warped, r, c)
        if crop.size == 0:
            return grid, detections
        sym, label, conf = self._classify(crop)
        grid[r][c] = sym
        detections.append((bbox[0], bbox[1], bbox[2], bbox[3], label, conf))
        return grid, detections

    def _recognize_warped_yolo(self, warped, orient=0, frame=None, homography=None):
        grid: list[list[str]] = [["."] * 8 for _ in range(8)]
        detections = []
        best = self._yolo_detect(warped)
        inv = np.linalg.inv(homography) if (
            frame is not None and homography is not None
        ) else None
        for (r, c), (conf, name, (x1, y1, x2, y2)) in best.items():
            sym = YOLO_SYMBOL.get(name)
            if sym is None:
                continue
            grid[r][c] = sym
            if inv is not None:
                pts = np.array(
                    [[x1, y1], [x2, y1], [x2, y2], [x1, y2]], np.float32
                ).reshape(-1, 1, 2)
                orig = cv2.perspectiveTransform(pts, inv).reshape(-1, 2)
                fh, fw = frame.shape[:2]
                ox0 = int(max(0, np.floor(orig[:, 0].min())))
                oy0 = int(max(0, np.floor(orig[:, 1].min())))
                ox1 = int(min(fw, np.ceil(orig[:, 0].max())))
                oy1 = int(min(fh, np.ceil(orig[:, 1].max())))
                bbox = (ox0, oy0, ox1, oy1)
            else:
                bbox = (int(x1), int(y1), int(x2), int(y2))
            label = ru_label(
                ("white_" if name[0] == "w" else "black_") + PIECE_NAMES[name[1]]
            )
            detections.append((bbox[0], bbox[1], bbox[2], bbox[3], label, conf))
        return grid, detections

    def recognize(self, frame, orient: int = 0):
        H = self._homography_for(frame)
        if H is None:
            raise RuntimeError("Не удалось найти доску на кадре")
        warped = cv2.warpPerspective(frame, H, (self.WARP, self.WARP))
        return self.recognize_warped(
            warped, orient=orient, frame=frame, homography=H
        )

    def read_grid(self, frame) -> list[list[str]]:
        """frame -> сетка 8x8 символов python-chess ('.' пусто, '?' не распознано)."""
        grid, _ = self.recognize(frame)
        return grid

    @staticmethod
    def grid_to_fen(grid) -> str:
        """Сетка 8x8 (row 0 = 8-я горизонталь) -> FEN-расстановка."""
        rows = []
        for r in range(8):
            empty = 0
            row = ""
            for c in range(8):
                ch = grid[r][c]
                if ch and ch not in (".", "?"):
                    if empty:
                        row += str(empty)
                        empty = 0
                    row += ch
                else:
                    empty += 1
            if empty:
                row += str(empty)
            rows.append(row)
        return "/".join(rows)

    def unknowns(self, grid) -> list[str]:
        out = []
        for r in range(8):
            for c in range(8):
                if grid[r][c] == "?":
                    out.append(square_name(r, c, 0))
        return out

    def to_fen(self, grid) -> str:
        placement = {}
        for r in range(8):
            for c in range(8):
                sym = grid[r][c]
                if sym and sym != "?":
                    placement[square_name(r, c, 0)] = sym
        return board_to_fen(placement)


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="BoardVision: калибровка + распознавание")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--calib", type=Path, default=DEFAULT_CALIB)
    ap.add_argument("--ref", type=Path, default=DEFAULT_REF)
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit(f"Не открыть камеру {args.camera}")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    ok, frame = cap.read()
    if not ok:
        raise SystemExit("Камера не отдала кадр")

    vision = BoardVision(args.calib, args.ref, args.model)

    win = "BoardVision  [q]uit"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        try:
            grid, detections = vision.recognize(frame)
        except Exception:
            cv2.imshow(win, frame)
            if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                break
            continue
        warped = vision.warp(frame)
        view = cv2.resize(warped, (760, 760))
        cells = vision.WARP / 8.0
        scale = 760 / vision.WARP
        files = "ABCDEFGH"
        for r in range(8):
            for c in range(8):
                if grid[r][c] in (".", "?"):
                    continue
                a = (int(c * cells * scale), int(r * cells * scale))
                b = (int((c + 1) * cells * scale), int((r + 1) * cells * scale))
                cv2.rectangle(view, a, b, (0, 255, 0), 2)
                cv2.putText(view, f"{files[c]}{8 - r} {grid[r][c]}",
                            (a[0] + 2, a[1] + 16),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1,
                            cv2.LINE_AA)
        for d in detections:
            cv2.putText(view, f"{d[4]} {d[5] * 100:.0f}%", (6, 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1,
                        cv2.LINE_AA)
        cv2.putText(view, vision.to_fen(grid), (6, 748),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
        cv2.imshow(win, view)
        if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
