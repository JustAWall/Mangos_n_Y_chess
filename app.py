"""Шахматный судья по реальной доске (живой режим).

Real-time protocol
------------------
  * place the 32 pieces in the start position, press SPACE once
    (baseline + automatic board detection + automatic orientation);
  * after each move, once the hand is out of the shot, press SPACE;
  * the right panel shows the referee position, updated after every half-move.

The board is found and oriented automatically (see board_find.py): white ends
up at the bottom, files read a..h left-to-right - whatever the camera angle.
Occupancy is read per cell from a local-corner background; consecutive clean
snapshots are XOR-ed to get the vacated/occupied squares and combined with a
per-cell pixel-change map, then the unique legal move is taken from
python-chess.

Keys:  SPACE = snapshot (baseline / make a move)
       U = undo last half-move
       R = reset (re-press SPACE to set a new baseline)
       Q / ESC = quit

Simulation (--src video --times t0,t1,...) uses the exact same logic headless,
so the "press SPACE after each move" flow can be verified on a recording.
"""
import argparse

import chess
import cv2
import numpy as np

import board_find as BF
from board_render import draw_board
from chess_rules import Referee

CELLN = 320.0
CELL = CELLN / 8.0
DEV = 45.0
OCC_FRAC = 0.12


def sq_name(r, c):
    return chr(97 + c) + str(8 - r)


def occupancy(gray):
    """1 = piece present. Local-corner background per cell (light robust)."""
    img = gray.astype(np.float32)
    o = np.zeros((8, 8), int)
    frac = np.zeros((8, 8), np.float32)
    e = max(2, int(0.10 * CELL))
    for r in range(8):
        for c in range(8):
            x0, y0 = int(c * CELL), int(r * CELL)
            x1, y1 = int((c + 1) * CELL), int((r + 1) * CELL)
            corners = [np.median(img[yy:yy + e, xx:xx + e]) for yy, xx in
                       [(y0, x0), (y0, x1 - e), (y1 - e, x0), (y1 - e, x1 - e)]]
            base = float(np.mean(corners))
            iy0 = y0 + int(0.30 * CELL)
            iy1 = y1 - int(0.05 * CELL)
            ix0 = x0 + int(0.20 * CELL)
            ix1 = x1 - int(0.20 * CELL)
            inner = img[iy0:iy1, ix0:ix1]
            f = float((np.abs(inner - base) > DEV).mean())
            frac[r, c] = f
            o[r, c] = 1 if f > OCC_FRAC else 0
    return o, frac


def change_map(a, b):
    """Per-cell change between two warped grayscale snapshots (robust z)."""
    def norm(img):
        m = np.median(img)
        s = np.median(np.abs(img - m)) + 1e-6
        return (img - m) / s
    A, B = norm(a), norm(b)
    D = np.zeros((8, 8), np.float32)
    for r in range(8):
        for c in range(8):
            y0, x0 = int(r * CELL), int(c * CELL)
            ya, yb = int(y0 + .42 * CELL), int(y0 + .97 * CELL)
            xa, xb = int(x0 + .15 * CELL), int(x0 + .85 * CELL)
            D[r, c] = float(np.abs(A[ya:yb, xa:xb] - B[ya:yb, xa:xb]).mean())
    med = np.median(D)
    mad = np.median(np.abs(D - med)) + 1e-6
    return np.clip((D - med) / mad, 0.0, None)


def infer_move(board, prev_occ, occ, prev_gray=None, gray=None):
    """Return (move|None, X, O, how). Combines directed occupancy XOR (which
    square emptied / filled) with a per-cell pixel-change map (catches captures,
    where the target stays occupied)."""
    X, O = set(), set()
    for r in range(8):
        for c in range(8):
            a, b = prev_occ[r, c], occ[r, c]
            if a == 1 and b == 0:
                X.add(sq_name(r, c))
            elif a == 0 and b == 1:
                O.add(sq_name(r, c))
    z = change_map(prev_gray, gray) if (prev_gray is not None and gray is not None) \
        else np.zeros((8, 8), np.float32)
    nm = chess.square_name

    def rc(sq):
        return (7 - chess.square_rank(sq), chess.square_file(sq))

    def score(m):
        f, t = nm(m.from_square), nm(m.to_square)
        fr, tr = rc(m.from_square), rc(m.to_square)
        # The per-cell pixel-change map (on ECC-aligned frames) is the primary
        # signal: it fires on both the vacated and the occupied square, and it
        # also catches captures (target stays occupied but its pixels change).
        s = float(z[fr]) + float(z[tr])
        # Directed occupancy is a weaker corroborating hint.
        if f in X:
            s += 0.5
        if t in O:
            s += 0.5
        if board.is_capture(m):
            s += 0.5
        return s

    scored = sorted(((score(m), m) for m in board.legal_moves),
                    key=lambda x: -x[0])
    if not scored:
        return None, X, O, "none"
    best_sc, best = scored[0]
    second = scored[1][0] if len(scored) > 1 else -1e9
    fr, tr = rc(best.from_square), rc(best.to_square)
    touched = z[fr] > 1.0 or z[tr] > 1.0
    if touched and best_sc >= 3.0 and (best_sc - second) >= 1.0:
        return best, X, O, f"score {best_sc:.1f}/{second:.1f}"
    return None, X, O, f"weak {best_sc:.1f}/{second:.1f}"


def align_to(ref, moving):
    """Align `moving` (gray float) onto `ref` with ECC (euclidean). The board
    may drift a little as the paper is nudged, so register before diffing.
    Falls back to the unmodified image on failure."""
    W = np.eye(2, 3, dtype=np.float32)
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-4)
    try:
        _, W = cv2.findTransformECC(ref.astype(np.float32),
                                    moving.astype(np.float32), W,
                                    cv2.MOTION_EUCLIDEAN, crit, None, 5)
        return cv2.warpAffine(moving, W, (moving.shape[1], moving.shape[0]),
                              flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP)
    except cv2.error:
        return moving


class State:
    def __init__(self):
        self.reset()

    def reset(self):
        # Referee (chess_rules.py) is the single source of truth for the
        # position and for move legality; the pixel pipeline only proposes a
        # candidate move, which is then validated through Referee.observe().
        self.referee = Referee()
        self.prev_occ = None
        self.prev_gray = None
        self.history = []
        self.sanlist = []
        self.last = None
        self.status = "place pieces, press SPACE for baseline"
        self.quad = None
        self.rot = None
        self.H = None
        self.last_snapshot = None
        self.hold = 0

    @property
    def board(self):
        return self.referee.board

    def set_geometry(self, H, rot, quad):
        self.H = H
        self.rot = rot
        self.quad = quad

    def snapshot(self, gray):
        if self.prev_gray is None:
            self.prev_occ = occupancy(gray)[0]
            self.prev_gray = gray
            self.status = "baseline set - make a move, press SPACE"
            return
        # Register the new snapshot onto the last confirmed one, then read
        # occupancy and the per-cell change map from the aligned frames.
        aligned = align_to(self.prev_gray, gray)
        occ, _ = occupancy(aligned)
        mv, X, O, how = infer_move(self.board, self.prev_occ, occ,
                                   self.prev_gray, aligned)
        if mv is None:
            # Keep the last confirmed position as baseline: if the player
            # merely touched/returned a piece the next snapshot cancels out.
            self.status = f"no move ({how}) X={sorted(X)[:4]} O={sorted(O)[:4]}"
            return
        # Let the Referee confirm the candidate is legal and advance the game.
        trial = self.board.copy()
        trial.push(mv)
        verdict = self.referee.observe(trial.fen())
        if verdict.status != "legal":
            self.status = f"rejected: {verdict.message}"
            return
        san = verdict.san or self.board.san(mv)
        self.history.append((mv, self.prev_occ, self.prev_gray, self.sanlist[:]))
        self.sanlist.append(san)
        self.last = mv
        self.prev_occ = occ
        self.prev_gray = aligned
        self.status = f"{san}  ({how})"

    def undo(self):
        if not self.history:
            return
        mv, prev_occ, prev_gray, sanlist = self.history.pop()
        self.referee.undo()
        self.prev_occ = prev_occ
        self.prev_gray = prev_gray
        self.sanlist = sanlist
        self.last = self.history[-1][0] if self.history else None
        self.status = f"undo {mv.uci()}"


def compose(frame, state, panel_w=540):
    """Camera (left) + referee board (right). Below both panels there is a
    tall status strip so the accepted / rejected move is always readable —
    previously the status text was drawn below the 540px canvas and clipped."""
    board_px = panel_w                      # square board occupies this
    strip_h = 150                          # status strip under both panels
    h = board_px + strip_h
    # ---- left panel: live feed, or the frozen SPACE frame for a moment ----
    show_snap = state.last_snapshot is not None and state.hold > 0
    left_src = state.last_snapshot if show_snap else frame
    lw = int(left_src.shape[1] * board_px / left_src.shape[0])
    left = cv2.resize(left_src, (lw, board_px))
    if state.quad is not None:
        sx = lw / left_src.shape[1]
        sy = board_px / left_src.shape[0]
        pts = (np.asarray(state.quad) * [sx, sy]).astype(np.int32)
        cv2.polylines(left, [pts], True, (0, 220, 0), 2)
    if show_snap:
        label = "SNAPSHOT (SPACE)"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        cv2.rectangle(left, (6, left.shape[0] - th - 18),
                      (14 + tw, left.shape[0] - 6), (0, 0, 0), -1)
        cv2.putText(left, label, (10, left.shape[0] - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    # ---- right panel: referee board ----
    board_img = draw_board(state.board.fen(), board_px,
                           highlight=([state.last.from_square, state.last.to_square]
                                      if state.last else None))
    right = np.zeros((board_px, panel_w, 3), np.uint8)
    right[:board_px] = board_img
    # ---- shared status strip under both panels ----
    canvas = np.zeros((h, left.shape[1] + panel_w, 3), np.uint8)
    canvas[:board_px, :left.shape[1]] = left
    canvas[:board_px, left.shape[1]:] = right
    strip = canvas[board_px:]
    # decide the verdict line + colour
    st = state.status or ""
    if st.startswith("no move") or st.startswith("weak") or st.startswith("none"):
        verdict, vcol = "ХОД НЕ ПРИНЯТ", (0, 80, 255)
    elif st.startswith("rejected"):
        verdict, vcol = "ХОД НЕЛЕГАЛЬНЫЙ", (0, 80, 255)
    elif st.startswith("baseline"):
        verdict, vcol = "СТАРТОВАЯ ПОЗИЦИЯ", (255, 200, 0)
    elif st.startswith("undo") or st.startswith("reset"):
        verdict, vcol = st.upper(), (255, 200, 0)
    else:
        verdict, vcol = "ХОД ПРИНЯТ", (0, 220, 0)
    cv2.putText(strip, verdict, (14, 38), cv2.FONT_HERSHEY_SIMPLEX, 1.0, vcol, 3)
    hist = " ".join(state.sanlist[-8:]) or "—"
    cv2.putText(strip, hist, (14, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                (255, 255, 255), 2)
    cv2.putText(strip, st[:60], (14, 112), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (180, 220, 255), 1)
    cv2.putText(strip, "SPACE=snap  U=undo  R=reset  Q=quit", (14, 140),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (160, 160, 160), 1)
    return canvas


def grab_board(frame, state, rot=None):
    if state.H is None:
        H, r = BF.find_board(frame, rot)
        if H is None:
            return None
        q = BF.fast_quad(frame)
        state.set_geometry(H, r, q)
    w = BF.warp_oriented(frame, state.H, state.rot)
    g = cv2.cvtColor(cv2.resize(w, (int(CELLN), int(CELLN))), cv2.COLOR_BGR2GRAY)
    return g.astype(np.float32)


def snapshot_median(cap, state, n=7):
    """Grab n frames, warp each, return temporal median gray (hand-free/clean)."""
    acc = []
    for _ in range(n):
        ok, fr = cap.read()
        if not ok:
            break
        g = grab_board(fr, state)
        if g is not None:
            acc.append(g)
    if not acc:
        return None
    return np.median(np.stack(acc), axis=0).astype(np.float32)


def run_sim(args):
    """Headless replay of a recording (--src video --times ...)."""
    state = State()
    forced_rot = None if args.rot < 0 else args.rot
    writer = None

    if args.src:
        cap = cv2.VideoCapture(args.src)
        fps = cap.get(cv2.CAP_PROP_FPS) or 10.0
        times = sorted(float(x) for x in args.times.split(",") if x.strip())
        ti = 0
        idx = 0
        snapshots = 0
        writer = None
        writer_size = None
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t = idx / fps
            # establish geometry on the first readable frame (assumes board visible)
            if state.H is None:
                grab_board(frame, state, forced_rot)
            if state.H is not None:
                while ti < len(times) and t >= times[ti]:
                    g = grab_board(frame, state)
                    if g is not None:
                        if state.prev_occ is None and args.seed:
                            for u in args.seed.split():
                                state.board.push_uci(u)
                        state.last_snapshot = frame.copy()
                        state.snapshot(g)
                        snapshots += 1
                    ti += 1
            if args.out and state.H is not None:
                canvas = compose(frame, state)
                if writer is None:
                    writer_size = (canvas.shape[1], canvas.shape[0])
                    writer = cv2.VideoWriter(
                        args.out, cv2.VideoWriter_fourcc(*'mp4v'),
                        fps, writer_size)
                cv2.putText(canvas, f"t={t:5.1f}s", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
                if (canvas.shape[1], canvas.shape[0]) == writer_size:
                    writer.write(canvas)
            if not args.no_window and state.H is not None:
                cv2.imshow("LIVE referee", compose(frame, state))
                if cv2.waitKey(1) & 0xFF in (27, ord('q')):
                    break
            idx += 1
        cap.release()
        if writer is not None:
            writer.release()
        print("snapshots:", snapshots)
        print("moves:", " ".join(state.sanlist))
        print("FEN:", state.board.fen())


def run_live(cam=0, rot=-1, seed="", window=True):
    """Interactive live referee: camera -> board detection -> SPACE snapshots.

    `cam` may be an int index or a path string. `window=False` runs headless
    (useful for tests). Returns 0 when the user quits."""
    state = State()
    forced_rot = None if rot < 0 else rot
    cam = cam if isinstance(cam, str) and cam.startswith("/") else int(cam)
    cap = cv2.VideoCapture(cam)
    if not cap.isOpened():
        print(f"Не удалось открыть камеру {cam}.")
        return 1
    print("SPACE=snapshot  U=undo  R=reset  Q/ESC=quit")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if state.H is None:
                grab_board(frame, state, forced_rot)
            key = cv2.waitKey(1) & 0xFF if window else 255
            if key == ord(' ') and state.H is not None:
                g = snapshot_median(cap, state)
                if g is not None:
                    if state.prev_occ is None:
                        for u in seed.split() if seed else []:
                            state.board.push_uci(u)
                    state.last_snapshot = frame.copy()
                    state.hold = 25
                    state.snapshot(g)
            elif key in (ord('u'), ord('U')):
                state.undo()
            elif key in (ord('r'), ord('R')):
                state.reset()
            elif key in (27, ord('q'), ord('Q')):
                break
            if window:
                cv2.imshow("LIVE referee", compose(frame, state))
            if state.hold > 0:
                state.hold -= 1
    finally:
        cap.release()
        if window:
            cv2.destroyAllWindows()
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cam", default="0")
    ap.add_argument("--src", default="", help="video file -> simulation mode")
    ap.add_argument("--times", default="", help="comma-separated snapshot times (sim mode)")
    ap.add_argument("--rot", type=int, default=-1, help="force orientation 0..3 (-1 auto)")
    ap.add_argument("--no-window", action="store_true")
    ap.add_argument("--seed", default="", help="space-separated UCI moves to initialise referee")
    ap.add_argument("--out", default="", help="optional annotated output video")
    args = ap.parse_args()
    if args.src:
        run_sim(args)
        return 0
    return run_live(args.cam, args.rot, args.seed, window=not args.no_window)


if __name__ == "__main__":
    raise SystemExit(main())
