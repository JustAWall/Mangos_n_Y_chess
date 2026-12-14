"""Fast board detection + automatic orientation, for the live referee.

`find_board(frame)` returns (H, rot) such that

    warped = cv2.warpPerspective(frame, H, (HI, HI))
    board  = rotate(warped, rot)          # == board_find.warp_oriented()

gives a top-down image of the **inner 8x8 playing area** (no paper margin),
already oriented so WHITE is at the bottom and the files read a..h from left
to right - whatever the camera placement.

Pipeline
  1. fast_quad()  - bright-paper threshold + convex hull + approxPolyDP,
     scored by checkerboard contrast.  Fast and robust to a hand in the shot.
  2. inner_grid() - in the paper warp, fit the 9 inner grid lines on each axis
     (the printed A-H / 1-8 margin is excluded).
  3. orient()     - choose of the 4 rotations the one with pieces on the rank
     bands (top+bottom) and the bright (white) army at the bottom.

Occupancy (`occupancy`) is read as per-cell central texture (std), which is
lighting-robust and immune to grid-line bleed.
"""
from __future__ import annotations

import cv2
import numpy as np

HI = 640
CELL = HI / 8.0


# ---------------------------------------------------------------- quad search
def _cand_quads(frame):
    h, w = frame.shape[:2]
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gb = cv2.GaussianBlur(g, (5, 5), 0)
    out = []
    for pct in (68, 72, 76, 80, 84):
        thr = int(np.percentile(gb, pct))
        _, m = cv2.threshold(gb, thr, 255, cv2.THRESH_BINARY)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((21, 21), np.uint8))
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in cnts:
            if cv2.contourArea(c) < 0.10 * h * w:
                continue
            hull = cv2.convexHull(c)
            peri = cv2.arcLength(hull, True)
            for eps in (0.02, 0.04, 0.06, 0.08):
                ap = cv2.approxPolyDP(hull, eps * peri, True)
                if len(ap) == 4 and cv2.isContourConvex(ap):
                    out.append(ap.reshape(4, 2).astype(np.float32))
    return out


def _order_pts(pts):
    pts = np.asarray(pts, dtype=np.float32)
    s = pts.sum(axis=1)
    d = pts[:, 0] - pts[:, 1]
    return np.array([pts[np.argmin(s)], pts[np.argmax(d)],
                     pts[np.argmax(s)], pts[np.argmin(d)]], dtype=np.float32)


def _checker_quality(frame, quad, size=240):
    dst = np.array([[0, 0], [size - 1, 0], [size - 1, size - 1],
                    [0, size - 1]], np.float32)
    M = cv2.getPerspectiveTransform(_order_pts(quad), dst)
    w = cv2.warpPerspective(frame, M, (size, size))
    g = cv2.cvtColor(w, cv2.COLOR_BGR2GRAY).astype(np.float32)
    cell = size / 8.0
    meds = np.zeros((8, 8))
    within = np.zeros((8, 8))
    for r in range(8):
        for c in range(8):
            p = g[int((r + .25) * cell):int((r + .75) * cell),
                  int((c + .25) * cell):int((c + .75) * cell)]
            meds[r, c] = p.mean()
            within[r, c] = p.std()
    parity = np.add.outer(np.arange(8), np.arange(8)) % 2
    between = abs(float(meds[parity == 0].mean() - meds[parity == 1].mean()))
    spread = 0.5 * (meds[parity == 0].std() + meds[parity == 1].std()) \
        + 0.5 * (within[parity == 0].mean() + within[parity == 1].mean())
    return between / (spread + 1e-6)


def fast_quad(frame):
    best, bq = None, -1.0
    for q in _cand_quads(frame):
        q = _order_pts(q)
        qy = _checker_quality(frame, q)
        if qy > bq:
            bq, best = qy, q
    return best


def _quad_to_h(quad, out=HI):
    dst = np.array([[0, 0], [out - 1, 0], [out - 1, out - 1],
                    [0, out - 1]], np.float32)
    H, _ = cv2.findHomography(_order_pts(quad), dst, 0)
    return H


def warp(frame, H, out=HI):
    return cv2.warpPerspective(frame, H, (out, out))


# ---------------------------------------------------------- inner grid fitting
def _line_profiles(g):
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    vp = np.abs(gx).sum(axis=0)
    hp = np.abs(gy).sum(axis=1)
    vp = cv2.GaussianBlur(vp.reshape(-1, 1), (1, 7), 0).ravel()
    hp = cv2.GaussianBlur(hp.reshape(-1, 1), (1, 7), 0).ravel()
    return vp, hp


def _fit9(prof, n):
    """Find 9 roughly evenly spaced strong lines: returns (start, step)."""
    best = None
    peakidx = np.argsort(prof)[-48:]
    for start in peakidx:
        if not (2 <= start < n - 2):
            continue
        for step in range(58, 82):
            end = start + 8 * step
            if end >= n - 2:
                continue
            s = 0.0
            for k in range(9):
                x = int(start + k * step)
                lo, hi = max(0, x - 3), min(n, x + 4)
                s += prof[lo:hi].max()
            if best is None or s > best[0]:
                best = (s, int(start), int(step))
    if best is None:
        return None
    return best[1], best[2]


def _parity_score(g, box, ii=None):
    """How well an inner-board box matches a checkerboard: light/dark parity
    cells should be well separated and internally uniform. `box` is
    (l, t, r, b) in pixels of the paper warp. `ii` is an optional integral
    image of `g` for O(1) cell means."""
    l, t, r, b = box
    xs = np.linspace(l, r, 9)
    ys = np.linspace(t, b, 9)
    meds = np.zeros((8, 8), np.float32)
    use_ii = ii is not None
    if use_ii:
        H, W = g.shape[:2]
    for i in range(8):
        for j in range(8):
            y0, y1 = ys[i], ys[i + 1]
            x0, x1 = xs[j], xs[j + 1]
            cy0, cy1 = int(y0 + .30 * (y1 - y0)), int(y0 + .78 * (y1 - y0))
            cx0, cx1 = int(x0 + .30 * (x1 - x0)), int(x0 + .78 * (x1 - x0))
            cy0 = max(0, min(H - 1, cy0)); cy1 = max(cy0 + 1, min(H, cy1))
            cx0 = max(0, min(W - 1, cx0)); cx1 = max(cx0 + 1, min(W, cx1))
            if use_ii:
                s = (ii[cy1, cx1] - ii[cy0, cx1] - ii[cy1, cx0] + ii[cy0, cx0])
                meds[i, j] = s / float((cy1 - cy0) * (cx1 - cx0))
            else:
                meds[i, j] = g[cy0:cy1, cx0:cx1].mean()
    par = np.add.outer(np.arange(8), np.arange(8)) % 2
    return abs(meds[par == 0].mean() - meds[par == 1].mean()) / (meds.std() + 1e-6)


def _grid_score(g, box, vp=None, hp=None, ii=None):
    """Checkerboard contrast of a box plus a bonus for its 9 boundary lines
    landing on strong image gradients (real cell borders). Pass precomputed
    normalised profiles `vp`/`hp` and integral image `ii` to avoid recomputing
    them per candidate."""
    l, t, r, b = box
    H, W = g.shape[:2]
    if l < 0 or t < 0 or r > W - 1 or b > H - 1 or r - l < 2 or b - t < 2:
        return -1.0
    # Checkerboard parity contrast is the reliable signal. The optional
    # gradient profiles are accepted for signature stability but not used:
    # the outer printed A-H / 1-8 border has the strongest edges in the warp
    # and would pull the box off the actual playfield.
    return _parity_score(g, box, ii)


def _refine_box(g):
    """Search the inner 8x8 playing box inside a paper warp. The printed
    A-H / 1-8 margin makes the paper quad larger than the playfield, so we
    search a square-ish sub-box maximising checkerboard contrast plus
    grid-line alignment."""
    H, W = g.shape[:2]
    gf = g.astype(np.float32)
    ii = cv2.integral(gf)
    gx = cv2.Sobel(gf, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gf, cv2.CV_32F, 0, 1, ksize=3)
    vp = np.abs(gx).sum(axis=0)
    hp = np.abs(gy).sum(axis=1)
    vp = vp / (vp.max() + 1e-6)
    hp = hp / (hp.max() + 1e-6)
    best = None
    step = 0.02
    for lf in np.arange(0.00, 0.16, step):
        for tf in np.arange(0.00, 0.16, step):
            for rf in np.arange(0.84, 1.001, step):
                for bf in np.arange(0.84, 1.001, step):
                    if abs((rf - lf) * W - (bf - tf) * H) > 0.08 * W:
                        continue
                    sc = _grid_score(gf, (lf * W, tf * H, rf * W, bf * H),
                                     vp, hp, ii)
                    if best is None or sc > best[0]:
                        best = (sc, lf * W, tf * H, rf * W, bf * H)
    if best is None:
        return None
    _, l, t, r, b = best
    cur = _grid_score(gf, (l, t, r, b), vp, hp, ii)
    for _ in range(8):
        improved = False
        for axis in range(4):
            for delta in (-3.0, -2.0, -1.0, 1.0, 2.0, 3.0):
                nl, nt, nr, nb = l, t, r, b
                if axis == 0:
                    nl = l + delta
                elif axis == 1:
                    nt = t + delta
                elif axis == 2:
                    nr = r + delta
                else:
                    nb = b + delta
                if abs((nr - nl) - (nb - nt)) > 0.02 * W:
                    continue
                sc = _grid_score(gf, (nl, nt, nr, nb), vp, hp, ii)
                if sc > cur:
                    cur, l, t, r, b = sc, nl, nt, nr, nb
                    improved = True
        if not improved:
            break
    return l, t, r, b


def _comb_scores(prof, step):
    """For one step, return (starts, scores) where scores[i] is the sum of the
    profile at the 9 comb positions start_i + k*step (k = 0..8). Vectorised."""
    n = len(prof)
    span = 8 * step
    m = n - span
    if m <= 0:
        return None, None
    idx = np.arange(m)[:, None] + (np.arange(9) * step)[None, :]
    idx = np.clip(idx, 0, n - 1)
    scores = prof[idx].sum(axis=1)
    return np.arange(m), scores


def _square_grid(g):
    """Find an 8x8 grid whose vertical + horizontal border lines land on strong
    image gradients. The paper warp is not perfectly square, so fit each axis
    independently (its own origin and step). Returns (x0, y0, sx, sy) or None."""
    H, W = g.shape[:2]
    vp, hp = _line_profiles(g)

    def fit(prof, lo, hi, n):
        prof = prof / (prof.max() + 1e-6)
        best = None
        for step in range(lo, hi):
            starts, scores = _comb_scores(prof, step)
            if starts is None:
                continue
            i = int(np.argmax(scores))
            if best is None or scores[i] > best[0]:
                best = (float(scores[i]), int(starts[i]), step)
        return best

    fx = fit(vp, 56, 84, W)
    fy = fit(hp, 56, 84, H)
    if fx is None or fy is None:
        return None
    return fx[1], fy[1], fx[2], fy[2]


def inner_grid(g640):
    """Return the inner 8x8 playing box (l, t, r, b) in paper-warp pixels."""
    H, W = g640.shape[:2]
    sg = _square_grid(g640)
    if sg is not None:
        x0, y0, sx, sy = sg
        r, b = x0 + 8 * sx, y0 + 8 * sy
        if 0 <= x0 and 0 <= y0 and r <= W and b <= H:
            # sanity: the field should cover a good chunk of the paper
            if (r - x0) >= 0.55 * W and (b - y0) >= 0.55 * H:
                return (float(x0), float(y0), float(r), float(b))
    return _refine_box(g640)


# ---------------------------------------------------------------- orientation
def _rot(bgr, k):
    if k == 1:
        return cv2.rotate(bgr, cv2.ROTATE_90_CLOCKWISE)
    if k == 2:
        return cv2.rotate(bgr, cv2.ROTATE_180)
    if k == 3:
        return cv2.rotate(bgr, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return bgr


def _orient_score(bgr):
    """Higher = more likely upright with WHITE at the bottom (start position):
    pieces on rank bands (top+bottom) rather than file bands, and the bottom
    army brighter than the top one."""
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    edge = cv2.Canny(g, 40, 120)
    c = HI // 8
    rows = np.array([edge[i * c:(i + 1) * c, :].mean() for i in range(8)])
    cols = np.array([edge[:, i * c:(i + 1) * c].mean() for i in range(8)])
    rank_edge = (rows[:2].mean() + rows[6:].mean()) - \
                (cols[:2].mean() + cols[6:].mean())
    gf = g.astype(np.float32)
    cov = gf.reshape(8, c, 8, c).mean(axis=(1, 3)) / 255.0
    white_balance = float(cov[6:].mean() - cov[:2].mean())
    return float(rank_edge) + 200.0 * white_balance


def _best_rot(bgr):
    scores = [(_orient_score(_rot(bgr, k)), k) for k in range(4)]
    return max(scores)[1]


# ------------------------------------------------------------------ public API
def find_board(frame, rot=None):
    """Detect the board. If `rot` is None it is auto-detected from this frame
    (assumes the starting position is visible). Returns (H, rot)."""
    q = fast_quad(frame)
    if q is None:
        return None, rot
    Hp = _quad_to_h(q)
    wp = warp(frame, Hp)
    g = cv2.cvtColor(wp, cv2.COLOR_BGR2GRAY)
    box = inner_grid(g)
    if box is not None:
        l, t, r, b = box
        src = np.array([[l, t], [r, t], [r, b], [l, b]], np.float32)
        dst = np.array([[0, 0], [HI - 1, 0], [HI - 1, HI - 1],
                        [0, HI - 1]], np.float32)
        Hi = cv2.getPerspectiveTransform(src, dst)
        H = Hi @ Hp
    else:
        H = Hp
    if rot is None:
        w0 = warp(frame, H)
        rot = _best_rot(w0)
    return H, rot


def warp_oriented(frame, H, rot):
    return _rot(warp(frame, H), rot)


# ------------------------------------------------------------------ occupancy
def center_std(gray):
    """Per-cell central texture (std). Empty squares ~3, pieces ~50+."""
    g = gray.astype(np.float32)
    S = np.zeros((8, 8), np.float32)
    for r in range(8):
        for c in range(8):
            y0 = int(r * CELL + .30 * CELL)
            y1 = int(r * CELL + .75 * CELL)
            x0 = int(c * CELL + .30 * CELL)
            x1 = int(c * CELL + .75 * CELL)
            S[r, c] = g[y0:y1, x0:x1].std()
    return S


def occupancy(gray, thr=16.0):
    S = center_std(gray)
    return (S > thr).astype(np.int8), S
