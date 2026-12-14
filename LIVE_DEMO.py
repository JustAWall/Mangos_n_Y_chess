"""Render the SPACE-per-half-move live referee demo from a recording.

Left: the camera view (with the auto-detected board quad).
Right: the referee's board, updated after every half-move, with the SAN tail.

The detection mirrors the interactive LIVE_OCC flow: detect+lock the board
once, then for every "SPACE press" take a temporal-median snapshot and feed it
to the reference State (ECC-aligned change map + unique legal move).
"""
from __future__ import annotations

import argparse

import cv2
import numpy as np

import board_find as BF
import LIVE_OCC as L


def load_frames(src):
    """Read the whole clip once. Seeking a compressed video is imprecise and
    non-deterministic across calls, so we index preloaded frames instead."""
    cap = cv2.VideoCapture(src)
    frames = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(fr)
    cap.release()
    return frames


def median_snapshot(frames, H, rot, t, fps, half=0.35, n=6, size=400):
    fs = []
    for dt in np.linspace(-half, half, n):
        idx = int(round(max(0.0, (t + dt) * fps)))
        idx = min(len(frames) - 1, idx)
        w = BF.warp_oriented(frames[idx], H, rot)
        fs.append(cv2.cvtColor(cv2.resize(w, (size, size)),
                               cv2.COLOR_BGR2GRAY).astype(np.float32))
    if not fs:
        return None
    return np.median(np.stack(fs), axis=0)


def detect_bursts(frames, H, rot, fps, thr=0.08, merge=0.8):
    motion = []
    prev = None
    for fr in frames:
        w = BF.warp_oriented(fr, H, rot)
        g = cv2.cvtColor(cv2.resize(w, (160, 160)), cv2.COLOR_BGR2GRAY).astype(np.float32)
        med = np.median(g)
        s = np.median(np.abs(g - med)) + 1e-6
        nz = (g - med) / s
        motion.append(0.0 if prev is None else float(np.abs(nz - prev).mean()))
        prev = nz
    motion = np.array(motion)
    times = np.arange(len(motion)) / fps
    above = motion > thr
    runs = []
    i = 0
    while i < len(above):
        if above[i]:
            j = i
            while j < len(above) and above[j]:
                j += 1
            if j - i >= 2:
                runs.append((i, j))
            i = j
        else:
            i += 1
    merged = []
    for a, b in runs:
        if merged and times[a] - times[merged[-1][1]] < merge:
            merged[-1] = (merged[-1][0], b)
        else:
            merged.append((a, b))
    return [0.0] + [float(times[b - 1]) for a, b in merged]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--times", default="")
    ap.add_argument("--thr", type=float, default=0.08)
    ap.add_argument("--rot", type=int, default=-1)
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.src)
    fps = cap.get(cv2.CAP_PROP_FPS) or 10.0
    ok, fr0 = cap.read()
    cap.release()
    frames = load_frames(args.src)
    forced = None if args.rot < 0 else args.rot
    H, rot = BF.find_board(fr0, forced)
    quad = BF.fast_quad(fr0)
    print("locked rot", rot, "quad", None if quad is None else np.round(quad, 0).tolist())

    if args.times.strip():
        ends = [float(x) for x in args.times.split(",") if x.strip()]
    else:
        ends = detect_bursts(frames, H, rot, fps, thr=args.thr)
    print("SPACE times:", [round(t, 1) for t in ends])

    # Pre-snapshot every keyframe and run the referee once, recording the SAN
    # produced at each keyframe and the snapshot pixels for replay.
    state = L.State()
    snaps = []
    for t in ends:
        g = median_snapshot(frames, H, rot, t, fps)
        if g is None:
            snaps.append((t, None, None))
            continue
        before = len(state.sanlist)
        state.snapshot(g)
        san = state.sanlist[-1] if len(state.sanlist) > before else None
        snaps.append((t, g, san))
    print("GAME:", " ".join(state.sanlist))
    print("FEN:", state.board.fen())

    # Re-run frame by frame, replaying the referee state at each keyframe using
    # the snapshots already collected above (no concurrent cap reads).
    replay = L.State()
    replay.set_geometry(H, rot, quad)
    ki = 0
    probe = L.compose(fr0, replay)
    canvas_size = (probe.shape[1], probe.shape[0])
    writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*'mp4v'),
                             fps, canvas_size)
    for idx, frame in enumerate(frames):
        t = idx / fps
        while ki < len(snaps) and t >= snaps[ki][0]:
            g = snaps[ki][1]
            if g is not None:
                replay.last_snapshot = frame.copy()
                replay.hold = 10**9
                replay.snapshot(g)
            ki += 1
        canvas = L.compose(frame, replay)
        cv2.putText(canvas, f"t={t:5.1f}s  SPACE->snapshot", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2)
        writer.write(canvas)
    writer.release()
    print("wrote", args.out)


if __name__ == "__main__":
    main()
