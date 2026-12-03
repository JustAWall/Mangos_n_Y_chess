from __future__ import annotations

import argparse
import time

import cv2
import torch
from PIL import Image

from ml.classes import ru_label
from ml.predict import DEFAULT_MODEL, load_model


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cam", type=int, default=0)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--smooth", type=float, default=0.6)
    ap.add_argument("--min-conf", type=float, default=0.55)
    ap.add_argument("--roi-scale", type=float, default=0.70)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, classes, tf = load_model(DEFAULT_MODEL, device)
    print(f"модель: {DEFAULT_MODEL} ({len(classes)} классов, {device})")

    cap = cv2.VideoCapture(args.cam)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    win = "MODELTESTER"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)

    roi_scale = args.roi_scale
    probs = None
    last_t = 0.0
    infer_every = 0.05

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]

        roi_h = int(h * roi_scale)
        roi_w = int(roi_h * 0.62)
        cx, cy = w // 2, h // 2
        x1, x2 = cx - roi_w // 2, cx + roi_w // 2
        y1, y2 = cy - roi_h // 2, cy + roi_h // 2

        now = time.time()
        if now - last_t >= infer_every:
            crop = frame[y1:y2, x1:x2]
            if crop.size:
                img = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
                x = tf(img).unsqueeze(0).to(device)
                with torch.no_grad():
                    p = torch.softmax(model(x), dim=1)[0].cpu()
                if probs is None:
                    probs = p
                else:
                    probs = args.smooth * probs + (1 - args.smooth) * p
            last_t = now

        view = frame.copy()
        cv2.rectangle(view, (x1, y1), (x2, y2), (0, 220, 0), 2)

        if probs is not None:
            conf, idx = torch.max(probs, dim=0)
            cls = classes[idx.item()]
            if conf.item() < args.min_conf:
                text = f"не уверен  {conf.item() * 100:.0f}%"
                color = (0, 165, 255)
            else:
                text = f"{ru_label(cls)}  {conf.item() * 100:.0f}%"
                color = (0, 255, 0)
            cv2.putText(
                view, text, (20, 48),
                cv2.FONT_HERSHEY_SIMPLEX, 1.1, color, 2, cv2.LINE_AA,
            )

            top = torch.topk(probs, min(5, len(classes)))
            for r, (pv, pi) in enumerate(zip(top.values, top.indices)):
                line = f"{ru_label(classes[pi.item()])}: {pv.item() * 100:.0f}%"
                cv2.putText(
                    view, line, (20, 90 + r * 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2,
                    cv2.LINE_AA,
                )

        cv2.imshow(win, view)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break

    cap.release()
    cv2.destroyAllWindows()


main()
