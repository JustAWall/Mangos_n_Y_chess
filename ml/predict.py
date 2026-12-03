from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import torch
from PIL import Image
from torchvision import transforms

from .classes import ru_label
from .train import IMAGENET_MEAN, IMAGENET_STD, build_model

HERE = Path(__file__).resolve().parent
DEFAULT_MODEL = HERE / "model.pt"


def load_model(model_path: Path, device):
    ckpt = torch.load(model_path, map_location=device, weights_only=False)
    classes = ckpt["classes"]
    model, _ = build_model(len(classes))
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    tf = transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    return model, classes, tf


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cam", type=int, default=0)
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--smooth", type=float, default=0.6)
    ap.add_argument("--min-conf", type=float, default=0.55)
    args = ap.parse_args()

    if not args.model.exists():
        raise SystemExit(f"нет модели: {args.model}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, classes, tf = load_model(args.model, device)
    print(f"модель: {args.model} ({len(classes)} классов, {device})")

    cap = cv2.VideoCapture(args.cam)
    if not cap.isOpened():
        raise SystemExit(f"не открыть камеру {args.cam}")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    win = "predict"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)

    roi_scale = 0.70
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
                probs = p if probs is None else args.smooth * probs + (1 - args.smooth) * p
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
            cv2.putText(view, text, (20, 48), cv2.FONT_HERSHEY_SIMPLEX, 1.1, color, 2, cv2.LINE_AA)
            top = torch.topk(probs, min(3, len(classes)))
            for r, (pv, pi) in enumerate(zip(top.values, top.indices)):
                line = f"{ru_label(classes[pi.item()])}: {pv.item() * 100:.0f}%"
                cv2.putText(view, line, (20, 90 + r * 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)

        cv2.putText(view, "[+/-]size [q]uit", (20, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (220, 220, 220), 1, cv2.LINE_AA)
        cv2.imshow(win, view)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        elif key in (ord("+"), ord("=")):
            roi_scale = min(0.95, roi_scale + 0.05)
        elif key in (ord("-"), ord("_")):
            roi_scale = max(0.30, roi_scale - 0.05)

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
