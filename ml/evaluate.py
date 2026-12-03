"""Оценка модели: per-class accuracy + матрица ошибок на валидационном сплите.

Сплит такой же, как в train.py (seed/val), поэтому метрика честная —
на тех фото, которые модель НЕ видела при обучении.

Запуск:
    .venv/bin/python -m ml.evaluate
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import transforms

from .classes import CLASSES
from .predict import load_model
from .train import DEFAULT_DATASET, DEFAULT_MODEL, PiecesDataset, collect_samples


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--val", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument(
        "--group-prefix",
        default=None,
        help="оценить только файлы с этим префиксом (например all_)",
    )
    args = ap.parse_args()

    random.seed(args.seed)
    samples = collect_samples(args.dataset)
    if args.group_prefix:
        samples = [(p, l) for p, l in samples if p.stem.startswith(args.group_prefix)]
    random.shuffle(samples)
    n_val = max(1, int(len(samples) * args.val)) if len(samples) > 5 else 0
    val_samples = samples[:n_val]
    if not val_samples:
        raise SystemExit("Слишком мало данных для валидации")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, classes, tf = load_model(args.model, device)
    loader = DataLoader(PiecesDataset(val_samples, tf), batch_size=args.batch)

    n = len(classes)
    conf = torch.zeros(n, n, dtype=torch.int64)
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            pred = model(x).argmax(1).cpu()
            for t, p in zip(y, pred):
                conf[t, p] += 1

    total = conf.sum().item()
    correct = conf.diag().sum().item()
    print(f"Валидация: {total} фото, accuracy = {correct / total:.3f}\n")

    print("Per-class accuracy:")
    for i, cls in enumerate(classes):
        s = conf[i].sum().item()
        a = conf[i, i].item() / s if s else 0.0
        print(f"  {cls:14s} {conf[i, i].item():3d}/{s:<3d}  {a * 100:5.1f}%")

    print("\nТоп ошибок (истина -> предсказано, шт):")
    errors = []
    for i in range(n):
        for j in range(n):
            if i != j and conf[i, j] > 0:
                errors.append((conf[i, j].item(), classes[i], classes[j]))
    errors.sort(reverse=True)
    for cnt, t, p in errors[:15]:
        print(f"  {cnt:2d}  {t} -> {p}")

    low = [(classes[i], conf[i].sum().item()) for i in range(n) if conf[i].sum().item() > 0]
    low.sort(key=lambda x: conf[classes.index(x[0]), classes.index(x[0])].item() / x[1])
    print("\nСамые слабые классы (низкая точность):")
    for cls, s in low[:6]:
        i = classes.index(cls)
        print(f"  {cls:14s} {conf[i, i].item()}/{s}")


if __name__ == "__main__":
    main()
