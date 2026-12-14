"""Дообучение MobileNetV3-Small на dataset/.

Запуск:
    .venv/bin/python -m ml.train
    .venv/bin/python -m ml.train --epochs 12 --batch 32

Читает dataset/<цвет>_<тип>/*.jpg (папки = классы).
Сохраняет model.pt (веса + список классов) рядом с этим файлом.
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

from .classes import CLASSES

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DEFAULT_DATASET = ROOT / "dataset"
DEFAULT_MODEL = HERE / "model.pt"

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class PiecesDataset(Dataset):
    def __init__(self, samples, transform):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        path, label = self.samples[i]
        img = Image.open(path).convert("RGB")
        return self.transform(img), label


def collect_samples(dataset_dir: Path):
    samples = []
    for label, cls in enumerate(CLASSES):
        folder = dataset_dir / cls
        if not folder.exists():
            continue
        for p in sorted(folder.glob("*.jpg")):
            samples.append((p, label))
    return samples


def build_model(num_classes: int):
    weights = MobileNet_V3_Small_Weights.DEFAULT
    model = mobilenet_v3_small(weights=weights)
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, num_classes)
    return model, weights.transforms()


def main() -> None:
    ap = argparse.ArgumentParser(description="Обучение классификатора фигур")
    ap.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    ap.add_argument("--out", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--val", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--exclude-prefix",
        default=None,
        help="исключить файлы с этим префиксом (для честной проверки по фону)",
    )
    ap.add_argument(
        "--freeze",
        action="store_true",
        help="обучать только голову модели (быстро, как Teachable Machine)",
    )
    ap.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="стартовать с сохранённой модели (дообучение после досъёмки)",
    )
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    samples = collect_samples(args.dataset)
    if args.exclude_prefix:
        samples = [
            (p, l) for p, l in samples if not p.stem.startswith(args.exclude_prefix)
        ]
    if not samples:
        raise SystemExit(
            f"В {args.dataset} нет снимков — положи туда фото клеток "
            "(по одной фигуре на кадр) перед обучением."
        )


    counts = {}
    for p, label in samples:
        counts[CLASSES[label]] = counts.get(CLASSES[label], 0) + 1
    print("Примеров по классам:")
    for cls in CLASSES:
        print(f"  {cls:14s} {counts.get(cls, 0)}")

    random.shuffle(samples)
    n_val = max(1, int(len(samples) * args.val)) if len(samples) > 5 else 0
    val_samples = samples[:n_val]
    train_samples = samples[n_val:]

    model, eval_tf = build_model(len(CLASSES))

    if args.resume is not None:
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["state_dict"])
        print(f"Загружены веса из {args.resume} (дообучение)")

    train_tf = transforms.Compose(
        [

            transforms.RandomResizedCrop(224, scale=(0.45, 1.0)),
            transforms.RandomAffine(
                degrees=25, translate=(0.1, 0.1), scale=(0.85, 1.15)
            ),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(0.5, 0.5, 0.4, 0.2),
            transforms.RandomGrayscale(p=0.15),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),

            transforms.RandomErasing(
                p=0.5, scale=(0.02, 0.25), ratio=(0.3, 3.3), value="random"
            ),
        ]
    )

    train_ds = PiecesDataset(train_samples, train_tf)
    train_loader = DataLoader(
        train_ds, batch_size=args.batch, shuffle=True, num_workers=2
    )

    val_loader = None
    if val_samples:
        val_ds = PiecesDataset(val_samples, eval_tf)
        val_loader = DataLoader(val_ds, batch_size=args.batch, num_workers=2)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)


    total = len(train_samples)
    weights = []
    for label in range(len(CLASSES)):
        c = counts.get(CLASSES[label], 0)
        weights.append(total / (c * len(CLASSES)) if c else 0.0)
    class_weights = torch.tensor(weights, dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)


    if args.freeze:
        for p in model.features.parameters():
            p.requires_grad = False
        print("Режим --freeze: обучается только классификатор (голова)")

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=args.lr
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs
    )

    best_acc = -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        running, seen = 0.0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            running += loss.item() * x.size(0)
            seen += x.size(0)
        scheduler.step()
        msg = f"epoch {epoch:02d}/{args.epochs}  loss={running / max(1, seen):.4f}"

        acc = None
        if val_loader is not None:
            model.eval()
            correct = n = 0
            with torch.no_grad():
                for x, y in val_loader:
                    x, y = x.to(device), y.to(device)
                    pred = model(x).argmax(1)
                    correct += (pred == y).sum().item()
                    n += y.size(0)
            acc = correct / max(1, n)
            msg += f"  val_acc={acc:.3f}"
        print(msg)

        if acc is not None and acc > best_acc:
            best_acc = acc
            torch.save(
                {"state_dict": model.state_dict(), "classes": CLASSES},
                args.out,
            )
            print(f"  -> сохранено в {args.out}")

    if val_loader is None:
        torch.save({"state_dict": model.state_dict(), "classes": CLASSES}, args.out)
        print(f"Сохранено в {args.out} (валидации не было — мало данных)")

    print("Готово.")


if __name__ == "__main__":
    main()
