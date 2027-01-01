"""Interfaccia a riga di comando: python -m food_classification --help"""

import argparse
import json
from pathlib import Path


def parse_args(argv=None):
    parser = argparse.ArgumentParser(prog="python -m food_classification", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--data", type=Path, default=Path("data"), help="cartella con train/ e test/")
    common.add_argument("--batch-size", type=int, default=8)
    common.add_argument("--workers", type=int, default=0, help="processi per caricare le immagini")
    common.add_argument("--device", help="cpu o cuda (predefinito: cuda se disponibile)")

    train = commands.add_parser("train", parents=[common], help="addestra una ResNet")
    train.add_argument("--arch", default="resnet50", choices=["resnet18", "resnet34", "resnet50", "resnet101"])
    train.add_argument("--epochs", type=int, default=10)
    train.add_argument("--lr", type=float, default=1e-3)
    train.add_argument("--optimizer", default="adam", choices=["adam", "sgd"])
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--no-pretrained", action="store_true", help="parte da pesi casuali")
    train.add_argument("--out", type=Path, default=Path("runs/latest"), help="cartella di output")

    evaluate = commands.add_parser("evaluate", parents=[common], help="valuta un modello sul test set")
    evaluate.add_argument("checkpoint", type=Path)

    report = commands.add_parser("report", help="rigenera tabella e grafici dai log del 2021")
    report.add_argument("--results", type=Path, default=Path("results"))
    return parser.parse_args(argv)


def train_command(args, device):
    from .data import train_valid_loaders
    from .engine import fit, set_seed
    from .model import build_model

    set_seed(args.seed)
    train, valid, classes = train_valid_loaders(args.data, args.batch_size, seed=args.seed, workers=args.workers)
    print(f"{len(train.dataset)} immagini di training, {len(valid.dataset)} di validation, "
          f"{len(classes)} classi, device {device}")
    args.out.mkdir(parents=True, exist_ok=True)
    model = build_model(args.arch, len(classes), pretrained=not args.no_pretrained)
    history = fit(model, train, valid, device, arch=args.arch, classes=classes, checkpoint=args.out / "model.pt",
                  epochs=args.epochs, lr=args.lr, optimizer=args.optimizer)
    (args.out / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"Modello migliore salvato in {args.out / 'model.pt'}")


def evaluate_command(args, device):
    import matplotlib
    matplotlib.use("Agg")
    from sklearn.metrics import ConfusionMatrixDisplay, classification_report

    from .data import test_loader
    from .engine import predict
    from .model import load_checkpoint

    model, classes = load_checkpoint(args.checkpoint, device)
    truth, predicted = predict(model, test_loader(args.data, args.batch_size, classes, args.workers), device)
    labels = range(len(classes))
    print(classification_report(truth, predicted, labels=labels, target_names=classes, digits=3, zero_division=0))

    display = ConfusionMatrixDisplay.from_predictions(
        truth, predicted, labels=labels, display_labels=classes, xticks_rotation="vertical", cmap="Blues")
    display.figure_.set_size_inches(9, 9)
    path = args.checkpoint.with_name("confusion_matrix.png")
    display.figure_.savefig(path, dpi=150, bbox_inches="tight")
    print(f"Matrice di confusione salvata in {path}")


def main(argv=None):
    args = parse_args(argv)
    if args.command == "report":
        from .report import build_report
        print(build_report(args.results).to_string(index=False))
        return

    import torch
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    (train_command if args.command == "train" else evaluate_command)(args, device)


if __name__ == "__main__":
    main()
