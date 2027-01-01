"""Tabella e grafici a partire dai log originali degli esperimenti del 2021."""

import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

# file di log -> (etichetta, batch size, ottimizzatore)
EXPERIMENTS = {
    "batch_8": ("Batch 8", 8, "Adam"),
    "batch_16": ("Batch 16", 16, "Adam"),
    "batch_32": ("Batch 32", 32, "Adam"),
    "batch_64": ("Batch 64", 64, "Adam"),
    "batch_128": ("Batch 128", 128, "Adam"),
    "epochs_20": ("20 epoche", 8, "Adam"),
    "sgd": ("SGD", 8, "SGD"),
}
TEST_IMAGES = 743
COLORS = ["#9ecae1", "#4292c6", "#08519c", "#f28e2b"]

_METRICS = re.compile(r"(Train|Valid|Test) Loss:\s*([\d.]+).*?@1:\s*([\d.]+)%.*?@5:\s*([\d.]+)%")


def parse_log(path):
    """Legge un log e restituisce (righe per epoca, righe di test)."""
    epochs, tests, model, epoch, train = [], [], None, 0, None
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.startswith("!"):
            model, epoch = f"ResNet{line.split()[1]}", 0
        elif line.startswith("Epoch:"):
            epoch = int(line.split()[1])
        elif match := _METRICS.search(line):
            phase = match[1]
            loss, top1, top5 = float(match[2]), float(match[3]), float(match[4])
            if phase == "Train":
                train = (loss, top1)
            elif phase == "Valid":
                epochs.append({"model": model, "epoch": epoch, "train_loss": train[0], "train_top1": train[1],
                               "valid_loss": loss, "valid_top1": top1})
            else:
                tests.append({"model": model, "epochs": epoch, "test_loss": loss,
                              "test_top1": top1, "test_top5": top5})
    return epochs, tests


def load_results(log_dir):
    """Unisce tutti i log. Restituisce (tabella dei test, tabella delle epoche)."""
    tests, epochs = [], []
    for name, (label, batch_size, optimizer) in EXPERIMENTS.items():
        epoch_rows, test_rows = parse_log(Path(log_dir) / f"{name}.txt")
        info = {"experiment": label, "batch_size": batch_size, "optimizer": optimizer}
        tests += [{**info, **row} for row in test_rows]
        epochs += [{**info, **row} for row in epoch_rows]
    return pd.DataFrame(tests), pd.DataFrame(epochs)


def plot_test_accuracy(tests, path):
    table = tests.pivot(index="experiment", columns="model", values="test_top1")
    table = table.loc[[e[0] for e in EXPERIMENTS.values()], ["ResNet18", "ResNet34", "ResNet50", "ResNet101"]]
    # Intervallo di confidenza al 95% (approssimazione normale) sulle immagini di test.
    share = table / 100
    error = 196 * (share * (1 - share) / TEST_IMAGES) ** 0.5

    ax = table.plot.bar(yerr=error, color=COLORS, width=0.8, figsize=(10, 5), rot=0,
                        error_kw={"elinewidth": 0.8, "ecolor": "#555555"})
    ax.set(ylim=(70, 92), xlabel="", ylabel="Accuratezza sul test (%)",
           title="ResNet18 resta indietro; tra le altre le differenze sono piccole")
    ax.text(0, -0.13, f"Barre di errore: intervallo al 95% su {TEST_IMAGES} immagini. L'asse parte da 70%.",
            transform=ax.transAxes, fontsize=9, color="#555555")
    ax.legend(title="", ncols=4, loc="upper center", frameon=False)
    _finish(ax.figure, path)


def plot_learning_curves(epochs, path):
    runs = epochs[epochs["experiment"] == "20 epoche"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    run = runs[runs["model"] == "ResNet50"]
    for ax, metric, label in ((axes[0], "loss", "Loss"), (axes[1], "top1", "Accuratezza (%)")):
        ax.plot(run["epoch"], run[f"train_{metric}"], color=COLORS[2], label="Training")
        ax.plot(run["epoch"], run[f"valid_{metric}"], color=COLORS[3], label="Validation")
        ax.set(xlabel="Epoca", ylabel=label, xticks=range(2, 21, 2))
    axes[0].legend(frameon=False)
    fig.suptitle("ResNet50, batch 8, 20 epoche")
    _finish(fig, path)


def _finish(fig, path):
    for ax in fig.axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.3)
        ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def build_report(results_dir):
    results_dir = Path(results_dir)
    tests, epochs = load_results(results_dir / "logs")
    tests.to_csv(results_dir / "summary.csv", index=False, lineterminator="\n")
    plot_test_accuracy(tests, results_dir / "test_accuracy.png")
    plot_learning_curves(epochs, results_dir / "learning_curves.png")
    return tests
