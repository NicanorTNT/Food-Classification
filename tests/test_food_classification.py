from pathlib import Path

import pytest
import torch
from PIL import Image

from food_classification.__main__ import main
from food_classification.data import EVAL_TRANSFORM, TRAIN_TRANSFORM, test_loader, train_valid_loaders
from food_classification.engine import run_epoch
from food_classification.model import build_model, load_checkpoint, save_checkpoint
from food_classification.report import load_results

test_loader.__test__ = False  # è una funzione del progetto, non un test

ROOT = Path(__file__).resolve().parent.parent
COLORS = {"carote": (230, 120, 30), "pasta": (240, 220, 150), "zuppa": (90, 160, 60)}


@pytest.fixture
def data_dir(tmp_path):
    """Dataset finto: tre classi di immagini a tinta unita."""
    for split, count in (("train", 10), ("test", 3)):
        for name, color in COLORS.items():
            folder = tmp_path / split / name
            folder.mkdir(parents=True)
            for i in range(count):
                Image.new("RGB", (240, 230), tuple(c - i for c in color)).save(folder / f"{i}.png")
    return tmp_path


def test_split_is_disjoint_complete_and_reproducible(data_dir):
    train, valid, classes = train_valid_loaders(data_dir, batch_size=4)
    again, _, _ = train_valid_loaders(data_dir, batch_size=4)
    assert classes == sorted(COLORS)
    assert (len(train.dataset), len(valid.dataset)) == (27, 3)
    assert set(train.dataset.indices).isdisjoint(valid.dataset.indices)
    assert train.dataset.indices == again.dataset.indices


def test_augmentation_only_on_training(data_dir):
    train, valid, _ = train_valid_loaders(data_dir, batch_size=4)
    assert train.dataset.dataset.transform is TRAIN_TRANSFORM
    assert valid.dataset.dataset.transform is EVAL_TRANSFORM


def test_test_set_with_different_classes_is_rejected(data_dir):
    with pytest.raises(ValueError, match="non coincidono"):
        test_loader(data_dir, 4, ["altro"])


def test_checkpoint_restores_every_layer(tmp_path):
    """Il vecchio codice perdeva l'ultimo livello senza segnalarlo."""
    model = build_model("resnet18", 3, pretrained=False).eval()
    save_checkpoint(tmp_path / "m.pt", model, "resnet18", list("abc"))
    restored, classes = load_checkpoint(tmp_path / "m.pt")
    x = torch.rand(2, 3, 224, 224)
    assert classes == list("abc")
    assert torch.equal(model(x), restored.eval()(x))


def test_incompatible_checkpoint_raises(tmp_path):
    model = build_model("resnet18", 3, pretrained=False)
    save_checkpoint(tmp_path / "m.pt", model, "resnet18", list("abcd"))
    with pytest.raises(RuntimeError, match="size mismatch"):
        load_checkpoint(tmp_path / "m.pt")


def test_metrics_are_weighted_by_image():
    """Batch da 3 (tutti giusti) e da 1 (sbagliato): 75%, non la media dei batch (50%)."""
    def batch(labels):
        return torch.eye(6)[[0] * len(labels)], torch.tensor(labels)

    stats = run_epoch(torch.nn.Identity(), [batch([0, 0, 0]), batch([5])], "cpu")
    assert stats["top1"] == 0.75


def test_train_then_evaluate_from_command_line(data_dir, tmp_path, capsys):
    out = tmp_path / "run"
    shared = ["--data", str(data_dir), "--batch-size", "8", "--device", "cpu"]
    main(["train", *shared, "--arch", "resnet18", "--epochs", "1", "--no-pretrained", "--out", str(out)])
    main(["evaluate", str(out / "model.pt"), *shared])
    assert (out / "history.json").exists() and (out / "confusion_matrix.png").exists()
    assert "accuracy" in capsys.readouterr().out


def test_original_results():
    tests, epochs = load_results(ROOT / "results" / "logs")
    assert len(tests) == 28 and len(epochs) == 320
    best = tests.loc[tests["test_top1"].idxmax()]
    assert (best["model"], best["experiment"], best["test_top1"]) == ("ResNet50", "Batch 8", 86.42)
    assert set(tests.loc[tests["experiment"] == "20 epoche", "epochs"]) == {20}
