"""Caricamento delle immagini e suddivisione train / validation / test."""

from pathlib import Path

import torch
from PIL import ImageFile
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

# Alcune immagini di FFoCat sono troncate: senza questa opzione PIL solleva un errore.
ImageFile.LOAD_TRUNCATED_IMAGES = True

IMAGE_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

TRAIN_TRANSFORM = transforms.Compose([
    transforms.Resize(IMAGE_SIZE),
    transforms.RandomRotation(5),
    transforms.RandomHorizontalFlip(0.5),
    transforms.RandomCrop(IMAGE_SIZE, padding=10),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])

EVAL_TRANSFORM = transforms.Compose([
    transforms.Resize(IMAGE_SIZE),
    transforms.CenterCrop(IMAGE_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])


def train_valid_loaders(data_dir, batch_size, valid_ratio=0.1, seed=42, workers=0):
    """Divide `data_dir/train` in training e validation. Restituisce (train, valid, classi)."""
    train_dir = Path(data_dir) / "train"
    # Stessa cartella letta due volte: l'augmentation vale solo per il training.
    augmented = datasets.ImageFolder(train_dir, TRAIN_TRANSFORM)
    plain = datasets.ImageFolder(train_dir, EVAL_TRANSFORM)

    generator = torch.Generator().manual_seed(seed)
    order = torch.randperm(len(plain), generator=generator).tolist()
    n_valid = max(1, round(len(order) * valid_ratio))
    valid_idx, train_idx = order[:n_valid], order[n_valid:]
    if not train_idx:
        raise ValueError(f"Troppe poche immagini in {train_dir}: servono almeno 2 file.")

    train = DataLoader(Subset(augmented, train_idx), batch_size, shuffle=True,
                       num_workers=workers, generator=generator)
    valid = DataLoader(Subset(plain, valid_idx), batch_size, num_workers=workers)
    return train, valid, plain.classes


def test_loader(data_dir, batch_size, classes, workers=0):
    """Carica `data_dir/test`, verificando che le classi siano quelle del modello."""
    dataset = datasets.ImageFolder(Path(data_dir) / "test", EVAL_TRANSFORM)
    if dataset.classes != list(classes):
        raise ValueError(
            f"Le classi del test {dataset.classes} non coincidono con quelle del modello {list(classes)}."
        )
    return DataLoader(dataset, batch_size, num_workers=workers)
