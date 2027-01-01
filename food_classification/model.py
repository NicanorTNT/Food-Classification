"""Creazione, salvataggio e caricamento delle ResNet."""

import torch
from torch import nn
from torchvision import models

ARCHITECTURES = ("resnet18", "resnet34", "resnet50", "resnet101")


def build_model(arch, num_classes, pretrained=True):
    """ResNet (pesi ImageNet V1, come nel 2021) con l'ultimo livello adattato alle classi."""
    if arch not in ARCHITECTURES:
        raise ValueError(f"Architettura sconosciuta: {arch}. Scegli tra {', '.join(ARCHITECTURES)}.")
    model = models.get_model(arch, weights="IMAGENET1K_V1" if pretrained else None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def parameter_groups(model, lr):
    """Learning rate più bassi per i livelli vicini all'input (discriminative fine-tuning)."""
    divisors = {"conv1": 10, "bn1": 10, "layer1": 8, "layer2": 6, "layer3": 4, "layer4": 2, "fc": 1}
    return [{"params": getattr(model, name).parameters(), "lr": lr / d} for name, d in divisors.items()]


def save_checkpoint(path, model, arch, classes):
    torch.save({"arch": arch, "classes": list(classes), "state_dict": model.state_dict()}, path)


def load_checkpoint(path, device="cpu"):
    """Ricrea il modello salvato. Restituisce (modello, classi).

    Il caricamento è volutamente "strict": se un livello non corrisponde, ultimo compreso,
    si ottiene un errore invece di un modello che predice a caso.
    """
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model = build_model(checkpoint["arch"], len(checkpoint["classes"]), pretrained=False)
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device), checkpoint["classes"]
