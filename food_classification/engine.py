"""Addestramento e valutazione."""

import random

import numpy as np
import torch
from torch import nn, optim

from .model import parameter_groups, save_checkpoint


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def run_epoch(model, loader, device, optimizer=None, scheduler=None):
    """Un passaggio sui dati: addestra se c'è un optimizer, altrimenti valuta soltanto.

    Le medie sono pesate sul numero di immagini, quindi non dipendono dal batch size.
    """
    training = optimizer is not None
    criterion = nn.CrossEntropyLoss()
    model.train(training)
    loss_sum = top1 = top5 = seen = 0

    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            loss = criterion(logits, labels)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                scheduler.step()

            best = logits.topk(min(5, logits.shape[1]), dim=1).indices
            hits = best == labels.unsqueeze(1)
            loss_sum += loss.item() * len(labels)
            top1 += hits[:, 0].sum().item()
            top5 += hits.any(dim=1).sum().item()
            seen += len(labels)

    return {"loss": loss_sum / seen, "top1": top1 / seen, "top5": top5 / seen}


def fit(model, train, valid, device, *, arch, classes, checkpoint, epochs=10, lr=1e-3, optimizer="adam"):
    """Fine-tuning con One Cycle. Salva il modello con la validation loss più bassa."""
    model.to(device)
    groups = parameter_groups(model, lr)
    opt = optim.Adam(groups) if optimizer == "adam" else optim.SGD(groups, momentum=0.9)
    scheduler = optim.lr_scheduler.OneCycleLR(
        opt, max_lr=[g["lr"] for g in groups], total_steps=epochs * len(train))

    history, best_loss = [], float("inf")
    for epoch in range(1, epochs + 1):
        train_stats = run_epoch(model, train, device, opt, scheduler)
        valid_stats = run_epoch(model, valid, device)
        history.append({"epoch": epoch,
                        **{f"train_{k}": v for k, v in train_stats.items()},
                        **{f"valid_{k}": v for k, v in valid_stats.items()}})
        print(f"Epoca {epoch:02}/{epochs} | "
              f"train loss {train_stats['loss']:.3f} acc {train_stats['top1']:.2%} | "
              f"valid loss {valid_stats['loss']:.3f} acc {valid_stats['top1']:.2%}")
        if valid_stats["loss"] < best_loss:
            best_loss = valid_stats["loss"]
            save_checkpoint(checkpoint, model, arch, classes)
    if best_loss == float("inf"):
        raise RuntimeError("La validation loss non è mai un numero valido: prova un learning rate più basso.")
    return history


@torch.no_grad()
def predict(model, loader, device):
    """Restituisce (etichette vere, etichette predette) come liste di indici."""
    model.eval()
    truth, predicted = [], []
    for images, labels in loader:
        predicted += model(images.to(device)).argmax(dim=1).tolist()
        truth += labels.tolist()
    return truth, predicted
