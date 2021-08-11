# -*- coding: utf-8 -*-
"""
Transfer Learning for Computer Vision Tutorial
==============================================
**Author**: `Sasank Chilamkurthy <https://chsasank.github.io>`_
In this tutorial, you will learn how to train a convolutional neural network for
image classification using transfer learning. You can read more about the transfer
learning at `cs231n notes <https://cs231n.github.io/transfer-learning/>`__
Quoting these notes,
    In practice, very few people train an entire Convolutional Network
    from scratch (with random initialization), because it is relatively
    rare to have a dataset of sufficient size. Instead, it is common to
    pretrain a ConvNet on a very large dataset (e.g. ImageNet, which
    contains 1.2 million images with 1000 categories), and then use the
    ConvNet either as an initialization or a fixed feature extractor for
    the task of interest.
These two major transfer learning scenarios look as follows:
-  **Finetuning the convnet**: Instead of random initialization, we
   initialize the network with a pretrained network, like the one that is
   trained on imagenet 1000 dataset. Rest of the training looks as
   usual.
-  **ConvNet as fixed feature extractor**: Here, we will freeze the weights
   for all of the network except that of the final fully connected
   layer. This last fully connected layer is replaced with a new one
   with random weights and only this layer is trained.
"""
# License: BSD
# Author: Sasank Chilamkurthy

from __future__ import print_function, division

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim import lr_scheduler
import numpy as np
import torchvision
from torchvision import datasets, models, transforms
import matplotlib.pyplot as plt
import time
import os
import copy
from datetime import datetime

plt.ion()  # interactive mode

data_transforms = {
    'train': transforms.Compose([
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ]),
    'valid': transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ]),
}

# data_dir = 'data/hymenoptera_data'
data_dir = 'data/FFoCat'


def imshow(inp, title=None):
    """Imshow for Tensor."""
    inp = inp.numpy().transpose((1, 2, 0))
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    inp = std * inp + mean
    inp = np.clip(inp, 0, 1)
    plt.imshow(inp)
    if title is not None:
        plt.title(title)
    plt.pause(0.001)  # pause a bit so that plots are updated


def train_model(model, criterion, optimizer, scheduler, num_epochs=25, dropout = 0.5, batchSize = 32):
    since = time.time()

    best_model_wts = copy.deepcopy(model.state_dict())
    best_acc = 0.0

    last = 0
    train_accs = []
    valid_accs = []
    valid_losses = []
    train_losses = []

    for epoch in range(num_epochs):
        print('Epoch {}/{}'.format(epoch, num_epochs - 1))
        print('-' * 10)

        # Each epoch has a training and validation phase
        for phase in ['train', 'valid']:
            if phase == 'train':
                model.train()  # Set model to training mode
            else:
                model.eval()  # Set model to evaluate mode

            running_loss = 0.0
            running_corrects = 0

            # Iterate over data.
            for inputs, labels in dataloaders[phase]:
                inputs = inputs.to(device)
                labels = labels.to(device)

                # zero the parameter gradients
                optimizer.zero_grad()

                # forward
                # track history if only in train
                with torch.set_grad_enabled(phase == 'train'):
                    outputs = model(inputs)
                    _, preds = torch.max(outputs, 1)
                    loss = criterion(outputs, labels)

                    # backward + optimize only if in training phase
                    if phase == 'train':
                        loss.backward()
                        optimizer.step()

                # statistics
                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)
            if phase == 'train':
                scheduler.step()

            epoch_loss = running_loss / dataset_sizes[phase]
            epoch_acc = running_corrects.double() / dataset_sizes[phase]

            if phase == "train":
                train_accs.append(float("{:.4f}".format(epoch_acc)))
                train_losses.append(epoch_loss)
            else:
                valid_accs.append(float("{:.4f}".format(epoch_acc)))
                valid_losses.append(epoch_loss)

            print('{} Loss: {:.4f} Acc: {:.4f}'.format(
                phase, epoch_loss, epoch_acc), datetime.now().strftime("%H:%M:%S"))

            # deep copy the model
            if phase == 'valid' and epoch_acc > best_acc:
                bestModel = {
                    "criterion": criterion,
                    "optimizer": optimizer,
                    "DROPOUT": dropout,
                    "model_state": model.state_dict(),
                    "best_acc": best_acc
                }
                try:
                    checkpoint = torch.load('./ptFolder/50model.pth')
                    if epoch_acc < checkpoint["best_acc"]:
                        torch.save(bestModel, './ptFolder/50model.pth')
                    best_acc = epoch_acc
                    best_model_wts = copy.deepcopy(model.state_dict())
                except FileNotFoundError:
                    torch.save(bestModel, './ptFolder/resnet50model.pth')

        print()

    bestModel = {
        "criterion": criterion,
        "optimizer": optimizer,
        "Batch_Size": batchSize,
        "DROPOUT": dropout,
        "model_state": model.state_dict(),
        "best_acc": best_acc
    }
    torch.save(bestModel, './ptFolder/resnet50model' + str(batchSize).replace('.', '') + 'Epochs' + str(num_epochs) + '.pth')
    pathToImg = 'E:/Git/Food Classification/images/resnet50BatchSize' + str(batchSize).replace('.', '') + 'Epochs' + str(num_epochs) + '.png'

    plotValues(range(num_epochs), train_losses, valid_losses, train_accs, valid_accs, "loss", 'acc', pathToImg)

    time_elapsed = time.time() - since
    print('Training complete in {:.0f}m {:.0f}s'.format(
        time_elapsed // 60, time_elapsed % 60))
    print('Best valid Acc: {:4f}'.format(best_acc))

    # load best model weights
    model.load_state_dict(best_model_wts)
    return model


def visualize_model(model, dataloaders, device, class_names, num_images=6):
    """
    Function to visualize the model
    """
    was_training = model.training
    model.eval()
    images_so_far = 0
    fig = plt.figure()

    with torch.no_grad():
        for i, (inputs, labels) in enumerate(dataloaders['valid']):
            inputs = inputs.to(device)
            labels = labels.to(device)

            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)

            for j in range(inputs.size()[0]):
                images_so_far += 1
                ax = plt.subplot(num_images // 2, 2, images_so_far)
                ax.axis('off')
                ax.set_title('predicted: {}'.format(class_names[preds[j]]))
                imshow(inputs.cpu().data[j])

                if images_so_far == num_images:
                    model.train(mode=was_training)
                    return
        model.train(mode=was_training)


def plotValues(rangePlot, trainLossPlot, validLossPlot, trainAccPlot, validAccPlot, label1Plot, label2Plot,
               pathImg):
    """
    Function that plots the accuracy and loss for different values
    """
    fig, axs = plt.subplots(2)
    axs[0].plot(rangePlot, trainLossPlot, 'g', label='Training ' + label1Plot)
    axs[0].plot(rangePlot, validLossPlot, 'b', label='validation ' + label1Plot)
    title = 'Training and Validation ' + label1Plot
    axs[0].set_title(title)
    axs[0].set_xlabel('Epochs')
    axs[0].set_ylabel(label1Plot)
    axs[0].legend()

    axs[1].plot(rangePlot, trainAccPlot, 'r', label='Training ' + label2Plot)
    axs[1].plot(rangePlot, validAccPlot, 'y', label='validation ' + label2Plot)
    axs[1].set_title('Training and Validation ' + label2Plot)
    axs[1].set_xlabel('Epochs')
    axs[1].set_ylabel(label2Plot)
    axs[1].legend()

    # plt.show()
    plt.xticks(rangePlot)
    fig.tight_layout()
    plt.savefig(pathImg)
    plt.close()

