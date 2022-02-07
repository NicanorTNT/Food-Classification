from __future__ import print_function, division

import os
import time
import copy
import torch
import torchvision
import numpy as np
import torch.nn as nn
from PIL import ImageFile
import torch.optim as optim
from datetime import datetime
import matplotlib.pyplot as plt
from torch.optim import lr_scheduler
from torchvision import datasets, models, transforms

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
data_dir = 'E:/Git/Food-Classification/data/FFoCat'


def imshow(inp, title=None, wait=True):
    inp = inp.numpy().transpose((1, 2, 0))
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    inp = std * inp + mean
    inp = np.clip(inp, 0, 1)

    plt.imshow(inp)

    if title is not None:
        plt.title(title)

    if wait:
        plt.pause(0.001)  # pause a bit so that plots are updated
    else:
        plt.pause(10)


def train_model(model, criterion, optimizer, scheduler, device, dataloaders, dataset_sizes, modelString, num_epochs=20,
                dropout=0.5, batchSize=32, optimizerString='SVG'):
    since = time.time()

    best_model_wts = copy.deepcopy(model.state_dict())
    best_acc = 0.0

    # last = 0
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
                    checkpoint = torch.load('./ptFolder/foodClassification.pth')
                    if epoch_acc < checkpoint["best_acc"]:
                        torch.save(bestModel, './ptFolder/foodClassification.pth')
                    best_acc = epoch_acc
                    best_model_wts = copy.deepcopy(model.state_dict())
                except FileNotFoundError:
                    torch.save(bestModel, './ptFolder/foodClassification.pth')

        print()

    bestModel = {
        "criterion": criterion,
        "optimizer": optimizer,
        "Batch_Size": batchSize,
        "DROPOUT": dropout,
        "model_state": model.state_dict(),
        "best_acc": best_acc
    }
    torch.save(bestModel, './ptFolder/' + modelString + str(batchSize).replace('.', '') + 'Epochs' + str(
        num_epochs) + optimizerString + '.pth')
    pathToImg = 'E:/Git/Food-Classification/images/' + modelString + str(batchSize).replace('.', '') + 'Epochs' + str(
        num_epochs) + optimizerString + '.png'

    plotValues(range(num_epochs), train_losses, valid_losses, train_accs, valid_accs, "loss", 'acc', pathToImg)

    time_elapsed = time.time() - since
    print('Training complete in {:.0f}m {:.0f}s'.format(
        time_elapsed // 60, time_elapsed % 60))
    print('Best valid Acc: {:4f}'.format(best_acc))

    # load best model weights
    model.load_state_dict(best_model_wts)
    return model


def visualize_model(model, device, dataloaders, class_names, num_images=6):
    was_training = model.training
    # model.eval()
    images_so_far = 0

    if torch.cuda.is_available():
        model.cuda()
    # fig = plt.figure()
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
                print(preds, j)
                print(preds.data[j].item(), len(class_names))
                ax.set_title('predicted: {}'.format(class_names[preds.data[j].item()]))
                imshow(inputs.cpu().data[j])

                if images_so_far == num_images:
                    print("qui")
                    model.train(mode=was_training)
                    return
        model.train(mode=was_training)


def plotValues(rangePlot, trainLossPlot, validLossPlot, trainAccPlot, validAccPlot, label1Plot, label2Plot,
               pathImg):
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


def train_models_base():
    image_datasets = {x: datasets.ImageFolder(os.path.join(data_dir, x), data_transforms[x]) for x in
                      ['train', 'valid']}

    for i in ['resnet101']:
        print('------------------------------------------------------------------------')
        print(i)
        dataloaders = {x: torch.utils.data.DataLoader(image_datasets[x], batch_size=32,
                                                      shuffle=True, num_workers=8)
                       for x in ['train', 'valid']}
        dataset_sizes = {x: len(image_datasets[x]) for x in ['train', 'valid']}

        class_names = image_datasets['train'].classes

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if '18' in i:
            model_ft = models.resnet18(pretrained=True)  # Pretrained model since is difficult to start from 0
        elif '34' in i:
            model_ft = models.resnet34(pretrained=True)  # Pretrained model since is difficult to start from 0
        elif '50' in i:
            model_ft = models.resnet50(pretrained=True)  # Pretrained model since is difficult to start from 0
        else:
            model_ft = models.resnet101(pretrained=True)  # Pretrained model since is difficult to start from 0

        # num_ftrs = model_ft.fc.in_features

        model_ft.fc = nn.Sequential(
            nn.Linear(model_ft.fc.in_features, len(class_names)))

        model_ft = model_ft.to(device)

        criterion = nn.CrossEntropyLoss()

        optimizer_ft = optim.SGD(model_ft.parameters(), lr=0.001, momentum=0.9)

        exp_lr_scheduler = lr_scheduler.StepLR(optimizer_ft, step_size=7, gamma=0.1)

        train_model(model=model_ft, criterion=criterion, optimizer=optimizer_ft, scheduler=exp_lr_scheduler,
                    device=device, dataloaders=dataloaders, dataset_sizes=dataset_sizes, modelString=i)


def train_batch_size(batchs):
    image_datasets = {x: datasets.ImageFolder(os.path.join(data_dir, x), data_transforms[x]) for x in
                      ['train', 'valid']}

    for i in batchs:
        print('------------------------------------------------------------------------')
        print(i)
        dataloaders = {x: torch.utils.data.DataLoader(image_datasets[x], batch_size=i,
                                                      shuffle=True, num_workers=8)
                       for x in ['train', 'valid']}
        dataset_sizes = {x: len(image_datasets[x]) for x in ['train', 'valid']}
        class_names = image_datasets['train'].classes

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model_ft = models.resnet50(pretrained=True)  # Pretrained model since is difficult to start from 0

        # num_ftrs = model_ft.fc.in_features

        model_ft.fc = nn.Sequential(
            nn.Linear(model_ft.fc.in_features, len(class_names)))

        model_ft = model_ft.to(device)

        criterion = nn.CrossEntropyLoss()

        optimizer_ft = optim.SGD(model_ft.parameters(), lr=0.001, momentum=0.9)

        exp_lr_scheduler = lr_scheduler.StepLR(optimizer_ft, step_size=7, gamma=0.1)

        train_model(model=model_ft, criterion=criterion, optimizer=optimizer_ft, scheduler=exp_lr_scheduler,
                    device=device, dataloaders=dataloaders, dataset_sizes=dataset_sizes,
                    modelString='resnet50', batchSize=i)


def train_optimizer():
    image_datasets = {x: datasets.ImageFolder(os.path.join(data_dir, x), data_transforms[x]) for x in
                      ['train', 'valid']}

    for i in ['Adam']:
        print('------------------------------------------------------------------------')
        print(i)
        dataloaders = {x: torch.utils.data.DataLoader(image_datasets[x], batch_size=8, shuffle=True, num_workers=8)
                       for x in ['train', 'valid']}
        dataset_sizes = {x: len(image_datasets[x]) for x in ['train', 'valid']}
        class_names = image_datasets['train'].classes

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model_ft = models.resnet50(pretrained=True)  # Pretrained model since is difficult to start from 0

        # num_ftrs = model_ft.fc.in_features

        model_ft.fc = nn.Sequential(
            nn.Linear(model_ft.fc.in_features, len(class_names)))

        model_ft = model_ft.to(device)

        criterion = nn.CrossEntropyLoss()

        if i == 'SGD':
            optimizer_ft = optim.SGD(model_ft.parameters(), lr=0.001, momentum=0.9)
        else:
            optimizer_ft = optim.Adam(model_ft.parameters())

        exp_lr_scheduler = lr_scheduler.StepLR(optimizer_ft, step_size=7, gamma=0.1)

        train_model(model=model_ft, criterion=criterion, optimizer=optimizer_ft, scheduler=exp_lr_scheduler,
                    device=device, dataloaders=dataloaders, dataset_sizes=dataset_sizes,
                    modelString='resnet50', batchSize=8, optimizerString=i, num_epochs=10)


def show_examples_classes():
    image_datasets = {x: datasets.ImageFolder(os.path.join(data_dir, x), data_transforms[x]) for x in
                      ['train', 'valid']}

    dataloaders = {x: torch.utils.data.DataLoader(image_datasets[x], batch_size=8, shuffle=True, num_workers=8)
                   for x in ['train', 'valid']}

    inputs, classes = next(iter(dataloaders['train']))

    # Make a grid from batch
    out = torchvision.utils.make_grid(inputs)
    class_names = image_datasets['train'].classes
    # print(image_datasets['train'])
    images_so_far = 0

    # for j in range(inputs.size()[0]):
    #     images_so_far += 1
    #     ax = plt.subplot(6 // 2, 2, images_so_far)
    #     ax.axis('off')
    #     imshow(inputs.cpu().data[j])
    #
    #     if images_so_far == 6:
    #         imshow(inputs.cpu().data[j], wait=False)
    #         print("qui")
    #
    #         # model.train(mode=was_training)
    #         break

    print(out)

    imshow(out, title=[class_names[x] for x in classes])
    plt.ioff()
    plt.show()


def load_best(resnet='', epochs='', optimizer=''):
    if resnet == 'resnet18':
        model = models.resnet18(pretrained=True)
    elif resnet == 'resnet34':
        model = models.resnet34(pretrained=True)
    elif resnet == 'resnet50':
        model = models.resnet50()
    else:
        model = models.resnet101(pretrained=True)

    modelString = resnet + epochs + 'Epochs20' + optimizer + '.pth'
    print('E:/Git/Food-Classification/ptFolder/' + modelString)
    model.load_state_dict(torch.load('E:/Git/Food-Classification/ptFolder/' + modelString)['model_state'], strict=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    image_datasets = {x: datasets.ImageFolder(os.path.join(data_dir, x), data_transforms[x]) for x in
                      ['train', 'valid']}
    dataloaders = {x: torch.utils.data.DataLoader(image_datasets[x], batch_size=8, shuffle=True, num_workers=8)
                   for x in ['train', 'valid']}

    test_iterator = dataloaders['valid']

    class_names = image_datasets['train'].classes
    # visualize_model(model=model, device=device, dataloaders=dataloaders, class_names=class_names, num_images=6)

    print("qui")

    images, labels, probs = get_predictions(model, test_iterator, device)

    pred_labels = torch.argmax(probs, 1)

    corrects = torch.eq(labels, pred_labels)

    incorrect_examples = []

    for image, label, prob, correct in zip(images, labels, probs, corrects):
        if not correct:
            incorrect_examples.append((image, label, prob))

    incorrect_examples.sort(reverse=True, key=lambda x: torch.max(x[2], dim=0).values)

    N_IMAGES = 36

    plot_most_incorrect(incorrect_examples, class_names, N_IMAGES)


def plot_most_incorrect(incorrect, classes, n_images, normalize=True):
    rows = int(np.sqrt(n_images))
    cols = int(np.sqrt(n_images))

    fig = plt.figure(figsize=(25, 20))

    for i in range(rows * cols):

        ax = fig.add_subplot(rows, cols, i + 1)

        image, true_label, probs = incorrect[i]
        image = image.permute(1, 2, 0)
        true_prob = probs[true_label]
        incorrect_prob, incorrect_label = torch.max(probs, dim=0)
        true_class = classes[true_label]
        print(incorrect_label)
        incorrect_class = classes[incorrect_label]

        if normalize:
            image = normalize_image(image)

        ax.imshow(image.cpu().numpy())
        ax.set_title(f'true label: {true_class} ({true_prob:.3f})\n' \
                     f'pred label: {incorrect_class} ({incorrect_prob:.3f})')
        ax.axis('off')

    fig.subplots_adjust(hspace=0.4)


def get_predictions(model, iterator, device):
    import torch.nn.functional as F
    model.eval()
    if torch.cuda.is_available():
        model.cuda()
    images = []
    labels = []
    probs = []

    with torch.no_grad():
        for (x, y) in iterator:
            x = x.to(device)

            y_pred = model(x)

            y_prob = F.softmax(y_pred, dim=-1)
            top_pred = y_prob.argmax(1, keepdim=True)

            images.append(x.cpu())
            labels.append(y.cpu())
            probs.append(y_prob.cpu())

    images = torch.cat(images, dim=0)
    labels = torch.cat(labels, dim=0)
    probs = torch.cat(probs, dim=0)

    return images, labels, probs


if __name__ == '__main__':
    ImageFile.LOAD_TRUNCATED_IMAGES = True
    now = datetime.now()
    current_time_start = now.strftime("%H:%M:%S")
    print("Current Time =", current_time_start)
    print(torch.cuda.is_available(), torch.cuda.get_device_name(0))

    # train_models_base()  # Try different models
    # train_batch_size([8, 16, 32, 64, 128])
    # train_optimizer()

    # show_examples_classes()
    load_best(resnet='resnet50', epochs='8', optimizer='Adam')

    current_time = datetime.now().strftime("%H:%M:%S")
    print("Current Time =", current_time, current_time_start)
