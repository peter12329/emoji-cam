import torch
import torch.nn as nn
import torch.optim as optim
from dataset import get_dataloaders
from model import build_model

EPOCHS = 10
LEARNING_RATE = 0.001
BATCH_SIZE = 64

def train_one_epoch(model, loader, loss_fn, optimizer, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()              # clear old gradients
        outputs = model(images)            # forward pass
        loss = loss_fn(outputs, labels)    # how wrong are we?
        loss.backward()                    # backpropagation
        optimizer.step()                   # update the weights

        total_loss += loss.item() * image.size(0)
        correct += (outputs.argmax(dim=1) == labels).sum().item()
        total += images.size(0)

    return total_loss / total, correct / total

def evaluate(model, loader, loss_fn, device):

    model.eval()
    total_loss, correct, total = 0.0, 0, 0

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = loss_fn(outputs, labels)

            total_loss += loss.item() * images.size(0)
            correct += (outputs.argmax(dim=1) == labels).sum().item()
            total += images.size(0)

    return total_loss / total, correct / total

def main():
        device = "cuda" if torch.cuda.is_available() else "cpu"
