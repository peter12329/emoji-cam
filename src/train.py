import torch
import torch.nn as nn
import torch.optim as optim
from model import build_model
from get_gesture_dataloaders import get_dataloaders

from pathlib import Path
MODEL_PATH = Path("models/gesture.pt")

EPOCHS = 20
LEARNING_RATE = 0.0003
BATCH_SIZE = 32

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

        total_loss += loss.item() * images.size(0)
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
     print("Using device:", device)

     train_loader, val_loader, test_loader, classes = get_dataloaders(
          batch_size = BATCH_SIZE
     )
     print("Classes:", classes)

     model = build_model(num_classes = len(classes)).to(device)
     loss_fn = nn.CrossEntropyLoss()
     optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

     best_val_acc = 0.0

     for epoch in range (1, EPOCHS + 1):
          train_loss, train_acc = train_one_epoch(
          model, train_loader, loss_fn, optimizer, device
          )
          val_loss, val_acc = evaluate(model, val_loader, loss_fn, device)

          print(
          f"Epoch {epoch}/{EPOCHS} | "
          f"train loss {train_loss:.2f}, acc {train_acc:.3f} | "
          f"val loss {val_loss:.2f}, acc {val_acc:.3f}"
          )

     if (val_acc > best_val_acc or
          (val_acc == best_val_acc and val_loss < best_val_loss)):

          best_val_acc = val_acc
          best_val_loss = float("inf")

          MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

          torch.save(
               {"model_state": model.state_dict(), "classes": classes},
               MODEL_PATH,
          )

          print(
               f"  Saved best model "
               f"(val acc {val_acc:.3f}, val loss {val_loss:.4f})"
          )

     print("Best validation accuracy:", round(best_val_acc, 3))


if __name__ == "__main__":
    main()