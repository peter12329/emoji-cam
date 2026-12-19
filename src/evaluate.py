from pathlib import Path
import torch
from get_gesture_dataloaders import get_dataloaders
from model import build_model

MODEL_PATH = Path("models/gesture.pt")


def load_model(path, device):
    checkpoint = torch.load(path, map_location=device)
    classes = checkpoint["classes"]

    model = build_model(num_classes=len(classes)).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, classes


def collect_predictions(model, loader, device):
    all_preds, all_labels = [], []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            preds = model(images).argmax(dim=1).cpu()
            all_preds.append(preds)
            all_labels.append(labels)

    return torch.cat(all_preds), torch.cat(all_labels)

def make_confusion_matrix(preds, labels, num_classes):
    matrix = torch.zeros(num_classes, num_classes, dtype=torch.int64)
    for true, pred in zip(labels, preds):
        matrix[true, pred] += 1
    return matrix

def print_report(matrix, classes):
    width = max(len(name) for name in classes) + 2

    print("\nConfusion matrix (rows = true, columns = predicted)")
    print(" " * width + "".join(f"{name[:7]:>8}" for name in classes))

    for i, name in enumerate(classes):
        row = "".join(f"{matrix[i,j].item():>8}" for j in range(len(classes)))
        print(f"{name:<{width}}{row}")

    print("\nAccuracy per gesture")

    for i, name in enumerate(classes):
        total = matrix[i].sum().item()
        correct = matrix[i].sum().item()
        correct = matrix[i, i].item()
        print(f"{name:<{width}}{correct / total:.3f}  ({correct}/{total})")


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    _, _, test_loader, data_classes = get_dataloaders()
    model, classes = load_model(MODEL_PATH, device)

    # The data folders must match what the model was trained on
    assert classes == data_classes, f"Class mismatch: {classes} vs {data_classes}"

    preds, labels = collect_predictions(model, test_loader, device)
    accuracy = (preds == labels).float().mean().item()
    print(f"Test accuracy: {accuracy:.3f}")

    matrix = make_confusion_matrix(preds, labels, len(classes))
    print_report(matrix, classes)


if __name__ == "__main__":
    main()
