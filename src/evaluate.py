from pathlib import Path
import torch
from dataset import get_dataloaders
from model import build_model

MODEL_PATH = Path("models/emojicam.pt")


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