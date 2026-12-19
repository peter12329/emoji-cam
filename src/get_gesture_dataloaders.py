import torch
from pathlib import Path
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

DATA_DIR = Path(__file__).resolve().parent.parent / "data_gestures"

def get_transforms():
    train_transform = transforms.Compose([
        transforms.Resize((224,224)),
        transforms.RandomRotation(10),
        transforms.ColorJitter(
            brightness=0.2,
            contrast=0.2
        ),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    eval_transform = transforms.Compose([
        transforms.Resize((224,224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],std=[0.229, 0.224, 0.225])
    ])

    return train_transform, eval_transform

def get_dataloaders(batch_size=64, val_fraction=0.2, seed=42):
    train_tf, eval_tf = get_transforms()

    # Same folder twice: one copy with augmentation, one without
    train_full = datasets.ImageFolder(DATA_DIR / "train", transform=train_tf)
    val_full = datasets.ImageFolder(DATA_DIR / "train", transform=eval_tf)
    classes = train_full.classes

    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(train_full), generator=g).tolist()
    val_size = int(len(perm) * val_fraction)
    val_idx, train_idx = perm[:val_size], perm[val_size:]

    train_set = Subset(train_full, train_idx)
    val_set = Subset(val_full, val_idx)

    test_dir = DATA_DIR / "test"
    has_test = all(any((test_dir / c).glob("*.jpg")) for c in classes)
    if has_test:
        test_set = datasets.ImageFolder(test_dir, transform=eval_tf)
    else:
        print("No complete test set found, using val as test for now.")
        test_set = val_set

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=batch_size)
    test_loader = DataLoader(test_set, batch_size=batch_size)
    return train_loader, val_loader, test_loader, classes

if __name__ == "__main__":
    tr, va, te, classes = get_dataloaders()
    print(classes)
    print(len(tr.dataset), len(va.dataset), len(te.dataset))