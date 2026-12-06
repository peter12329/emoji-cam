import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms


def get_transform():
    """Turn any image into a normalized 1x48x48 tensor."""
    return transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((48, 48)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)),
    ])


def get_dataloaders(data_dir="data", batch_size=64, val_fraction=0.2):
    """Load FER2013 folders and return train, validation and test loaders."""
    transform = get_transform()

    # Each subfolder name (angry, happy, ...) becomes a label automatically
    full_train = datasets.ImageFolder(f"{data_dir}/train", transform=transform)
    test_set = datasets.ImageFolder(f"{data_dir}/test", transform=transform)

    # Split part of the training data off as a validation set
    val_size = int(len(full_train) * val_fraction)
    train_size = len(full_train) - val_size
    train_set, val_set = random_split(
        full_train,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(42),
    )

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, test_loader, full_train.classes


if __name__ == "__main__":
    # Quick test: run from the emoji-cam folder
    train_loader, val_loader, test_loader, classes = get_dataloaders()

    print("Classes:", classes)
    print("Train images:", len(train_loader.dataset))
    print("Validation images:", len(val_loader.dataset))
    print("Test images:", len(test_loader.dataset))

    images, labels = next(iter(train_loader))
    print(images.shape)
    print(labels.shape)
    print(labels[:8])