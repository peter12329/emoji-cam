import torch
from torch.utils.data import Dataset, DataLoader


class FakeFaceDataset(Dataset):
    """Fake 48x48 grayscale faces with random emotion labels (0 to 4)."""

    def __init__(self, num_samples=100, num_classes=5):
        self.images = torch.rand(num_samples, 1, 48, 48)
        self.labels = torch.randint(0, num_classes, (num_samples,))

    def __len__(self):
        # How many samples are in the dataset
        return len(self.labels)

    def __getitem__(self, index):
        # Return one image and its label
        return self.images[index], self.labels[index]


def get_dataloader(batch_size=8, shuffle=True):
    """Wrap the dataset in a DataLoader that hands out batches."""
    dataset = FakeFaceDataset()
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


if __name__ == "__main__":
    # Quick test: grab one batch and look at it
    loader = get_dataloader()
    images, labels = next(iter(loader))
    print(images.shape)
    print(labels.shape)
    print(labels)