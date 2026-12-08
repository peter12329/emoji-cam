from collections import Counter
import matplotlib.pyplot as plt
from torchvision import datasets
from dataset import get_dataloaders

def plot_class_counts(data_dir="data/train"):
    folder = datasets.ImageFolder(data_dir)
    counts = Counter(folder.targets)

    names = folder.classes
    heights = [counts[i] for i in range(len(names))]

    for name, count in zip(names, heights):
        print(f"{name}: {count}")

    plt.bar(names, heights)
    plt.title("Training images per emotion")
    plt.xlabel("Emotion")
    plt.ylabel("Number of images")    
    plt.show()

def show_face_grid(loader, classes):
    #show 8 faces from one batch with their labels
    images, labels = next(iter(loader))

    fig, axes = plt.subplots(2,4,figsize =(10,5))
    for i, ax in enumerate(axes.flatten()):
        image = images[i].squeeze()
        image = image * 0.5 + 0.5
        ax.imshow(image, cmap = "gray")
        ax.set_title(classes[labels[i].item()])
        ax.axis("off")
    plt.tight_layout()
    plt.show()

def print_batch_info(loader):
    #checks the batch shape and pixel range
    images, labels = next(iter(loader))
    print("Images shape:", images.shape)
    print("Labels shape:", labels.shape)
    print("Pixel min:", images.min().item())
    print("Pixel max:", images.max().item())

if __name__ == "__main__":
    train_loader, val_loader, test_loader, classes = get_dataloaders()

    plot_class_counts()
    show_face_grid(train_loader, classes)
    print_batch_info(train_loader)