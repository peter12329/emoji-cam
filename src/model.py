import torch.nn as nn


def build_model(num_classes=5, hidden_size=128):
    """Build the EmojiCam model: a stack of layers for 48x48 grayscale faces."""
    return nn.Sequential(
        nn.Flatten(),
        nn.Linear(48 * 48, hidden_size),
        nn.ReLU(),
        nn.Linear(hidden_size, num_classes),
    )


if __name__ == "__main__":
    import torch

    model = build_model()
    fake_images = torch.rand(4, 1, 48, 48)
    output = model(fake_images)
    print(output.shape)