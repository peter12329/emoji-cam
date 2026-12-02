import torch
import torch.nn as nn

# A stack of layers, in order
model = nn.Sequential(
    nn.Flatten(),
    nn.Linear(48 * 48, 128),
    nn.ReLU(),
    nn.Linear(128, 5),
)

# Fake data: 4 grayscale images, each 48x48 pixels
fake_images = torch.rand(4, 1, 48, 48)

# Pass the images through the model
output = model(fake_images)

print(output.shape)