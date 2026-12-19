import torch.nn as nn
from torchvision import models

LEARNING_RATE = 0.0003

def build_model(num_classes=3, pretrained=True):
    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    model = models.resnet18(weights=weights)

    if pretrained:
        for param in model.parameters():
            param.requires_grad = False

    model.fc = nn.Linear(model.fc.in_features, num_classes)

    return model

if __name__ == "__main__":
    import torch

    model = build_model(pretrained=False)
    fake_images = torch.rand(4, 3, 224, 224)
    print(model(fake_images).shape)  # should print torch.Size([4, 3])