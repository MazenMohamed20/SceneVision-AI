
import torch
import torch.nn as nn

from torchvision import models


def create_model(num_classes=6):

    weights = models.EfficientNet_B0_Weights.DEFAULT

    model = models.efficientnet_b0(weights=weights)

    for param in model.features.parameters():
        param.requires_grad = False

    in_features = model.classifier[1].in_features

    model.classifier[1] = nn.Linear(
        in_features,
        num_classes
    )

    return model


if __name__ == "__main__":

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = create_model(num_classes=6)
    model = model.to(device)

    # Test with a random image batch
    dummy_input = torch.randn(
        4, 3, 224, 224
    ).to(device)

    with torch.no_grad():
        output = model(dummy_input)

    print("=" * 45)
    print("SceneVision AI - Model Test")
    print("=" * 45)

    print("Model: EfficientNetB0")
    print("Device:", device)
    print("Input Shape:", dummy_input.shape)
    print("Output Shape:", output.shape)

    trainable_params = sum(
        p.numel() for p in model.parameters()
        if p.requires_grad
    )

    total_params = sum(
        p.numel() for p in model.parameters()
    )

    print("Trainable Parameters:", trainable_params)
    print("Total Parameters:", total_params)

    print("Model Status: SUCCESS")
    print("=" * 45)
