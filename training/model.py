import torch.nn as nn
import torchvision.models as models

ARCHS = {
    "mobilenet_v3_large": (models.mobilenet_v3_large, models.MobileNet_V3_Large_Weights.DEFAULT),
    "mobilenet_v3_small": (models.mobilenet_v3_small, models.MobileNet_V3_Small_Weights.DEFAULT),
    "efficientnet_b0": (models.efficientnet_b0, models.EfficientNet_B0_Weights.DEFAULT),
    "resnet18": (models.resnet18, models.ResNet18_Weights.DEFAULT),
}


def build_model(arch, num_classes, pretrained=True):
    if arch not in ARCHS:
        raise ValueError(f"Architecture inconnue: {arch}. Choix possibles: {list(ARCHS)}")
    builder, weights = ARCHS[arch]
    model = builder(weights=weights if pretrained else None)

    if arch.startswith("mobilenet") or arch.startswith("efficientnet"):
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
    elif arch.startswith("resnet"):
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)

    return model
