import torch
import torch.nn as nn
from torchvision import models, transforms


class DrowsinessModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = models.mobilenet_v2(weights='IMAGENET1K_V1')
        self.model.classifier[1] = nn.Linear(1280, 1)

    def forward(self, x):
        return self.model(x)


DROWSINESS_TRANSFORM = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])
