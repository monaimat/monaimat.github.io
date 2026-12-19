import torch
import torch.nn as nn
import torchvision.models as models
from torchvision.models import MobileNet_V3_Small_Weights

from utils.config import DEVICE


# Load MobileNetV3 Small, replace the 1000-class ImageNet head with a single
# "fire" output, then load the fine-tuned weights from train_visual.py.
weights = MobileNet_V3_Small_Weights.DEFAULT
model = models.mobilenet_v3_small(weights=weights)
model.classifier[3] = nn.Linear(model.classifier[3].in_features, 1)
model.load_state_dict(torch.load("visual_weights.pt", map_location=DEVICE))
model = model.to(DEVICE).eval()

_preprocess = weights.transforms()  # correct resize/normalize for this model


@torch.no_grad()
def predict_visual_fire(frame):
    # OpenCV gives BGR; convert to RGB, then to a normalized tensor.
    rgb = frame[:, :, ::-1].copy()
    x = torch.from_numpy(rgb).permute(2, 0, 1)
    x = _preprocess(x).unsqueeze(0).to(DEVICE)
    return torch.sigmoid(model(x)).item()