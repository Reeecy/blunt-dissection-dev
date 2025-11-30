import os
import torch
import torch.nn as nn
import segmentation_models_pytorch as smp


class RGBDUNetSegmentation(nn.Module):
    """
    U-Net RGBD segmentation model.
    Exactly same architecture as training.
    """

    def __init__(self, n_classes: int = 4):
        super().__init__()
        self.model = smp.Unet(
            encoder_name="resnet34",
            encoder_weights=None,
            in_channels=4,
            classes=n_classes,
        )

    def forward(self, x):
        return self.model(x)


def get_default_model_path() -> str:
    """Find .pth model either in source tree or installed share directory."""
    here = os.path.dirname(os.path.abspath(__file__))
    local_path = os.path.join(here, "models", "best_unet_rgbd.pth")
    if os.path.exists(local_path):
        return local_path

    ament_prefix = os.getenv("AMENT_PREFIX_PATH", "")
    if ament_prefix:
        for p in ament_prefix.split(os.pathsep):
            installed = os.path.join(
                p, "share", "blunt_dissection_perception", "models", "best_unet_rgbd.pth"
            )
            if os.path.exists(installed):
                return installed

    return local_path


def load_unet_model(path: str, device: torch.device, n_classes: int = 4) -> nn.Module:
    model = RGBDUNetSegmentation(n_classes=n_classes)
    state_dict = torch.load(path, map_location=device)

    # Check if state_dict has 'model.' prefix or not
    first_key = next(iter(state_dict.keys()))
    if not first_key.startswith('model.'):
        # Weights were saved from the inner model, load directly into model.model
        model.model.load_state_dict(state_dict)
    else:
        # Weights were saved from the wrapper, load normally
        model.load_state_dict(state_dict)

    model.to(device)
    model.eval()
    return model
