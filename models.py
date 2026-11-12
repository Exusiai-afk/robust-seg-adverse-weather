"""Model registry.

vainf_deeplabv3plus_mbv2: DeepLabV3+ with a MobileNetV2 backbone, output stride 16, from
VainF/DeepLabV3Plus-Pytorch at commit 4e1087d (MIT, code in third_party/vainf). Its
Cityscapes checkpoint best_deeplabv3plus_mobilenet_cityscapes_os16.pth (72.1% mIoU on
Cityscapes val in the repo's README) is converted once by convert_vainf_checkpoint.py
into a tensor-only copy, VAINF_CHECKPOINT.
"""
import sys
from pathlib import Path

import torch
from torchvision.models.segmentation import deeplabv3_mobilenet_v3_large

from dilated_patch import patch_dilated_convs
from labels import NUM_CLASSES

VAINF_DIR = Path(__file__).resolve().parent / "third_party" / "vainf"
VAINF_RAW_CHECKPOINT = Path("~/checkpoints/best_deeplabv3plus_mobilenet_cityscapes_os16.pth").expanduser()
VAINF_CHECKPOINT = Path("~/checkpoints/vainf_deeplabv3plus_mbv2_cityscapes_os16_state.pth").expanduser()


def _tv_deeplabv3_mbv3(num_classes):
    return deeplabv3_mobilenet_v3_large(weights=None, weights_backbone=None,
                                        num_classes=num_classes, aux_loss=False)


def _vainf_deeplabv3plus_mbv2(num_classes):
    if str(VAINF_DIR) not in sys.path:
        sys.path.insert(0, str(VAINF_DIR))
    import network  # VainF's package
    # pretrained_backbone=False: True would download ImageNet weights; the
    # Cityscapes checkpoint replaces them anyway.
    return network.modeling.deeplabv3plus_mobilenet(
        num_classes=num_classes, output_stride=16, pretrained_backbone=False)


MODELS = {
    "tv_deeplabv3_mbv3": _tv_deeplabv3_mbv3,
    "vainf_deeplabv3plus_mbv2": _vainf_deeplabv3plus_mbv2,
}


def load_checkpoint(path):
    """State dict from our checkpoints or VainF's ({"model_state": ...}).

    weights_only=True: a .pth file is a pickle, and this refuses anything that
    would run code while loading.
    """
    state = torch.load(Path(path).expanduser(), map_location="cpu", weights_only=True)
    state = state.get("model_state", state)
    return {k.removeprefix("module."): v for k, v in state.items()}


def build_model(name, checkpoint=None, num_classes=NUM_CLASSES, patch=None):
    """Build a model, load an optional checkpoint, patch dilated convs on AMD GPUs.

    patch=None patches when PyTorch runs on ROCm (see dilated_patch.py).
    """
    model = MODELS[name](num_classes)
    if checkpoint is not None:
        model.load_state_dict(load_checkpoint(checkpoint))
    if patch is None:
        patch = torch.version.hip is not None
    if patch:
        patch_dilated_convs(model)
    return model


def logits(model, x):
    """Model output as a logits tensor (torchvision models return a dict)."""
    out = model(x)
    return out["out"] if isinstance(out, dict) else out
