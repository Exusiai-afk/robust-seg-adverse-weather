"""Faster dilated convolutions on ROCm under WSL, via space-to-batch.

On the RX 9070 under WSL, MIOpen runs dilated (atrous) convolutions about 250x
slower than ordinary ones. A stride-1 convolution with dilation d is the same
as an ordinary convolution applied to each of the d x d interleaved sub-grids
of its input, so we compute it that way instead. Parameters and state_dict
keys are unchanged, so pretrained weights load before or after patching.

    model = build_model()
    model.load_state_dict(torch.load(...))
    patch_dilated_convs(model)
"""
import torch.nn as nn
import torch.nn.functional as F


class SpaceToBatchConv2d(nn.Conv2d):
    """nn.Conv2d whose dilated forward runs as an ordinary conv on sub-grids."""

    def forward(self, x):
        dh, dw = self.dilation
        kh, kw = self.kernel_size
        ph, pw = self.padding
        B, C, H, W = x.shape
        # Output size of the original stride-1 dilated conv.
        Ho = H + 2 * ph - dh * (kh - 1)
        Wo = W + 2 * pw - dw * (kw - 1)

        # Pad H and W up to multiples of the dilation. The extra zeros sit
        # where the original conv also reads zeros, so the result is exact.
        Hp, Wp = -(-H // dh) * dh, -(-W // dw) * dw
        if (Hp, Wp) != (H, W):
            x = F.pad(x, (0, Wp - W, 0, Hp - H))
        h, w = Hp // dh, Wp // dw

        # (B, C, h*dh, w*dw) -> (B*dh*dw, C, h, w): one sub-grid per batch item.
        x = x.reshape(B, C, h, dh, w, dw).permute(0, 3, 5, 1, 2, 4)
        x = x.reshape(B * dh * dw, C, h, w)
        y = F.conv2d(x, self.weight, self.bias,
                     padding=(ph // dh, pw // dw), groups=self.groups)

        # Interleave the sub-grids back into one map and crop the padding.
        co, ho, wo = y.shape[1:]
        y = y.reshape(B, dh, dw, co, ho, wo).permute(0, 3, 4, 1, 5, 2)
        y = y.reshape(B, co, ho * dh, wo * dw)
        return y[:, :, :Ho, :Wo]


def _patchable(m):
    # Only stride-1, zero-padded dilated convs whose padding is a multiple of
    # the dilation can be rewritten exactly. That covers DeepLab's ASPP and
    # dilated backbones, including explicit-padding styles (padding 0).
    if type(m) is not nn.Conv2d or isinstance(m.padding, str):
        return False
    if m.dilation == (1, 1) or m.stride != (1, 1) or m.padding_mode != "zeros":
        return False
    return all(p % d == 0 for p, d in zip(m.padding, m.dilation))


def patch_dilated_convs(model):
    """Switch every eligible dilated nn.Conv2d in `model` to SpaceToBatchConv2d.

    Returns the number of layers patched.
    """
    n = 0
    for m in model.modules():
        if _patchable(m):
            m.__class__ = SpaceToBatchConv2d
            n += 1
    return n
