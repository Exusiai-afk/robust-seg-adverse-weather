"""SegFormer-B0 (Xie et al., NeurIPS 2021) in plain PyTorch, for the Transformer baseline.

A MiT-B0 encoder (four stages of efficient self-attention with Mix-FFN) and the all-MLP
decoder. Module and parameter names follow the checkpoint that NVIDIA published on Hugging
Face, nvidia/segformer-b0-finetuned-cityscapes-1024-1024 (pytorch_model.bin, Transformers
4.12 naming), so its state dict loads one-to-one; convert_segformer_checkpoint.py checks
that. The computation follows modeling_segformer.py of Hugging Face Transformers. We write it
out because the shared venv gets no new packages (EXPERIMENT_LOG, Environment).

The decoder predicts at 1/4 of the input size; forward() upsamples bilinearly to the input
size, as VainF's DeepLabV3+ does, so training and evaluation treat both models alike.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

B0 = dict(hidden_sizes=(32, 64, 160, 256), depths=(2, 2, 2, 2), heads=(1, 2, 5, 8), sr_ratios=(8, 4, 2, 1),
          patch_sizes=(7, 3, 3, 3), strides=(4, 2, 2, 2), mlp_ratio=4, decoder_hidden_size=256,
          drop_path_rate=0.1, classifier_dropout=0.1)


class PatchEmbed(nn.Module):
    """Overlapping patch embedding: strided conv, then LayerNorm over channels."""

    def __init__(self, patch_size, stride, cin, cout):
        super().__init__()
        self.proj = nn.Conv2d(cin, cout, patch_size, stride, padding=patch_size // 2)
        self.layer_norm = nn.LayerNorm(cout)

    def forward(self, x):
        x = self.proj(x)
        h, w = x.shape[-2:]
        return self.layer_norm(x.flatten(2).transpose(1, 2)), h, w


class SelfAttention(nn.Module):
    """Efficient self-attention: keys and values come from a sequence reduced by sr_ratio."""

    def __init__(self, dim, heads, sr_ratio):
        super().__init__()
        self.heads, self.sr_ratio = heads, sr_ratio
        self.query, self.key, self.value = nn.Linear(dim, dim), nn.Linear(dim, dim), nn.Linear(dim, dim)
        if sr_ratio > 1:
            self.sr = nn.Conv2d(dim, dim, sr_ratio, sr_ratio)
            self.layer_norm = nn.LayerNorm(dim)

    def split(self, x):  # (B, N, C) -> (B, heads, N, C / heads)
        b, n, c = x.shape
        return x.view(b, n, self.heads, c // self.heads).transpose(1, 2)

    def forward(self, x, h, w):
        b, n, c = x.shape
        q = self.split(self.query(x))
        if self.sr_ratio > 1:
            x = self.sr(x.transpose(1, 2).reshape(b, c, h, w)).reshape(b, c, -1).transpose(1, 2)
            x = self.layer_norm(x)
        k, v = self.split(self.key(x)), self.split(self.value(x))
        return attention(q, k, v).transpose(1, 2).reshape(b, n, c)


def attention(q, k, v, max_elements=2 ** 27):
    """softmax(q k^T / sqrt(d)) v, written out as in the reference's eager path, no dropout.

    Not F.scaled_dot_product_attention: on the RX 9070 (ROCm 7.2) it picks AOTriton's efficient
    attention, whose backward gave NaN after a few training steps (EXPERIMENT_LOG, 12-16). Queries
    are processed in chunks so that full-size evaluation keeps the score matrix under max_elements;
    every chunk is computed exactly, so the result does not depend on the chunking.
    """
    scale = q.shape[-1] ** -0.5
    rows = max(1, max_elements // (q.shape[0] * q.shape[1] * k.shape[2]))
    if rows >= q.shape[2]:
        return torch.softmax(q @ k.transpose(-2, -1) * scale, dim=-1) @ v
    return torch.cat([torch.softmax(q[:, :, i:i + rows] @ k.transpose(-2, -1) * scale, dim=-1) @ v
                      for i in range(0, q.shape[2], rows)], dim=2)


class Attention(nn.Module):
    def __init__(self, dim, heads, sr_ratio):
        super().__init__()
        self.self = SelfAttention(dim, heads, sr_ratio)
        self.output = nn.Module()
        self.output.dense = nn.Linear(dim, dim)

    def forward(self, x, h, w):
        return self.output.dense(self.self(x, h, w))


class DWConv(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, 3, 1, 1, groups=dim)

    def forward(self, x, h, w):
        b, n, c = x.shape
        return self.dwconv(x.transpose(1, 2).reshape(b, c, h, w)).flatten(2).transpose(1, 2)


class MixFFN(nn.Module):
    """Linear, 3x3 depthwise conv (gives position information), GELU, linear."""

    def __init__(self, dim, hidden):
        super().__init__()
        self.dense1, self.dwconv, self.dense2 = nn.Linear(dim, hidden), DWConv(hidden), nn.Linear(hidden, dim)

    def forward(self, x, h, w):
        return self.dense2(F.gelu(self.dwconv(self.dense1(x), h, w)))


def drop_path(x, p, training):
    """Stochastic depth per sample, as in the reference implementation."""
    if p == 0 or not training:
        return x
    keep = 1 - p
    mask = torch.floor(keep + torch.rand((x.shape[0],) + (1,) * (x.ndim - 1), dtype=x.dtype, device=x.device))
    return x / keep * mask


class Block(nn.Module):
    def __init__(self, dim, heads, sr_ratio, mlp_ratio, drop_path_p):
        super().__init__()
        self.layer_norm_1 = nn.LayerNorm(dim)
        self.attention = Attention(dim, heads, sr_ratio)
        self.layer_norm_2 = nn.LayerNorm(dim)
        self.mlp = MixFFN(dim, dim * mlp_ratio)
        self.drop_path_p = drop_path_p

    def forward(self, x, h, w):
        x = x + drop_path(self.attention(self.layer_norm_1(x), h, w), self.drop_path_p, self.training)
        return x + drop_path(self.mlp(self.layer_norm_2(x), h, w), self.drop_path_p, self.training)


class Encoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        dims, total = cfg["hidden_sizes"], sum(cfg["depths"])
        rates = [cfg["drop_path_rate"] * i / max(total - 1, 1) for i in range(total)]
        self.patch_embeddings = nn.ModuleList(
            PatchEmbed(cfg["patch_sizes"][i], cfg["strides"][i], 3 if i == 0 else dims[i - 1], dims[i])
            for i in range(4))
        self.block, start = nn.ModuleList(), 0
        for i, depth in enumerate(cfg["depths"]):
            self.block.append(nn.ModuleList(
                Block(dims[i], cfg["heads"][i], cfg["sr_ratios"][i], cfg["mlp_ratio"], rates[start + j])
                for j in range(depth)))
            start += depth
        self.layer_norm = nn.ModuleList(nn.LayerNorm(d) for d in dims)

    def forward(self, x):
        features = []
        for embed, blocks, norm in zip(self.patch_embeddings, self.block, self.layer_norm):
            x, h, w = embed(x)
            for blk in blocks:
                x = blk(x, h, w)
            x = norm(x).reshape(x.shape[0], h, w, -1).permute(0, 3, 1, 2).contiguous()
            features.append(x)
        return features


class DecodeHead(nn.Module):
    """All-MLP decoder: project each stage to 256 channels, upsample to 1/4, fuse, classify."""

    def __init__(self, cfg, num_classes):
        super().__init__()
        d = cfg["decoder_hidden_size"]
        self.linear_c = nn.ModuleList()
        for c in cfg["hidden_sizes"]:
            mlp = nn.Module()
            mlp.proj = nn.Linear(c, d)
            self.linear_c.append(mlp)
        self.linear_fuse = nn.Conv2d(4 * d, d, 1, bias=False)
        self.batch_norm = nn.BatchNorm2d(d)
        self.dropout = nn.Dropout(cfg["classifier_dropout"])
        self.classifier = nn.Conv2d(d, num_classes, 1)

    def forward(self, features):
        size = features[0].shape[-2:]
        outs = []
        for f, mlp in zip(features, self.linear_c):
            b, _, h, w = f.shape
            f = mlp.proj(f.flatten(2).transpose(1, 2)).transpose(1, 2).reshape(b, -1, h, w)
            outs.append(F.interpolate(f, size=size, mode="bilinear", align_corners=False))
        x = self.linear_fuse(torch.cat(outs[::-1], dim=1))  # deepest stage first, as in the reference
        return self.classifier(self.dropout(F.relu(self.batch_norm(x))))


class SegFormer(nn.Module):
    def __init__(self, num_classes, cfg=B0):
        super().__init__()
        self.segformer = nn.Module()
        self.segformer.encoder = Encoder(cfg)
        self.decode_head = DecodeHead(cfg, num_classes)

    def forward(self, x):
        out = self.decode_head(self.segformer.encoder(x))
        return F.interpolate(out, size=x.shape[-2:], mode="bilinear", align_corners=False)

    def head_parameters(self):
        """Decoder parameters: SegFormer's recipe gives them 10x the learning rate."""
        return list(self.decode_head.parameters())
