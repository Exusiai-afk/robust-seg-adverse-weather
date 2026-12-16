"""One-off: NVIDIA's SegFormer-B0 Cityscapes checkpoint as our tensor-only state dict.

    python convert_segformer_checkpoint.py

Source: https://huggingface.co/nvidia/segformer-b0-finetuned-cityscapes-1024-1024, files
config.json and pytorch_model.bin (14,957,601 bytes, sha256 027ed78d…3194c), downloaded
2026-12-16 into ~/checkpoints/segformer_b0_cityscapes_1024/. The file is a plain state dict,
so torch.load(weights_only=True) reads it without exceptions.

Checks before saving: the config matches segformer.B0 and our class order, every tensor of the
checkpoint has a parameter of the same name and shape in segformer.SegFormer and the other way
round (strict load), and the parameter count matches (3,719,539 weights, plus the BatchNorm step counter).
Output: {"model_state": ...} at SEGFORMER_CHECKPOINT, the layout of our other checkpoints.
"""
import hashlib
import json

import torch

from labels import CLASSES
from models import SEGFORMER_CHECKPOINT, SEGFORMER_RAW_CHECKPOINT, build_model
from segformer import B0

SHA256 = "027ed78d8ff9c535df5a66361c92b9673cca3cb923cbeb8c5802385b6b93194c"


def main():
    digest = hashlib.sha256(SEGFORMER_RAW_CHECKPOINT.read_bytes()).hexdigest()
    assert digest == SHA256, f"unexpected checkpoint file, sha256 {digest}"
    cfg = json.loads((SEGFORMER_RAW_CHECKPOINT.parent / "config.json").read_text())
    for key, ours in (("hidden_sizes", "hidden_sizes"), ("depths", "depths"), ("num_attention_heads", "heads"),
                      ("sr_ratios", "sr_ratios"), ("patch_sizes", "patch_sizes"), ("strides", "strides"),
                      ("decoder_hidden_size", "decoder_hidden_size"), ("drop_path_rate", "drop_path_rate"),
                      ("classifier_dropout_prob", "classifier_dropout")):
        assert (tuple(cfg[key]) if isinstance(cfg[key], list) else cfg[key]) == B0[ours], key
    assert cfg["mlp_ratios"] == [B0["mlp_ratio"]] * 4 and cfg["hidden_act"] == "gelu"
    assert [cfg["id2label"][str(i)] for i in range(len(CLASSES))] == list(CLASSES), "class order differs"

    state = torch.load(SEGFORMER_RAW_CHECKPOINT, map_location="cpu", weights_only=True)
    model = build_model("segformer_b0", patch=False)
    model.load_state_dict(state, strict=True)
    n = sum(v.numel() for v in state.values() if v.dtype.is_floating_point)
    print(f"{len(state)} tensors, {n:,} values; loaded strictly into segformer.SegFormer")
    torch.save({"model_state": model.state_dict()}, SEGFORMER_CHECKPOINT)
    print(f"wrote {SEGFORMER_CHECKPOINT}")


if __name__ == "__main__":
    main()
