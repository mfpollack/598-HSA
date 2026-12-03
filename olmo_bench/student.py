import torch

from olmo_bench.draft_variants import first_layers

# Distilled cut drafts saved by hsa/spec_distill.py: {"layers": the n kept layers' state dict, "norm": the final
# norm's, "step": ...}, optionally "lm_head" (a state dict or the weight itself) when the head was trained too.


def checkpoint_layers(ckpt):
    return 1 + max(int(k.split(".")[0]) for k in ckpt["layers"])


def load_student(draft_model, path, layers=None):
    # loads the checkpoint into draft_model's first n layers, final norm (and lm_head) in place and returns the
    # n-layer cut. Load it into the stock model before any draft patches (the qkv/gateup merge adds weights).
    ckpt = torch.load(path, map_location=next(draft_model.parameters()).device, weights_only=True)
    n = checkpoint_layers(ckpt)
    assert layers is None or layers == n, f"checkpoint has {n} layers, expected {layers}"
    model = first_layers(draft_model, n)
    model.model.layers.load_state_dict(ckpt["layers"])
    model.model.norm.load_state_dict(ckpt["norm"])
    head = ckpt.get("lm_head")
    if head is not None:
        w = head if torch.is_tensor(head) else head["weight"]
        # the draft's head is padded past the target vocab; a checkpoint may keep only the target rows
        with torch.no_grad():
            model.lm_head.weight[:w.shape[0]].copy_(w)
    return model
