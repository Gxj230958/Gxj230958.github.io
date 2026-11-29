"""Resident BF16 checkpoints for online updates of Qwen3.8-27B."""

import json
from functools import cached_property

from experiment import main


def checkpoint_sources(args):
    import torch
    import torch_npu
    from safetensors import safe_open
    from vllm.distributed.weight_transfer.base import ParamMeta, WeightSource

    class Snapshot(WeightSource):
        def __init__(self, weights):
            self.weights = weights

        @cached_property
        def metadata(self):
            return [
                ParamMeta(k, t.dtype, tuple(t.shape)) for k, t in self.weights.items()
            ]

        def iter_full(self):
            return iter(self.weights.items())

    device = f"npu:{args.tp}"

    def load_tensor(tensor):
        device_tensor = tensor.reshape(-1).to(device=device).view(tensor.shape)
        if torch_npu.get_npu_format(device_tensor) not in (0, 2):
            device_tensor = torch_npu.npu_format_cast(device_tensor, 2)
        return device_tensor

    table = json.loads((args.base / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    tensors = {}
    for filename in sorted(set(table.values())):
        with safe_open(str(args.base / filename), framework="pt", device="cpu") as f:
            names = f.keys()
            for k in names:
                # Speculative multi-token prediction is disabled in both rollout engines.
                if not k.startswith("mtp."):
                    tensors[k] = load_tensor(f.get_tensor(k))
    head = "lm_head.weight"
    with safe_open(str(args.instruct / table[head]), framework="pt", device="cpu") as f:
        alternate = dict(tensors)
        alternate[head] = load_tensor(f.get_tensor(head))
    torch.npu.synchronize()
    print(
        "Resident update payload:", sum(t.nbytes for t in tensors.values()), flush=True
    )
    return {"base": Snapshot(tensors), "instruct": Snapshot(alternate)}


def mark_receiver(worker):
    """Disturb live row, column and fused destinations before a verified full update."""
    import torch

    names = [
        "language_model.model.embed_tokens.weight",
        "language_model.model.layers.0.linear_attn.in_proj_qkvz.weight",
        "language_model.model.layers.0.mlp.down_proj.weight",
        "language_model.model.layers.0.mlp.gate_up_proj.weight",
        "language_model.model.layers.3.self_attn.qkv_proj.weight",
        "visual.blocks.0.attn.qkv.weight",
    ]
    parameters = dict(worker.get_model().named_parameters())
    with torch.no_grad():
        for name in names:
            param = parameters[name]
            param[:: max(param.shape[0] // 32, 1), 0] = float("nan")
    torch.npu.synchronize()
    return names


if __name__ == "__main__":
    main(checkpoint_sources, mark_receiver)
