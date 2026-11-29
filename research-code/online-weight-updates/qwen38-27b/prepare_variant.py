"""Create a second policy by rotating only output vocabulary rows; keep source files intact."""

import json
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

model, out = map(Path, sys.argv[1:])
out.mkdir(parents=True, exist_ok=True)
head = "lm_head.weight"
shard = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"][
    head
]
for item in sorted(model.iterdir()):
    if item.name == shard or item.name.startswith(".") or not item.is_file():
        continue
    link = out / item.name
    if not link.exists():
        link.symlink_to(item.resolve())
if not (out / shard).exists():
    torch.set_num_threads(8)
    with safe_open(str(model / shard), framework="pt", device="cpu") as f:
        names = f.keys()
        parts = {k: f.get_tensor(k) for k in names}
        parts[head] = parts[head].roll(1, dims=0)
        temp = out / (shard + ".partial")
        save_file(parts, str(temp), metadata=f.metadata())
        temp.replace(out / shard)
print("Alternate head ready:", shard)
