"""Keep only the model tensors of a checkpoint we trained ourselves, as .safetensors. Usage: slim.py in.pt out.safetensors

Trainer checkpoints also hold optimizer state and Python objects, which the upstream tools refuse to open.
Never use this on a downloaded .pt file: opening one can run code.
"""
import sys

import torch
from safetensors.torch import save_file

state = torch.load(sys.argv[1], map_location="cpu", weights_only=False)["model"]
save_file({k: v.detach().clone().contiguous() for k, v in state.items()}, sys.argv[2])
