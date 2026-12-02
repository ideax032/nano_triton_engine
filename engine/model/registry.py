import json
import torch
from safetensors.torch import load_file

from .config import Config
from .qwen2 import Qwen2

MODELS = {
    "Qwen2ForCausalLM": Qwen2,
    
}

def load(path, dtype=torch.float32, device="cuda"):
    arch = json.load(open(f"{path}/config.json"))["architectures"][0]
    if arch not in MODELS:
        raise ValueError(f"Unsupported architecture {arch}. Supported: {list(MODELS)}")
    config = Config.load(path)
    model = MODELS[arch](config)
    sd = load_file(f"{path}/model.safetensors")
    if config.tie and "lm_head.weight" not in sd:
        sd["lm_head.weight"] = sd["model.embed_tokens.weight"]
    model.load_state_dict(sd, strict=True)
    return model.to(device=device, dtype=dtype).eval(), config