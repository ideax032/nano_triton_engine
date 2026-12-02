import torch
import torch.nn as nn
from safetensors.torch import load_file

from .config import Config
from .layers import Block, RMSNorm, rope_cache


class Backbone(nn.Module):
    # exists so parameter names start with "model." like the weight file
    def __init__(self, config):
        super().__init__()
        self.embed_tokens = nn.Embedding(config.vocab, config.hidden)
        self.layers = nn.ModuleList(Block(config) for _ in range(config.layers))
        self.norm = RMSNorm(config.hidden, config.eps)


class Qwen2(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.model = Backbone(config)
        self.lm_head = nn.Linear(config.hidden, config.vocab, bias=False)

    def forward(self, ids):                      # ids [B,T] -> logits [B,T,V]
        x = self.model.embed_tokens(ids)         # [B,T,896]
        cos, sin = rope_cache(self.config.rope_theta, self.config.head_dim, ids.shape[1], ids.device)
        cos, sin = cos.to(x.dtype), sin.to(x.dtype)
        for block in self.model.layers:
            x = block(x, cos, sin)
        return self.lm_head(self.model.norm(x))

@torch.no_grad()
def generate(model, ids, n):                     # naive greedy, no KV cache yet
    for _ in range(n):
        nxt = model(ids)[:, -1].argmax(-1, keepdim=True)
        ids = torch.cat([ids, nxt], dim=1)
    return ids