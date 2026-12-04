import torch
import torch.nn as nn
from safetensors.torch import load_file

from .config import Config
from .layers import *
from .cache import KV_cache, repeat_kv, causal_mask


class Backbone(nn.Module):
    # exists so parameter names start with "model." like the weight file
    def __init__(self, config):
        super().__init__()
        self.embed_tokens = nn.Embedding(config.vocab, config.hidden)
        self.layers = nn.ModuleList(Block(config) for _ in range(config.layers))
        self.norm = RMSNorm(config.hidden, config.eps)

        self .cos, self.sin = rope_cache(config.rope_theta, config.head_dim, config.max_seq_len, device="cpu")


class Qwen2(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.model = Backbone(config)
        self.lm_head = nn.Linear(config.hidden, config.vocab, bias=False)

        cos, sin = rope_cache(config.rope_theta, config.head_dim, config.max_seq_len, device="cpu")
        self.register_buffer("cos", cos, persistent=False)   # moves with .to(device)
        self.register_buffer("sin", sin, persistent=False) 
        
    def forward(self, ids,cache=None):

        B, seq_len = ids.shape
        start = 0 if cache is None else cache.len  

        x = self.model.embed_tokens(ids)         
        mask = causal_mask(seq_len,start+seq_len, x.device) if seq_len > 1 else None

        for i, layer in enumerate(self.model.layers):
            x = layer(x, self.cos, self.sin, start, mask, cache,i)
        return self.lm_head(self.model.norm(x[:, -1]))


