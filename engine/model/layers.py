import torch
import torch.nn as nn
import torch.nn.functional as F

from .cache import KV_cache, repeat_kv, causal_mask

class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x):
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(torch.mean(x * x, dim=-1, keepdim=True) + self.eps)
        return self.weight * x.to(dtype)


def rope_cache(theta, head_dim, seq_len, device):
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    angle = torch.outer(torch.arange(seq_len, device=device).float(), inv_freq)  # [T, 32]
    emb = torch.cat((angle, angle), dim=-1)                                      # [T, 64]
    return emb.cos(), emb.sin()


def rotate_half(x):
    x1, x2 = x[..., : x.size(-1) // 2], x[..., x.size(-1) // 2:]
    return torch.cat((-x2, x1), dim=-1)

def apply_rope(x, cos, sin, start):
    t = x.size(2)
    c = cos[start:start + t][None, None].to(x.dtype)    # [1,1,T,64]
    s = sin[start:start + t][None, None].to(x.dtype)
    return x * c + rotate_half(x) * s

class Attention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.heads = config.heads          # 14
        self.kv_heads = config.kv_heads    # 2
        self.head_dim = config.head_dim    # 64

        self.q_proj = nn.Linear(config.hidden, self.heads * self.head_dim, bias=True)     # 896 -> 14*64
        self.k_proj = nn.Linear(config.hidden, self.kv_heads * self.head_dim, bias=True)  # 896 -> 2*64
        self.v_proj = nn.Linear(config.hidden, self.kv_heads * self.head_dim, bias=True)  # 896 -> 2*64
        self.o_proj = nn.Linear(self.heads * self.head_dim, config.hidden, bias=False)    # no bias in the file
        self.scale = 1 / (self.head_dim ** 0.5)

    def forward(self, x, cos, sin,start ,mask ,cache=None,layer_idx=0):
        B, seq_len, _ = x.shape

        q = self.q_proj(x).view(B, seq_len, self.heads, self.head_dim).transpose(1, 2)     # [B,14,T,64]
        k = self.k_proj(x).view(B, seq_len, self.kv_heads, self.head_dim).transpose(1, 2)  # [B,2,T,64]
        v = self.v_proj(x).view(B, seq_len, self.kv_heads, self.head_dim).transpose(1, 2)  # [B,2,T,64]
        q = apply_rope(q, cos, sin,start)
        k = apply_rope(k, cos, sin,start)

        if cache is not None:
            k,v = cache.append(layer_idx,k,v)
        

        # GQA: 7 query heads share each K/V head
        k = repeat_kv(k,self.heads // self.kv_heads)                        # [B,14,T,64]
        v = repeat_kv(v,self.heads // self.kv_heads)                        # [B,14,T,64]

        score = q @ k.transpose(-2,-1)*self.scale        
        if mask is not None:
            score = score.masked_fill(~mask, float("-inf"))
        out = score.softmax(dim=-1) @ v
        return self.o_proj(out.transpose(1, 2).reshape(B, seq_len, -1))

class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden, config.inter, bias=False)
        self.up_proj = nn.Linear(config.hidden, config.inter, bias=False)
        self.down_proj = nn.Linear(config.inter, config.hidden, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Block(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.input_layernorm = RMSNorm(config.hidden, config.eps)
        self.self_attn = Attention(config)
        self.post_attention_layernorm = RMSNorm(config.hidden, config.eps)
        self.mlp = MLP(config)

    def forward(self, x, cos, sin,start,mask,cache=None,layer_idx=0):
        x = x + self.self_attn(self.input_layernorm(x), cos, sin,start,mask,cache,layer_idx)
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x

