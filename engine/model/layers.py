import torch
import torch.nn as nn
import torch.nn.functional as F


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
    a, b = x.chunk(2, -1)
    return torch.cat([-b, a], -1)


def apply_rope(q, k, cos, sin):  # q: [B,14,T,64]  k: [B,2,T,64]
    return q * cos + rotate_half(q) * sin, k * cos + rotate_half(k) * sin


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

    def forward(self, x, cos, sin):
        B, seq_len, _ = x.shape

        q = self.q_proj(x).view(B, seq_len, self.heads, self.head_dim).transpose(1, 2)     # [B,14,T,64]
        k = self.k_proj(x).view(B, seq_len, self.kv_heads, self.head_dim).transpose(1, 2)  # [B,2,T,64]
        v = self.v_proj(x).view(B, seq_len, self.kv_heads, self.head_dim).transpose(1, 2)  # [B,2,T,64]
        q, k = apply_rope(q, k, cos[:seq_len], sin[:seq_len])

        # GQA: 7 query heads share each K/V head
        k = k.repeat_interleave(self.heads // self.kv_heads, dim=1)                        # [B,14,T,64]
        v = v.repeat_interleave(self.heads // self.kv_heads, dim=1)

        att = (q @ k.transpose(-1, -2)) * self.scale                                       # [B,14,T,T]
        mask = torch.triu(torch.full((seq_len, seq_len), float("-inf"), device=x.device), diagonal=1)
        att = F.softmax(att.float() + mask, dim=-1).to(q.dtype)
        out = (att @ v).transpose(1, 2).reshape(B, seq_len, self.heads * self.head_dim)
        return self.o_proj(out)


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

    def forward(self, x, cos, sin):
        x = x + self.self_attn(self.input_layernorm(x), cos, sin)
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x