# tests/test_gates.py
# Run from the project root (inference_engine/):  python -m tests.test_gates
# (needs tests/__init__.py, or use: PYTHONPATH=. python tests/test_gates.py)
import os
import torch
from safetensors.torch import load_file

from engine.model.config import Config
from engine.model.qwen2 import Qwen2
from engine.model.cache import KV_cache
from engine.model.generate import generate_naive, generate_cached

torch.manual_seed(0)
dev = "cuda" if torch.cuda.is_available() else "cpu"

MODEL_DIR = "models/qwen2.5-0.5b"

def build():
    cfg = Config.load(MODEL_DIR)
    model = Qwen2(cfg)
    path = f"{MODEL_DIR}/model.safetensors"
    sd = load_file(path)
    if cfg.tie and "lm_head.weight" not in sd:
        sd["lm_head.weight"] = sd["model.embed_tokens.weight"]
    model.load_state_dict(sd, strict=True)
    return model.float().to(dev).eval(), cfg

@torch.no_grad()
def gate_logits(model, cfg):
    """Gate 2a: prefill(n-1) + decode(1) == full pass over n tokens."""
    ids = torch.randint(0, cfg.vocab, (1, 16), device=dev)
    full = model(ids)                                  # [B, vocab]
    cache = KV_cache(cfg.layers)
    model(ids[:, :-1], cache)                          # prefill 15
    assert cache.len == 15, cache.len
    step = model(ids[:, -1:], cache)                   # decode 1
    assert cache.len == 16, cache.len
    err = (full - step).abs().max().item()
    assert torch.allclose(full, step, atol=1e-4), f"logit mismatch, max err {err}"
    print(f"Gate 2a PASS (max err {err:.2e})")


@torch.no_grad()
def gate_multistep(model, cfg):
    """Gate 2b: every decode step matches a full pass (catches position drift)."""
    ids = torch.randint(0, cfg.vocab, (1, 24), device=dev)
    cache = KV_cache(cfg.layers)
    model(ids[:, :8], cache)                           # prefill 8
    worst = 0.0
    for t in range(8, 24):
        step = model(ids[:, t:t + 1], cache)
        full = model(ids[:, :t + 1])
        worst = max(worst, (full - step).abs().max().item())
        assert torch.allclose(full, step, atol=1e-3, rtol=1e-4), f"mismatch at step {t}, err {worst}"
    print(f"Gate 2b PASS (worst err {worst:.2e})")


@torch.no_grad()
def gate_chunked(model, cfg):
    """Gate 3: prefill in two chunks == one prefill (tests the shifted mask)."""
    ids = torch.randint(0, cfg.vocab, (1, 20), device=dev)
    full = model(ids)
    cache = KV_cache(cfg.layers)
    model(ids[:, :12], cache)
    chunked = model(ids[:, 12:], cache)                # T=8 on top of 12 cached
    err = (full - chunked).abs().max().item()
    assert torch.allclose(full, chunked, atol=1e-4), f"chunked mismatch, max err {err}"
    print(f"Gate 3 PASS (max err {err:.2e})")


@torch.no_grad()
def gate_tokens(model, cfg):
    """Gate 1: greedy cached == greedy naive, token for token."""
    ids = torch.randint(0, cfg.vocab, (1, 16), device=dev)
    a = generate_naive(model, ids.clone(), 32, temperature=0)
    b = generate_cached(model, ids.clone(), 32, temperature=0)
    assert torch.equal(a, b), f"token mismatch:\nnaive : {a[0].tolist()}\ncached: {b[0].tolist()}"
    print("Gate 1 PASS (32 tokens identical)")


if __name__ == "__main__":
    model, cfg = build()
    gate_logits(model, cfg)       # run first: pinpoints bugs
    gate_multistep(model, cfg)
    gate_chunked(model, cfg)
    gate_tokens(model, cfg)
    print("All gates passed")