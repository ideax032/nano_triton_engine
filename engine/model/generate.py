


import torch
from .cache import KV_cache


def sample(logits, prev_ids=None, temperature=1.0, top_k=0, top_p=1.0, rep_penalty=1.0):
    # logits: [B, vocab]; prev_ids: [B, L]
    logits = logits.float()
    if rep_penalty != 1.0 and prev_ids is not None:
        sc = logits.gather(1, prev_ids)
        sc = torch.where(sc > 0, sc / rep_penalty, sc * rep_penalty)
        logits = logits.scatter(1, prev_ids, sc)
    if temperature == 0:
        return logits.argmax(-1)
    logits = logits / temperature
    if top_k > 0:
        kth = logits.topk(top_k, dim=-1).values[..., -1, None]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    if top_p < 1.0:
        sl, si = logits.sort(descending=True, dim=-1)
        p = sl.softmax(-1)
        remove = (p.cumsum(-1) - p) > top_p          # keeps the smallest set with cum >= p
        sl = sl.masked_fill(remove, float("-inf"))
        logits = torch.full_like(logits, float("-inf")).scatter(1, si, sl)
    return torch.multinomial(logits.softmax(-1), 1).squeeze(-1)

@torch.no_grad()
def generate_naive(model, ids, max_new, **kw):
    for _ in range(max_new):
        logits = model(ids)                    # full pass, no cache
        nxt = sample(logits, ids, **kw)
        ids = torch.cat([ids, nxt[:, None]], dim=1)
    return ids

@torch.no_grad()
def generate_cached(model, ids, max_new, **kw):
    cache = KV_cache(len(model.model.layers))
    out = ids
    logits = model(ids, cache)                 # prefill
    for _ in range(max_new):
        nxt = sample(logits, out, **kw)
        out = torch.cat([out, nxt[:, None]], dim=1)
        logits = model(nxt[:, None], cache)
    return out