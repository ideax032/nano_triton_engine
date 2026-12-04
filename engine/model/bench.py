# Run from the project root:  python -m engine.model.bench
import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .registry import load
from .cache import KV_cache
from .generate import generate_naive, generate_cached, sample

P = "models/qwen2.5-0.5b"
DTYPE = torch.bfloat16          # a fast GPU dtype; fp32 also works, just slower
N = 128                         # new tokens to generate
PROMPT = "The quick brown fox jumps over the lazy dog. " * 25   # about 250 tokens


def sync():
    torch.cuda.synchronize()


def timeit(fn, warmup=1, runs=3):
    for _ in range(warmup):
        fn()
    sync()
    times = []
    for _ in range(runs):
        t = time.perf_counter()
        fn()
        sync()
        times.append(time.perf_counter() - t)
    return min(times)           # best run is the least noisy


@torch.no_grad()
def cached_split(model, ids, n):
    """Time prefill and decode separately for the cached path."""
    cache = KV_cache(model.config.layers)
    sync(); t0 = time.perf_counter()
    logits = model(ids, cache)                       # prefill
    nxt = sample(logits, temperature=0)
    sync(); t1 = time.perf_counter()
    for _ in range(n - 1):                           # decode
        logits = model(nxt[:, None], cache)
        nxt = sample(logits, temperature=0)
    sync(); t2 = time.perf_counter()
    return t1 - t0, t2 - t1


if __name__ == "__main__":
    tok = AutoTokenizer.from_pretrained(P)
    ids = tok(PROMPT, return_tensors="pt").input_ids.cuda()
    mine, _ = load(P, DTYPE)
    hf = AutoModelForCausalLM.from_pretrained(P, dtype=DTYPE).cuda().eval()
    print(f"prompt tokens: {ids.size(1)}, new tokens: {N}, dtype: {DTYPE}\n")

    with torch.no_grad():
        t_naive = timeit(lambda: generate_naive(mine, ids, N, temperature=0), runs=1)
        t_cached = timeit(lambda: generate_cached(mine, ids, N, temperature=0))
        t_hf = timeit(lambda: hf.generate(ids, max_new_tokens=N, min_new_tokens=N,
                                          do_sample=False, use_cache=True))

    cached_split(mine, ids, N)                       # warmup
    t_pre, t_dec = cached_split(mine, ids, N)

    print(f"{'naive':8s} {N / t_naive:8.1f} tok/s   total {t_naive:.2f}s")
    print(f"{'cached':8s} {N / t_cached:8.1f} tok/s   total {t_cached:.2f}s")
    print(f"{'hf':8s} {N / t_hf:8.1f} tok/s   total {t_hf:.2f}s")
    print(f"\ncached prefill: {t_pre * 1000:.1f} ms  (time to first token)")
    print(f"cached decode : {(N - 1) / t_dec:.1f} tok/s  ({t_dec / (N - 1) * 1000:.2f} ms/token)")
    print(f"speedup cached vs naive: {t_naive / t_cached:.1f}x")