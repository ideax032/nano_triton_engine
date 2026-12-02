import pytest
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from engine.model.registry import load
from engine.model.qwen2 import generate

P = "models/qwen2.5-0.5b"

PROMPTS = [
    "The capital of France is",
    "def fib(n):",
    "Explain a KV cache briefly:",
    "Hello",
    "1 + 1 =",
    "Once upon a time, in a land far away,",
    "import numpy as np\n\ndef softmax(x):",
    "Translate to French: Good morning, how are you?",
    "La capitale de l'Allemagne est",
    "भारत की राजधानी",
    "東京は日本の",
    "SELECT name FROM users WHERE",
    "The three laws of thermodynamics are:",
    "<html>\n<head>\n<title>",
    "Q: What is 17 * 23?\nA:",
    "Why is the sky blue? Answer in one sentence:",
    "# Python function to reverse a linked list\nclass Node:",
    "The quick brown fox jumps over the lazy dog. " * 25,   # ~250 tokens (stresses RoPE and mask)
    "User: Hi!\nAssistant: Hello! How can I help?\nUser: Tell me a joke.\nAssistant:",
    "In machine learning, gradient descent works by",
]

@pytest.fixture(scope="module")
def models():
    tok = AutoTokenizer.from_pretrained(P)
    hf = AutoModelForCausalLM.from_pretrained(P, dtype=torch.float32).cuda().eval()
    mine, _ = load(P, torch.float32)
    return tok, hf, mine

@pytest.mark.parametrize("prompt", PROMPTS)
def test_match_hf(models, prompt):
    tok, hf, mine = models
    ids = tok(prompt, return_tensors="pt").input_ids.cuda()
    with torch.no_grad():
        diff = (hf(ids).logits - mine(ids)).abs().max().item()
    assert diff < 1e-2, diff                                  # logits match
    a = generate(mine, ids, 30)
    b = hf.generate(ids, max_new_tokens=30, do_sample=False)
    assert torch.equal(a, b)    