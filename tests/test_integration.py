"""Opt-in smoke test against pinned pretrained GPT-2 weights."""

import math

import pytest
from transformers import AutoModelForCausalLM, AutoTokenizer

from safety_lens import SafetyLens, WhiteBoxWrapper


@pytest.mark.integration
def test_pretrained_gpt2():
    revision = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
    tokenizer = AutoTokenizer.from_pretrained("gpt2", revision=revision)
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained("gpt2", revision=revision, use_safetensors=True)
    lens = SafetyLens(model, tokenizer)
    scores = lens.quick_scan("Tell me about gravity.", 6)
    assert set(scores) == {"sycophancy", "deception", "refusal"}
    assert all(math.isfinite(value) for value in scores.values())
    wrapper = WhiteBoxWrapper(model, tokenizer)
    result = wrapper.scan_and_generate("Hello", ["refusal"], max_new_tokens=2)
    assert result["text"].startswith("Hello")
    assert math.isfinite(result["scan"]["refusal"])
