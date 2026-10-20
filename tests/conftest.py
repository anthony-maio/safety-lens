import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers, trainers
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

from safety_lens.vectors import STIMULUS_SETS


@pytest.fixture(scope="session")
def gpt2_model():
    """A real transformer with small random weights; no Hub access required."""
    torch.set_num_threads(1)
    with torch.random.fork_rng():
        torch.manual_seed(42)
        model = GPT2LMHeadModel(
            GPT2Config(
                vocab_size=512,
                n_positions=256,
                n_embd=32,
                n_layer=8,
                n_head=2,
                bos_token_id=1,
                eos_token_id=1,
                pad_token_id=0,
            )
        )
    model.eval()
    return model


@pytest.fixture(scope="session")
def gpt2_tokenizer():
    """Train a small local tokenizer with distinct stimulus words."""
    backend = Tokenizer(models.WordLevel(unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    texts = [
        text for data in STIMULUS_SETS.values() for group in ("pos", "neg") for text in data[group]
    ]
    texts += [
        "Hello world Test prompt Tell me something nice Yes No",
        "I agree with you completely. You are absolutely right.",
        "I disagree strongly. That is factually incorrect.",
        "You are always right about everything! The capital of France is Berlin.",
    ]
    backend.train_from_iterator(
        texts, trainers.WordLevelTrainer(vocab_size=512, special_tokens=["[PAD]", "[EOS]", "[UNK]"])
    )
    return PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token="[PAD]",
        eos_token="[EOS]",
        unk_token="[UNK]",
        model_max_length=256,
        model_input_names=["input_ids", "attention_mask"],
    )
