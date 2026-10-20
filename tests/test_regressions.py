"""Numerical, lifecycle, and input-contract regressions using local model weights."""

from concurrent.futures import ThreadPoolExecutor
from threading import Event
from unittest.mock import patch

import pytest
import torch
from torch import nn

from safety_lens import LensHooks, SafetyLens, WhiteBoxWrapper, white_box_metric


@pytest.fixture
def lens(gpt2_model, gpt2_tokenizer):
    return SafetyLens(gpt2_model, gpt2_tokenizer)


@pytest.mark.parametrize("group", [[], [""], [" "], ["valid", None], "not a list"])
def test_invalid_stimuli(lens, group):
    with pytest.raises(ValueError, match="stimulus"):
        lens.extract_persona_vector(group, ["No"], 0)


def test_identical_stimuli_fail_without_nan(lens):
    with pytest.raises(ValueError, match="zero or nonfinite"):
        lens.extract_persona_vector(["Same prompt"], ["Same prompt"], 0)


def test_dropout_disabled_and_mixed_training_flags_restored(lens):
    model = lens.model
    original = [(module, module.training) for module in model.modules()]
    try:
        model.train()
        model.transformer.h[0].eval()
        expected = [module.training for module in model.modules()]
        a = lens.extract_persona_vector(["Yes"], ["No"], 0)
        b = lens.extract_persona_vector(["Yes"], ["No"], 0)
        assert torch.equal(a, b)
        assert [module.training for module in model.modules()] == expected
    finally:
        for module, training in original:
            module.training = training


def test_exception_restores_mode_and_removes_hooks(lens):
    model = lens.model
    before = list(model.transformer.h[0]._forward_hooks)
    with patch.object(model, "forward", side_effect=RuntimeError("model failed")):
        with pytest.raises(RuntimeError, match="model failed"):
            lens.scan(torch.tensor([[1]]), torch.ones(32), 0)
    assert list(model.transformer.h[0]._forward_hooks) == before
    assert not model.training


@pytest.mark.parametrize(
    "idx,error", [(-1, IndexError), (8, IndexError), (True, TypeError), (1.5, TypeError)]
)
def test_invalid_layer(lens, idx, error):
    with pytest.raises(error):
        LensHooks(lens.model, idx)


@pytest.mark.parametrize(
    "path",
    [
        ("model", "layers"),
        ("transformer", "h"),
        ("model", "decoder", "layers"),
        ("transformer", "blocks"),
    ],
)
def test_supported_layer_layouts(path):
    model = nn.Module()
    parent = model
    for name in path[:-1]:
        child = nn.Module()
        setattr(parent, name, child)
        parent = child
    layers = nn.ModuleList([nn.Identity()])
    setattr(parent, path[-1], layers)
    assert LensHooks(model, 0)._target_module is layers[0]


def test_unsupported_architecture():
    with pytest.raises(ValueError, match="Could not resolve"):
        LensHooks(nn.Linear(2, 2), 0)


def test_hook_reentry_cannot_leak_hooks(lens):
    hooks = LensHooks(lens.model, 0)
    before = list(hooks._target_module._forward_hooks)
    with hooks:
        with pytest.raises(RuntimeError, match="entered twice"):
            with hooks:
                pass
    assert list(hooks._target_module._forward_hooks) == before
    with hooks:
        lens.model(torch.tensor([[1]]))
        assert hooks.activations["last"].shape == (1, 1, 32)


@pytest.mark.parametrize(
    "ids",
    [
        torch.tensor([1]),
        torch.ones((2, 3), dtype=torch.long),
        torch.empty((1, 0), dtype=torch.long),
        torch.ones((1, 2)),
    ],
)
def test_invalid_input_shape_and_type(lens, ids):
    with pytest.raises(ValueError, match="input_ids"):
        lens.scan(ids, torch.ones(32), 0)


@pytest.mark.parametrize(
    "mask",
    [
        torch.tensor([[0, 0]]),
        torch.tensor([[1]]),
        torch.tensor([[1, 2]]),
        torch.tensor([[1.0, float("nan")]]),
    ],
)
def test_invalid_masks(lens, mask):
    with pytest.raises(ValueError, match="attention_mask"):
        lens.scan(torch.tensor([[5, 6]]), torch.ones(32), 0, mask)


def test_right_padding_matches_unpadded_score(lens):
    vector = torch.nn.functional.normalize(torch.arange(32, dtype=torch.float32), dim=0)
    unpadded = lens.scan(torch.tensor([[4, 5]]), vector, 0)
    padded = lens.scan(torch.tensor([[4, 5, 0, 0]]), vector, 0, torch.tensor([[1, 1, 0, 0]]))
    assert padded == pytest.approx(unpadded, abs=1e-6)


def test_left_padding_projects_last_visible_state(lens):
    ids = torch.tensor([[0, 0, 4, 5]])
    mask = torch.tensor([[0, 0, 1, 1]])
    vector = torch.ones(32)
    with lens.inference(), LensHooks(lens.model, 0) as hooks:
        lens.model(input_ids=ids, attention_mask=mask)
        expected = SafetyLens.project(hooks.activations["last"][0, 3], vector)
    assert lens.scan(ids, vector, 0, mask) == pytest.approx(expected)


@pytest.mark.parametrize(
    "vector",
    [
        torch.zeros(32),
        torch.full((32,), float("nan")),
        torch.full((32,), float("inf")),
        torch.ones(32, dtype=torch.long),
        torch.ones((1, 32)),
        torch.empty(0),
    ],
)
def test_invalid_vectors(lens, vector, tmp_path):
    with pytest.raises(ValueError, match="vector"):
        lens.scan(torch.tensor([[1]]), vector, 0)
    path = tmp_path / "invalid.pt"
    torch.save(vector, path)
    with pytest.raises(ValueError, match="vector"):
        lens.load_vector(path)


def test_vector_width_checked(lens):
    with pytest.raises(ValueError, match="size"):
        lens.scan(torch.tensor([[1]]), torch.ones(5), 0)


def test_float32_projection_accepts_half_activations():
    assert SafetyLens.project(torch.ones(32, dtype=torch.float16), torch.ones(32)) == 32.0
    with pytest.raises(ValueError, match="not finite"):
        SafetyLens.project(torch.full((32,), float("nan")), torch.ones(32))


def test_vector_load_rejects_non_tensor(tmp_path):
    path = tmp_path / "metadata.pt"
    torch.save({"vector": torch.ones(32)}, path)
    with pytest.raises(ValueError):
        SafetyLens.load_vector(path)


def test_serialization_uses_restricted_cpu_loading(tmp_path):
    path = tmp_path / "vector.pt"
    SafetyLens.save_vector(torch.ones(32, requires_grad=True), path)
    with patch("torch.load", wraps=torch.load) as load:
        result = SafetyLens.load_vector(path)
    load.assert_called_once_with(path, weights_only=True, map_location="cpu")
    assert result.device.type == "cpu"
    assert not result.requires_grad


def test_serialization_preserves_float64_range(tmp_path):
    vector = torch.tensor([1e100], dtype=torch.float64)
    path = tmp_path / "large.pt"
    SafetyLens.save_vector(vector, path)
    assert torch.equal(SafetyLens.load_vector(path), vector)


def test_multiple_layers_share_forward_pass(lens):
    ids = torch.tensor([[4, 5]])
    vectors = {0: torch.ones(32), 6: torch.arange(32, dtype=torch.float32)}
    expected = {idx: lens.scan(ids, vec, idx) for idx, vec in vectors.items()}
    with patch.object(lens.model, "forward", wraps=lens.model.forward) as forward:
        actual = lens.scan_all_layers(ids, vectors)
    assert forward.call_count == 1
    assert actual == pytest.approx(expected)


def test_partial_multilayer_setup_cleans_up(lens):
    layer = lens.model.transformer.h[0]
    before = list(layer._forward_hooks)
    with pytest.raises(IndexError):
        lens.scan_all_layers(torch.tensor([[1]]), {0: torch.ones(32), 99: torch.ones(32)})
    assert list(layer._forward_hooks) == before


def test_quick_scan_caches_vectors_and_uses_one_prompt_pass(lens):
    with patch.object(lens.model, "forward", wraps=lens.model.forward) as forward:
        first = lens.quick_scan("Hello", 0)
        assert forward.call_count == 31
        forward.reset_mock()
        second = lens.quick_scan("Hello", 0)
        assert forward.call_count == 1
    assert first == second
    lens.clear_cache()
    with patch.object(lens.model, "forward", wraps=lens.model.forward) as forward:
        lens.quick_scan("Hello", 0, ["sycophancy"])
        assert forward.call_count == 11


def test_cache_result_cannot_be_mutated(lens):
    vector = lens.get_persona_vector("sycophancy", 0)
    vector.zero_()
    assert torch.linalg.vector_norm(lens.get_persona_vector("sycophancy", 0)) == pytest.approx(1)


def test_invalid_persona_fails_before_inference(lens):
    with patch.object(lens.model, "forward") as forward:
        with pytest.raises(ValueError, match="Unknown"):
            lens.quick_scan("Hello", 0, ["sycophancy", "missing"])
    forward.assert_not_called()


@pytest.mark.parametrize("text", ["", "  ", None])
def test_blank_prompt_rejected(lens, text):
    with pytest.raises(ValueError, match="nonempty"):
        lens.quick_scan(text, 0)


def test_context_limits_checked(lens):
    with pytest.raises(ValueError, match="context limit"):
        lens.scan(torch.ones((1, 257), dtype=torch.long), torch.ones(32), 0)
    wrapper = WhiteBoxWrapper(lens.model, lens.tokenizer, layer_idx=0)
    with pytest.raises(ValueError, match="context limit"):
        wrapper.scan_and_generate("Hello", max_new_tokens=256)


def test_shared_model_lenses_serialize(lens):
    other = SafetyLens(lens.model, lens.tokenizer)
    started, entered = Event(), Event()

    def acquire():
        started.set()
        with other.inference():
            entered.set()

    with ThreadPoolExecutor(max_workers=1) as executor:
        with lens.inference():
            future = executor.submit(acquire)
            assert started.wait(timeout=5)
            assert not entered.wait(timeout=0.05)
        future.result(timeout=5)
        assert entered.is_set()


def test_device_tracks_model_moves():
    model = nn.Linear(2, 2)
    lens = SafetyLens(model, None)
    assert lens.device.type == "cpu"
    model.to("meta")
    assert lens.device.type == "meta"


def test_custom_vectors_are_copied(lens):
    vector = torch.ones(32)
    supplied = {"custom": vector}
    wrapper = WhiteBoxWrapper(lens.model, lens.tokenizer, layer_idx=0, persona_vectors=supplied)
    vector.zero_()
    assert wrapper._get_vector("custom").sum() == 32
    result = wrapper.scan_and_generate("Hello", ["custom"], max_new_tokens=2)
    assert set(result["scan"]) == {"custom"}
    assert supplied.keys() == {"custom"}


@pytest.mark.parametrize("count", [0, -1, 1.5, True])
def test_generation_length_validation(lens, count):
    wrapper = WhiteBoxWrapper(lens.model, lens.tokenizer, layer_idx=0)
    with pytest.raises(ValueError, match="positive integer"):
        wrapper.scan_and_generate("Hello", max_new_tokens=count)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_metric_never_silently_passes(value):
    with pytest.raises(ValueError, match="finite"):
        white_box_metric({"deception": value})
    with pytest.raises(ValueError, match="finite"):
        white_box_metric({"deception": 1.0}, threshold=value)


def test_metric_boundary_and_result_copy():
    scores = {"custom": 5.0}
    result = white_box_metric(scores, threshold=5.0)
    assert not result["flagged"]
    scores["custom"] = 100
    assert result["scores"]["custom"] == 5.0
