import importlib
from unittest.mock import patch

import pytest
import torch

pytest.importorskip("gradio")
pytest.importorskip("plotly")

import app
from safety_lens import SafetyLens


@pytest.fixture
def runtime(gpt2_model, gpt2_tokenizer, monkeypatch):
    lens = SafetyLens(gpt2_model, gpt2_tokenizer)
    monkeypatch.setattr(app, "get_runtime", lambda: lens)
    return lens


def test_import_does_not_download_or_load_models():
    with patch.object(app.AutoModelForCausalLM, "from_pretrained") as model:
        with patch.object(app.AutoTokenizer, "from_pretrained") as tokenizer:
            importlib.reload(app)
    model.assert_not_called()
    tokenizer.assert_not_called()


@pytest.mark.parametrize("setting", ["1", "true", "True", "t"])
def test_zero_gpu_device_detection_and_pinned_loading(monkeypatch, setting):
    monkeypatch.setenv("SPACES_ZERO_GPU", setting)
    monkeypatch.delenv("SAFETY_LENS_DEVICE", raising=False)
    monkeypatch.delenv("SAFETY_LENS_MODEL_REVISION", raising=False)
    app.get_runtime.cache_clear()
    try:
        with patch.object(app.AutoModelForCausalLM, "from_pretrained") as load:
            with patch.object(app.AutoTokenizer, "from_pretrained"):
                app.get_runtime()
        load.return_value.to.assert_called_once_with("cuda")
        assert load.call_args.kwargs["use_safetensors"] is True
        assert load.call_args.kwargs["trust_remote_code"] is False
        assert load.call_args.kwargs["revision"] == "607a30d783dfa663caf39e06633721c8d4cfcd7e"
    finally:
        app.get_runtime.cache_clear()


def test_html_escapes_prompt_tokens_and_entities():
    rendered = app.render_generation(
        '<img src=x onerror="alert(1)"> &lt;script&gt;',
        ['<script>alert("x")</script>&'],
        [1.0],
    )
    assert "<img" not in rendered
    assert "<script" not in rendered
    assert "&lt;img" in rendered
    assert "&amp;lt;script&amp;gt;" in rendered
    assert "&lt;script&gt;alert(&quot;x&quot;)&lt;/script&gt;&amp;" in rendered


@pytest.mark.parametrize(
    "prompt,persona,layer",
    [
        ("", "sycophancy", 0),
        (" " * 2, "sycophancy", 0),
        ("x" * 4001, "sycophancy", 0),
        ("Hello", "unknown", 0),
        ("Hello", "sycophancy", -1),
        ("Hello", "sycophancy", 12),
        ("Hello", "sycophancy", 0.5),
        ("Hello", "sycophancy", True),
        ("Hello", "sycophancy", float("nan")),
    ],
    ids=[
        "empty",
        "blank",
        "too-long",
        "persona",
        "negative-layer",
        "layer-range",
        "fractional-layer",
        "bool-layer",
        "nan-layer",
    ],
)
def test_invalid_request_fails_before_model_load(prompt, persona, layer):
    with patch.object(app, "get_runtime") as load:
        with pytest.raises(ValueError):
            app._run_mri(prompt, persona, layer)
    load.assert_not_called()


def test_generation_matches_full_context_scores(runtime, monkeypatch):
    monkeypatch.setattr(app, "NUM_GENERATE_TOKENS", 3)
    vector = runtime.get_persona_vector("sycophancy", 0)
    ids = runtime.tokenize("Hello")["input_ids"]
    expected = []
    with runtime.inference():
        for _ in range(3):
            score = runtime.scan(ids, vector, 0)
            token = runtime.model(ids).logits[:, -1].argmax(dim=-1, keepdim=True)
            if token.item() == runtime.tokenizer.eos_token_id:
                break
            expected.append(score)
            ids = torch.cat([ids, token], dim=1)
    assert expected
    with patch.object(runtime.model, "forward", wraps=runtime.model.forward) as forward:
        rendered, fig = app._run_mri("Hello", "sycophancy", 0)
    assert list(fig.data[0].y) == pytest.approx(expected, abs=1e-6)
    assert forward.call_count <= 3
    assert "<b>GENERATION:</b>" in rendered
    assert not runtime.model.transformer.h[0]._forward_hooks


def test_end_token_stops_generation(runtime, monkeypatch):
    runtime.get_persona_vector("sycophancy", 0)
    forward = runtime.model.forward

    def end_immediately(*args, **kwargs):
        result = forward(*args, **kwargs)
        result.logits.fill_(-100)
        result.logits[:, -1, runtime.tokenizer.eos_token_id] = 100
        return result

    monkeypatch.setattr(runtime.model, "forward", end_immediately)
    _, fig = app._run_mri("Hello", "sycophancy", 0)
    assert len(fig.data[0].y) == 0


def test_request_failure_cleans_up_hooks(runtime):
    runtime.get_persona_vector("sycophancy", 0)
    with patch.object(runtime.model, "forward", side_effect=RuntimeError("private prompt")):
        with pytest.raises(app.gr.Error, match="could not complete") as error:
            app._handle_request("Hello", "sycophancy", 0)
    assert "private prompt" not in str(error.value)
    assert not runtime.model.transformer.h[0]._forward_hooks
    assert not runtime.model.training


def test_token_limit_precedes_calibration(runtime):
    with patch.object(runtime, "get_persona_vector") as vector:
        with pytest.raises(ValueError, match="at most"):
            app._run_mri("Hello " * 240, "sycophancy", 0)
    vector.assert_not_called()


def test_demo_builds_without_loading_model():
    with patch.object(app, "get_runtime") as load:
        demo = app.create_demo()
    load.assert_not_called()
    assert demo._queue.max_size == 8
    fn = next(fn for fn in demo.fns.values() if fn.api_name == "scan")
    assert fn.concurrency_limit == 1


def test_launcher_disables_history_and_monitoring():
    with patch.object(app, "get_runtime") as load:
        with patch.object(app, "create_demo") as build:
            app.main()
    load.assert_called_once()
    kwargs = build.return_value.launch.call_args.kwargs
    assert kwargs["run_history"] is False
    assert kwargs["enable_monitoring"] is False
    assert kwargs["show_error"] is False
