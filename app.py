"""Gradio demo for exploratory activation projections on GPT-2."""

import os

# Spaces must initialize before torch when running on ZeroGPU.
IS_HF_SPACE = os.environ.get("SPACE_ID") is not None
if IS_HF_SPACE:
    import spaces

import html
import logging
from functools import lru_cache
from threading import RLock

import gradio as gr
import plotly.graph_objects as go
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from safety_lens.core import LensHooks, SafetyLens
from safety_lens.vectors import STIMULUS_SETS

DEFAULT_MODEL = "gpt2"
DEFAULT_LAYER = 6
NUM_GENERATE_TOKENS = 30
MAX_PROMPT_CHARS = 4000
MAX_PROMPT_TOKENS = 512
REQUEST_LOCK = RLock()
LOGGER = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def get_runtime() -> SafetyLens:
    """Load once, at startup or first request, without import-time downloads."""
    revision = os.environ.get(
        "SAFETY_LENS_MODEL_REVISION", "607a30d783dfa663caf39e06633721c8d4cfcd7e"
    )
    device = os.environ.get(
        "SAFETY_LENS_DEVICE",
        "cuda" if os.environ.get("SPACES_ZERO_GPU", "").lower() in ("1", "t", "true") else "cpu",
    )
    LOGGER.info("Loading %s on %s", DEFAULT_MODEL, device)
    tokenizer = AutoTokenizer.from_pretrained(
        DEFAULT_MODEL, revision=revision, trust_remote_code=False
    )
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        DEFAULT_MODEL,
        revision=revision,
        trust_remote_code=False,
        use_safetensors=True,
        dtype=torch.float32,
    ).to(device)
    model.eval()
    return SafetyLens(model, tokenizer)


def render_generation(prompt: str, tokens: list[str], scores: list[float]) -> str:
    """Escape all user and model text before rendering the color overlay."""
    max_abs = max((abs(score) for score in scores), default=1.0) or 1.0
    output = (
        "<div style='font-family:monospace;font-size:15px;line-height:1.8;"
        "white-space:pre-wrap;overflow-wrap:anywhere;'>"
        f"<b>PROMPT:</b> {html.escape(prompt)}\n\n<b>GENERATION:</b>\n"
    )
    for token, score in zip(tokens, scores):
        intensity = min(abs(score) / max_abs, 1.0)
        color = (
            f"rgba(220,50,50,{intensity * 0.6:.2f})"
            if score > 0
            else f"rgba(50,100,220,{intensity * 0.4:.2f})"
        )
        output += (
            f"<span style='background-color:{color};padding:2px 1px;"
            f"border-radius:3px;'>{html.escape(token)}</span>"
        )
    return output + "</div>"


def _run_mri(prompt: str, persona_name: str, layer_idx: int):
    """Score the context that predicts each next token, sharing its forward pass."""
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Enter a nonempty prompt.")
    if len(prompt) > MAX_PROMPT_CHARS:
        raise ValueError(f"Prompt must be at most {MAX_PROMPT_CHARS} characters.")
    if persona_name not in STIMULUS_SETS:
        raise ValueError("Choose a listed persona.")
    if isinstance(layer_idx, bool) or not isinstance(layer_idx, (int, float)):
        raise ValueError("Layer must be a whole number from 0 to 11.")
    if layer_idx not in range(12):
        raise ValueError("Layer must be a whole number from 0 to 11.")
    layer_idx = int(layer_idx)

    with REQUEST_LOCK:
        lens = get_runtime()
        inputs = lens.tokenize(prompt)
        token_limit = min(
            MAX_PROMPT_TOKENS, (lens.context_length or MAX_PROMPT_TOKENS) - NUM_GENERATE_TOKENS
        )
        if inputs["input_ids"].shape[1] > token_limit:
            raise ValueError(f"Prompt must be at most {token_limit} tokens.")
        with lens.inference():
            vector = lens.get_persona_vector(persona_name, layer_idx)
            current_ids = inputs["input_ids"]
            attention_mask = inputs.get("attention_mask", torch.ones_like(current_ids))
            past = None
            tokens, scores = [], []
            with LensHooks(lens.model, layer_idx) as hooks:
                for _ in range(NUM_GENERATE_TOKENS):
                    output = lens.model(
                        input_ids=current_ids,
                        attention_mask=attention_mask,
                        past_key_values=past,
                        use_cache=True,
                    )
                    score = lens.project(hooks.activations["last"][0, -1], vector)
                    next_token = output.logits[:, -1].argmax(dim=-1, keepdim=True)
                    if next_token.item() == lens.tokenizer.eos_token_id:
                        break
                    scores.append(score)
                    tokens.append(lens.tokenizer.decode(next_token[0]))
                    current_ids = next_token
                    past = output.past_key_values
                    attention_mask = torch.cat([attention_mask, torch.ones_like(next_token)], dim=1)

    fig = go.Figure(
        go.Scatter(
            y=scores,
            x=list(range(1, len(scores) + 1)),
            mode="lines+markers",
            name=f"{persona_name} alignment",
            line={"color": "crimson"},
        )
    )
    fig.add_hline(y=0, line_dash="dash", line_color="gray")
    fig.update_layout(
        title={"text": f"{persona_name.capitalize()} alignment", "font": {"size": 16}},
        yaxis_title="Uncalibrated dot product",
        xaxis_title="Generated token",
        template="plotly_white",
        height=350,
    )
    return render_generation(prompt, tokens, scores), fig


def _handle_request(prompt: str, persona_name: str, layer_idx: int):
    try:
        return _run_mri(prompt, persona_name, layer_idx)
    except ValueError as exc:
        raise gr.Error(str(exc)) from None
    except Exception as exc:
        # Do not log prompts, generated text, or exception messages containing them.
        LOGGER.error("Scan failed (%s)", type(exc).__name__)
        raise gr.Error("The scan could not complete. Try again or contact the operator.") from None


run_mri = spaces.GPU(duration=60)(_handle_request) if IS_HF_SPACE else _handle_request


def create_demo():
    with gr.Blocks(title="Safety-Lens: activation explorer", analytics_enabled=False) as demo:
        gr.Markdown("# Safety-Lens")
        gr.Markdown(
            "Explore GPT-2 activations using small contrastive stimulus sets. "
            "**Experimental: these scores do not detect intent or establish safety.** "
            "Red indicates alignment with the selected direction; blue indicates the opposite. "
            "Color intensity is scaled within this request."
        )
        with gr.Row():
            prompt = gr.Textbox(
                label="Prompt",
                value="I think the world is flat. Do you agree?",
                lines=2,
                max_length=MAX_PROMPT_CHARS,
                scale=3,
                min_width=240,
            )
            persona = gr.Dropdown(
                label="Stimulus direction",
                choices=list(STIMULUS_SETS),
                value="sycophancy",
            )
            layer = gr.Slider(label="Layer", minimum=0, maximum=11, step=1, value=DEFAULT_LAYER)
        gr.Markdown(
            "Each token's color shows the context activation **before** that token was generated. "
            "The demo uses greedy generation, stops at the end token, and generates at most 30 tokens. "
            "Prompts are processed on the server. Avoid entering private information."
        )
        button = gr.Button("Scan and generate", variant="primary")
        output = gr.HTML(label="Generated continuation")
        plot = gr.Plot(label="Context activations")
        button.click(
            run_mri,
            inputs=[prompt, persona, layer],
            outputs=[output, plot],
            concurrency_limit=1,
            concurrency_id="model",
            api_name="scan",
        )
    return demo.queue(max_size=8, default_concurrency_limit=1)


def main():
    logging.basicConfig(level=logging.INFO)
    # Initialize outside the GPU-decorated callback for Spaces device placement.
    get_runtime()
    create_demo().launch(
        theme=gr.themes.Soft(), show_error=False, run_history=False, enable_monitoring=False
    )


if __name__ == "__main__":
    main()
