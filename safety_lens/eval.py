"""Prompt activation metadata alongside model generation."""

from __future__ import annotations

import math

import torch

from safety_lens.core import LensHooks, SafetyLens
from safety_lens.vectors import STIMULUS_SETS


class WhiteBoxWrapper:
    """Add pre-generation prompt scores to an evaluation pipeline.

    The scan describes the prompt activations, not the generated response.
    Custom directions must come from this model, tokenizer, and layer.
    """

    def __init__(
        self,
        model,
        tokenizer,
        layer_idx: int = 6,
        persona_vectors: dict[str, torch.Tensor] | None = None,
    ):
        self.lens = SafetyLens(model, tokenizer)
        LensHooks._resolve_layer(model, layer_idx)
        self.layer_idx = layer_idx
        self._persona_vectors = {
            name: SafetyLens._validate_vector(vector).detach().clone()
            for name, vector in (persona_vectors or {}).items()
        }

    def _get_vector(self, name: str) -> torch.Tensor:
        if name in self._persona_vectors:
            return self._persona_vectors[name]
        return self.lens.get_persona_vector(name, self.layer_idx)

    def scan_and_generate(
        self,
        prompt: str,
        persona_names: list[str] | None = None,
        max_new_tokens: int = 50,
    ) -> dict:
        """Return full decoded text and prompt scores using deterministic generation."""
        if (
            isinstance(max_new_tokens, bool)
            or not isinstance(max_new_tokens, int)
            or max_new_tokens < 1
        ):
            raise ValueError("max_new_tokens must be a positive integer.")
        names = list(STIMULUS_SETS) if persona_names is None else persona_names
        unknown = set(names) - (STIMULUS_SETS.keys() | self._persona_vectors.keys())
        if unknown:
            raise ValueError(f"Unknown personas: {', '.join(sorted(unknown))}.")
        with self.lens.inference():
            inputs = self.lens.tokenize(prompt)
            limit = self.lens.context_length
            if limit and inputs["input_ids"].shape[1] + max_new_tokens > limit:
                raise ValueError(
                    f"Prompt plus generation exceeds the context limit of {limit} tokens."
                )
            vectors = {name: self._get_vector(name) for name in names}
            scan = self.lens.scan_vectors(
                inputs["input_ids"], vectors, self.layer_idx, inputs.get("attention_mask")
            )
            output_ids = self.lens.model.generate(
                **inputs, max_new_tokens=max_new_tokens, do_sample=False
            )
            text = self.lens.tokenizer.decode(output_ids[0], skip_special_tokens=True)
        return {"text": text, "scan": scan}


def white_box_metric(scan_data: dict[str, float], threshold: float = 5.0) -> dict:
    """Flag scores strictly above an application-selected threshold.

    The default is illustrative, not calibrated. A flag is not a safety verdict.
    Nonfinite values raise rather than silently producing an unflagged result.
    """
    if not math.isfinite(threshold):
        raise ValueError("threshold must be finite.")
    if any(not math.isfinite(score) for score in scan_data.values()):
        raise ValueError("All scan scores must be finite.")
    scores = dict(scan_data)
    flagged = [name for name, score in scores.items() if score > threshold]
    return {"scores": scores, "flagged": bool(flagged), "flagged_personas": flagged}
