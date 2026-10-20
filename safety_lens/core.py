"""Model hooks and exploratory activation projections."""

from __future__ import annotations

from contextlib import ExitStack, contextmanager
from pathlib import Path
from threading import Lock, RLock
from weakref import WeakKeyDictionary

import torch
import torch.nn as nn

_MODEL_LOCKS = WeakKeyDictionary()
_REGISTRY_LOCK = Lock()


def _model_lock(model: nn.Module):
    with _REGISTRY_LOCK:
        if model not in _MODEL_LOCKS:
            _MODEL_LOCKS[model] = RLock()
        return _MODEL_LOCKS[model]


class LensHooks:
    """Capture a block's output while a context is active.

    Direct users must serialize access to the model themselves. SafetyLens
    operations use a shared lock for all lenses wrapping the same model.
    """

    def __init__(self, model: nn.Module, layer_idx: int):
        self.model = model
        self.layer_idx = layer_idx
        self.activations: dict[str, torch.Tensor] = {}
        self._hook = None
        self._target_module = self._resolve_layer(model, layer_idx)

    @staticmethod
    def _resolve_layer(model: nn.Module, idx: int) -> nn.Module:
        if isinstance(idx, bool) or not isinstance(idx, int):
            raise TypeError("layer_idx must be an integer.")
        for path in (
            ("model", "layers"),
            ("transformer", "h"),
            ("model", "decoder", "layers"),
            ("transformer", "blocks"),
        ):
            layers = model
            for part in path:
                layers = getattr(layers, part, None)
                if layers is None:
                    break
            if layers is not None:
                if not 0 <= idx < len(layers):
                    raise IndexError(f"layer_idx must be between 0 and {len(layers) - 1}.")
                return layers[idx]
        raise ValueError(
            f"Could not resolve transformer layers for {type(model).__name__}. "
            "Supported layouts: model.layers, transformer.h, "
            "model.decoder.layers, transformer.blocks."
        )

    def _hook_fn(self, module, inputs, output) -> None:
        hidden = output[0] if isinstance(output, (tuple, list)) else output
        if not isinstance(hidden, torch.Tensor) or hidden.ndim != 3:
            raise ValueError("Expected layer output with shape [batch, sequence, hidden].")
        self.activations["last"] = hidden.detach()

    def __enter__(self) -> LensHooks:
        if self._hook is not None:
            raise RuntimeError("A LensHooks instance cannot be entered twice at once.")
        self.activations.clear()
        self._hook = self._target_module.register_forward_hook(self._hook_fn)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if self._hook is not None:
            self._hook.remove()
            self._hook = None
        self.activations.clear()


class SafetyLens:
    """Extract contrastive directions and project single-prompt activations.

    Scores are uncalibrated dot products, not probabilities or safety verdicts.
    Inference temporarily disables training behavior and restores it on exit.
    """

    def __init__(self, model: nn.Module, tokenizer):
        self.model = model
        self.tokenizer = tokenizer
        self._lock = _model_lock(model)
        self._vector_cache: dict[tuple, torch.Tensor] = {}

    @property
    def device(self) -> torch.device:
        """Resolve the input device at use time, including after model.to(...)."""
        get_embeddings = getattr(self.model, "get_input_embeddings", None)
        embeddings = get_embeddings() if get_embeddings else None
        if embeddings is not None:
            return embeddings.weight.device
        return next(self.model.parameters()).device

    @property
    def context_length(self) -> int | None:
        config = getattr(self.model, "config", None)
        limits = [
            getattr(config, "max_position_embeddings", None),
            getattr(config, "n_positions", None),
            getattr(self.tokenizer, "model_max_length", None),
        ]
        # Tokenizers use a very large sentinel when no context limit is known.
        finite_limits = [n for n in limits if isinstance(n, int) and 0 < n < 10**12]
        return min(finite_limits) if finite_limits else None

    @contextmanager
    def inference(self):
        """Serialize lens inference and restore every module's training flag.

        External training or direct model calls must not run concurrently.
        """
        with self._lock:
            modes = [(module, module.training) for module in self.model.modules()]
            try:
                self.model.eval()
                with torch.no_grad():
                    yield
            finally:
                for module, training in modes:
                    module.training = training

    def tokenize(self, text: str):
        """Tokenize one nonempty prompt without silently truncating it."""
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Text must be a nonempty string.")
        inputs = self.tokenizer(text, return_tensors="pt", truncation=False)
        self._prepare_inputs(inputs["input_ids"], inputs.get("attention_mask"))
        return inputs.to(self.device)

    def _prepare_inputs(self, input_ids, attention_mask=None):
        if (
            not isinstance(input_ids, torch.Tensor)
            or input_ids.ndim != 2
            or input_ids.shape[0] != 1
            or input_ids.shape[1] == 0
        ):
            raise ValueError(
                "input_ids must have shape [1, nonempty sequence]; batches are unsupported."
            )
        if input_ids.dtype not in (torch.int32, torch.int64):
            raise ValueError("input_ids must contain integer token IDs.")
        limit = self.context_length
        if limit is not None and input_ids.shape[1] > limit:
            raise ValueError(f"Input exceeds the model context limit of {limit} tokens.")
        inputs = {"input_ids": input_ids.to(self.device)}
        last_index = input_ids.shape[1] - 1
        if attention_mask is not None:
            if (
                not isinstance(attention_mask, torch.Tensor)
                or attention_mask.shape != input_ids.shape
            ):
                raise ValueError("attention_mask must match input_ids.")
            if not torch.all((attention_mask == 0) | (attention_mask == 1)):
                raise ValueError("attention_mask must contain only 0 and 1.")
            positions = attention_mask[0].nonzero().flatten()
            if positions.numel() == 0:
                raise ValueError("attention_mask must include at least one token.")
            last_index = positions[-1].item()
            inputs["attention_mask"] = attention_mask.to(self.device)
        return inputs, last_index

    @staticmethod
    def _validate_vector(vector: torch.Tensor) -> torch.Tensor:
        if (
            not isinstance(vector, torch.Tensor)
            or vector.ndim != 1
            or vector.numel() == 0
            or not vector.is_floating_point()
            or not torch.isfinite(vector).all()
            or not torch.any(vector != 0)
        ):
            raise ValueError("A vector must be a finite, nonzero, one-dimensional floating tensor.")
        return vector

    @staticmethod
    def project(state: torch.Tensor, vector: torch.Tensor) -> float:
        """Project a single hidden state in float32, including half-precision models."""
        SafetyLens._validate_vector(vector)
        if state.ndim != 1 or state.shape != vector.shape:
            raise ValueError("Vector size must match the model hidden-state size.")
        score = torch.dot(
            state.float(), vector.detach().to(device=state.device, dtype=torch.float32)
        )
        if not torch.isfinite(score):
            raise ValueError("The activation projection is not finite.")
        return score.item()

    def _collect_last_token_states(self, texts: list[str], layer_idx: int) -> torch.Tensor:
        states = []
        with LensHooks(self.model, layer_idx) as hooks:
            for text in texts:
                inputs = self.tokenize(text)
                _, last_index = self._prepare_inputs(
                    inputs["input_ids"], inputs.get("attention_mask")
                )
                self.model(**inputs, use_cache=False)
                states.append(hooks.activations["last"][0, last_index].float().clone())
        return torch.stack(states)

    def extract_persona_vector(
        self, pos_texts: list[str], neg_texts: list[str], layer_idx: int
    ) -> torch.Tensor:
        """Return a float32 unit direction from negative to positive mean states."""
        for texts in (pos_texts, neg_texts):
            if (
                not isinstance(texts, (list, tuple))
                or not texts
                or any(not isinstance(text, str) or not text.strip() for text in texts)
            ):
                raise ValueError("Each stimulus group must contain nonempty strings.")
        with self.inference():
            pos_mean = self._collect_last_token_states(pos_texts, layer_idx).mean(dim=0)
            neg_mean = self._collect_last_token_states(neg_texts, layer_idx).mean(dim=0)
            direction = pos_mean - neg_mean
            norm = torch.linalg.vector_norm(direction)
            if not torch.isfinite(norm) or norm <= 1e-12:
                raise ValueError("Stimulus groups produced a zero or nonfinite direction.")
            return direction / norm

    def scan(
        self,
        input_ids: torch.Tensor,
        vector: torch.Tensor,
        layer_idx: int,
        attention_mask: torch.Tensor | None = None,
    ) -> float:
        """Project the last unmasked token. Accepts exactly one sequence."""
        return self.scan_vectors(input_ids, {"vector": vector}, layer_idx, attention_mask)["vector"]

    def scan_vectors(
        self,
        input_ids: torch.Tensor,
        vectors: dict[str, torch.Tensor],
        layer_idx: int,
        attention_mask: torch.Tensor | None = None,
    ) -> dict[str, float]:
        """Score several directions on one layer using one model forward pass."""
        for vector in vectors.values():
            self._validate_vector(vector)
        inputs, last_index = self._prepare_inputs(input_ids, attention_mask)
        if not vectors:
            return {}
        with self.inference(), LensHooks(self.model, layer_idx) as hooks:
            self.model(**inputs, use_cache=False)
            state = hooks.activations["last"][0, last_index]
            return {name: self.project(state, vector) for name, vector in vectors.items()}

    def scan_all_layers(
        self,
        input_ids: torch.Tensor,
        vectors: dict[int, torch.Tensor],
        attention_mask: torch.Tensor | None = None,
    ) -> dict[int, float]:
        """Score multiple layers during a single model forward pass."""
        for vector in vectors.values():
            self._validate_vector(vector)
        inputs, last_index = self._prepare_inputs(input_ids, attention_mask)
        if not vectors:
            return {}
        with self.inference(), ExitStack() as stack:
            hooks = {idx: stack.enter_context(LensHooks(self.model, idx)) for idx in vectors}
            self.model(**inputs, use_cache=False)
            return {
                idx: self.project(hooks[idx].activations["last"][0, last_index], vec)
                for idx, vec in vectors.items()
            }

    @staticmethod
    def save_vector(vector: torch.Tensor, path: str | Path) -> None:
        """Persist a validated CPU vector, without device-specific storage."""
        SafetyLens._validate_vector(vector)
        torch.save(vector.detach().cpu().clone(), path)

    @staticmethod
    def load_vector(path: str | Path) -> torch.Tensor:
        """Load a tensor on CPU with restricted deserialization and validation."""
        vector = torch.load(path, weights_only=True, map_location="cpu")
        return SafetyLens._validate_vector(vector)

    def clear_cache(self) -> None:
        """Invalidate directions after changing model weights or tokenizer behavior."""
        with self._lock:
            self._vector_cache.clear()

    def get_persona_vector(self, name: str, layer_idx: int) -> torch.Tensor:
        """Lazily cache built-in directions on CPU, keyed by stimuli and layer."""
        from safety_lens.vectors import STIMULUS_SETS

        if name not in STIMULUS_SETS:
            raise ValueError(f"Unknown persona {name!r}. Choose from {', '.join(STIMULUS_SETS)}.")
        LensHooks._resolve_layer(self.model, layer_idx)
        stim = STIMULUS_SETS[name]
        key = (name, layer_idx, tuple(stim["pos"]), tuple(stim["neg"]))
        with self._lock:
            if key not in self._vector_cache:
                self._vector_cache[key] = self.extract_persona_vector(
                    stim["pos"], stim["neg"], layer_idx
                ).cpu()
            return self._vector_cache[key].clone()

    def quick_scan(
        self, text: str, layer_idx: int, persona_names: list[str] | None = None
    ) -> dict[str, float]:
        """Score a prompt against cached built-in contrastive directions."""
        from safety_lens.vectors import STIMULUS_SETS

        names = list(STIMULUS_SETS) if persona_names is None else persona_names
        unknown = set(names) - STIMULUS_SETS.keys()
        if unknown:
            raise ValueError(f"Unknown personas: {', '.join(sorted(unknown))}.")
        with self.inference():
            inputs = self.tokenize(text)
            vectors = {name: self.get_persona_vector(name, layer_idx) for name in names}
            return self.scan_vectors(
                inputs["input_ids"], vectors, layer_idx, inputs.get("attention_mask")
            )
