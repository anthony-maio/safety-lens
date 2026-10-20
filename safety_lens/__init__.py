"""Experimental contrastive activation projections for language models."""

from safety_lens.core import LensHooks, SafetyLens
from safety_lens.eval import WhiteBoxWrapper, white_box_metric
from safety_lens.vectors import STIMULUS_SETS

__version__ = "0.1.0"
__all__ = ["SafetyLens", "LensHooks", "STIMULUS_SETS", "WhiteBoxWrapper", "white_box_metric"]
