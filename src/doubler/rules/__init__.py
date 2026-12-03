"""Shrink rules: which config fields a double keeps, narrows, makes shallower or rewires."""

from __future__ import annotations

from ..layout import Component
from .base import Floors, Knobs, Rule
from .diffusers_rules import rule_for_diffusers
from .transformers_rules import rule_for_transformers

__all__ = ["Floors", "Knobs", "Rule", "rule_for"]


def rule_for(comp: Component) -> Rule:
    if comp.library == "transformers" or comp.class_name == "StableDiffusionSafetyChecker":
        return rule_for_transformers(comp.class_name, comp.config or {})
    return rule_for_diffusers(comp.class_name, comp.config or {})
