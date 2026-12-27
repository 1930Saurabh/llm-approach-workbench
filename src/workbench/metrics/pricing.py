
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class ModelPricing:
    price_input_per_1m: float | None
    price_output_per_1m: float | None


class PricingEngine:
    """Calculate LLM costs using configured model prices."""

    def __init__(self, config_path: str | Path):
        self.config_path = Path(config_path)
        self.models = self._load_config()

    def _load_config(self) -> dict[str, Any]:
        with self.config_path.open("r", encoding="utf-8") as file:
            config = yaml.safe_load(file) or {}

        return config.get("models", {})

    def get_pricing(self, model: str) -> ModelPricing:
        if model not in self.models:
            raise ValueError(f"Unknown model: {model}")

        config = self.models[model]

        return ModelPricing(
            price_input_per_1m=config.get("price_input_per_1m"),
            price_output_per_1m=config.get("price_output_per_1m"),
        )

    def calculate_cost(
        self,
        model: str,
        input_tokens: int,
        output_tokens: int,
    ) -> float | None:

        if input_tokens < 0 or output_tokens < 0:
            raise ValueError("Token counts cannot be negative")

        pricing = self.get_pricing(model)

        if (
            pricing.price_input_per_1m is None
            or pricing.price_output_per_1m is None
        ):
            return None

        input_cost = (
            input_tokens * pricing.price_input_per_1m / 1_000_000
        )

        output_cost = (
            output_tokens * pricing.price_output_per_1m / 1_000_000
        )

        return input_cost + output_cost
