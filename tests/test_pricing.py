
import pytest

from workbench.metrics.pricing import PricingEngine


def test_null_prices_return_none():
    engine = PricingEngine("config/models.yaml")

    result = engine.calculate_cost(
        "mock-model",
        input_tokens=1000,
        output_tokens=500,
    )

    assert result is None


def test_cost_calculation(tmp_path):
    config = tmp_path / "models.yaml"

    config.write_text(
        """
models:
  test-model:
    price_input_per_1m: 2.0
    price_output_per_1m: 4.0
""",
        encoding="utf-8",
    )

    engine = PricingEngine(config)

    result = engine.calculate_cost(
        "test-model",
        input_tokens=1_000_000,
        output_tokens=1_000_000,
    )

    assert result == 6.0


def test_unknown_model_raises_error():
    engine = PricingEngine("config/models.yaml")

    with pytest.raises(ValueError):
        engine.calculate_cost("unknown-model", 100, 100)


def test_negative_tokens_are_rejected():
    engine = PricingEngine("config/models.yaml")

    with pytest.raises(ValueError):
        engine.calculate_cost("mock-model", -100, 100)
