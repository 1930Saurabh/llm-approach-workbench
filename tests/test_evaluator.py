import json

import pytest

from workbench.metrics.evaluator import QualityEvaluator
from workbench.providers.base import LLMResponse


class FakeJudgeProvider:
    def __init__(self, scores=None, invalid_json=False):
        self.scores = scores or []
        self.invalid_json = invalid_json
        self.call_count = 0

    def complete(self, messages, params):
        self.call_count += 1

        if self.invalid_json:
            response_text = "This is not valid JSON"
        else:
            score = self.scores[self.call_count - 1]
            response_text = json.dumps({
                "score": score,
                "notes": "Deterministic test evaluation"
            })

        return LLMResponse(
            text=response_text,
            input_tokens=10,
            output_tokens=5,
            latency_ms=10.0,
        )


@pytest.fixture
def calibration_examples():
    return [
        {
            "id": f"C{i}",
            "question": f"Question {i}?",
            "reference": f"Reference answer {i}",
            "answer": f"Generated answer {i}",
            "human_score": 0.8,
        }
        for i in range(1, 11)
    ]


def test_calibration_processes_all_ten_examples(calibration_examples):
    evaluator = QualityEvaluator()
    provider = FakeJudgeProvider(scores=[0.8] * 10)

    result = evaluator.calibrate(
        examples=calibration_examples,
        provider=provider,
        params=None,
    )

    assert result.examples_count == 10
    assert provider.call_count == 10
    assert result.mae == pytest.approx(0.0)


def test_identical_scores_produce_zero_mae(calibration_examples):
    evaluator = QualityEvaluator()
    provider = FakeJudgeProvider(scores=[0.8] * 10)

    result = evaluator.calibrate(
        examples=calibration_examples,
        provider=provider,
        params=None,
    )

    assert result.mae == pytest.approx(0.0)


def test_calibration_calculates_mae_correctly(calibration_examples):
    examples = [calibration_examples[0]]
    examples[0]["human_score"] = 0.6

    evaluator = QualityEvaluator()
    provider = FakeJudgeProvider(scores=[0.8])

    result = evaluator.calibrate(
        examples=examples,
        provider=provider,
        params=None,
    )

    assert result.mae == pytest.approx(0.2)


def test_calibration_rejects_invalid_judge_json(calibration_examples):
    evaluator = QualityEvaluator()
    provider = FakeJudgeProvider(invalid_json=True)

    with pytest.raises(ValueError, match="Judge returned invalid JSON"):
        evaluator.calibrate(
            examples=[calibration_examples[0]],
            provider=provider,
            params=None,
        )