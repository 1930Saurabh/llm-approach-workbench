
import json
import re
from dataclasses import dataclass
from statistics import mean

from workbench.providers.base import LLMProvider, LLMResponse, ModelParams
from workbench.store.models import Task


@dataclass
class JudgeResult:
    score: float
    notes: str
    response: LLMResponse


@dataclass
class CalibrationResult:
    examples_count: int
    mae: float
    average_human_score: float
    average_judge_score: float


class QualityEvaluator:
    """Evaluates generated answers and calibrates judge scores."""

    @staticmethod
    def normalize_answer(answer: str) -> str:
        answer = answer.lower().strip()
        answer = re.sub(r"[^\w\s]", "", answer)
        return " ".join(answer.split())

    def exact_match(self, answer: str, reference_answer: str) -> bool:
        return (
            self.normalize_answer(answer)
            == self.normalize_answer(reference_answer)
        )

    def judge(
        self,
        task: Task,
        answer: str,
        provider: LLMProvider,
        params: ModelParams,
    ) -> JudgeResult:
        """Use a separate LLM to score an answer from 0 to 1."""

        messages = [
            {
                "role": "system",
                "content": (
                    "You are an impartial answer evaluator. "
                    "Evaluate factual correctness and relevance. "
                    "Compare the answer with the reference answer. "
                    "Return only valid JSON with two fields: "
                    '"score" (a number from 0 to 1) and '
                    '"notes" (a short explanation).'
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Question:\n{task.question}\n\n"
                    f"Reference answer:\n{task.reference_answer}\n\n"
                    f"Generated answer:\n{answer}"
                ),
            },
        ]

        response = provider.complete(messages, params)

        try:
            result = json.loads(response.text)
        except json.JSONDecodeError:
            raise ValueError("Judge returned invalid JSON") from None

        score = result.get("score")
        notes = result.get("notes")

        if (
            not isinstance(score, (int, float))
            or isinstance(score, bool)
            or not 0 <= score <= 1
        ):
            raise ValueError("Judge score must be a number between 0 and 1")

        if not isinstance(notes, str):
            raise TypeError("Judge notes must be a string")

        return JudgeResult(
            score=float(score),
            notes=notes,
            response=response,
        )

    def calibrate(
        self,
        examples: list[dict],
        provider: LLMProvider,
        params: ModelParams,
    ) -> CalibrationResult:
        """Compare LLM judge scores against human-labelled examples."""

        if not examples:
            raise ValueError("Calibration examples cannot be empty")

        human_scores = []
        judge_scores = []

        for example in examples:
            task = Task(
                id=example["id"],
                category="calibration",
                question=example["question"],
                reference_answer=example["reference"],
            )

            result = self.judge(
                task=task,
                answer=example["answer"],
                provider=provider,
                params=params,
            )

            human_score = example["human_score"]

            if (
                not isinstance(human_score, (int, float))
                or isinstance(human_score, bool)
                or not 0 <= human_score <= 1
            ):
                raise ValueError(
                    "Human score must be a number between 0 and 1"
                )

            human_scores.append(float(human_score))
            judge_scores.append(result.score)

        mae = mean(
            abs(human - judge)
            for human, judge in zip(human_scores, judge_scores)
        )

        return CalibrationResult(
            examples_count=len(examples),
            mae=mae,
            average_human_score=mean(human_scores),
            average_judge_score=mean(judge_scores),
        )
