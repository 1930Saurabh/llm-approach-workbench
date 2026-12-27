
from dataclasses import dataclass
from datetime import UTC, datetime
from math import ceil
from statistics import mean

from workbench.approaches.base import BaseApproach
from workbench.metrics.collector import MetricsCollector
from workbench.metrics.evaluator import QualityEvaluator
from workbench.metrics.pricing import PricingEngine
from workbench.providers.base import LLMProvider, ModelParams
from workbench.store.db import SQLiteStore
from workbench.store.models import RunResult, Task


@dataclass
class RepeatSummary:
    """Average metrics across repeated benchmark runs."""

    runs: list[RunResult]
    average_input_tokens: float
    average_output_tokens: float
    average_total_tokens: float
    average_cost_usd: float | None
    average_latency_ms: float
    average_llm_calls: float
    average_tool_calls: float
    average_retries: float


@dataclass
class SweepSummary:
    """Results grouped by approach for a complete benchmark sweep."""

    runs: list[RunResult]
    approach_summaries: dict[str, RepeatSummary]
    estimated_cost_usd: float | None = None
    actual_cost_usd: float = 0.0
    actual_judge_cost_usd: float = 0.0
    stopped_early: bool = False


class BenchmarkRunner:
    """Executes approaches and stores benchmark measurements."""

    def __init__(self, store: SQLiteStore, pricing: PricingEngine):
        self.store = store
        self.pricing = pricing

    def run_task(
        self,
        task: Task,
        approach: BaseApproach,
        provider: LLMProvider,
        provider_name: str,
        model: str,
        params: ModelParams,
        sweep_id: str | None = None,
        repeat_index: int = 1,
        evaluator: QualityEvaluator | None = None,
        judge_provider: LLMProvider | None = None,
        judge_model: str | None = None,
        judge_params: ModelParams | None = None,
    ) -> RunResult:
        """Execute and evaluate one benchmark run."""

        collector = MetricsCollector(provider=provider)

        response = approach.run(
            task=task,
            provider=collector,
            params=params,
        )

        metrics = collector.snapshot()

        # Main model cost.
        cost = self.pricing.calculate_cost(
            model=model,
            input_tokens=metrics.input_tokens,
            output_tokens=metrics.output_tokens,
        )

        # Exact-match evaluation does not require an LLM call.
        quality_evaluator = evaluator or QualityEvaluator()

        exact_match = quality_evaluator.exact_match(
            response.text,
            task.reference_answer,
        )

        # Judge metrics are tracked separately.
        quality_score = None
        judge_notes = None
        judge_input_tokens = 0
        judge_output_tokens = 0
        judge_latency_ms = 0.0
        judge_cost = None

        if judge_provider is not None:
            if not judge_model:
                raise ValueError(
                    "judge_model is required when using a judge provider"
                )

            judge_collector = MetricsCollector(
                provider=judge_provider
            )

            judge_result = quality_evaluator.judge(
                task=task,
                answer=response.text,
                provider=judge_collector,
                params=judge_params or params,
            )

            judge_metrics = judge_collector.snapshot()

            quality_score = judge_result.score
            judge_notes = judge_result.notes

            judge_input_tokens = judge_metrics.input_tokens
            judge_output_tokens = judge_metrics.output_tokens
            judge_latency_ms = judge_metrics.latency_ms

            judge_cost = self.pricing.calculate_cost(
                model=judge_model,
                input_tokens=judge_input_tokens,
                output_tokens=judge_output_tokens,
            )

        result = RunResult(
            sweep_id=sweep_id,
            task_id=task.id,
            approach=approach.name,
            provider=provider_name,
            model=model,
            temperature=params.temperature,
            max_output_tokens=params.max_output_tokens,
            repeat_index=repeat_index,
            answer=response.text,
            input_tokens=metrics.input_tokens,
            output_tokens=metrics.output_tokens,
            cost_usd=cost,
            latency_ms=metrics.latency_ms,
            llm_calls=metrics.llm_calls,
            tool_calls=metrics.tool_calls,
            retries=metrics.retries,
            exact_match=exact_match,
            quality_score=quality_score,
            judge_notes=judge_notes,
            judge_input_tokens=judge_input_tokens,
            judge_output_tokens=judge_output_tokens,
            judge_latency_ms=judge_latency_ms,
            judge_cost_usd=judge_cost,
        )

        self.store.save_run(result)

        return result

    @staticmethod
    def _summarize_runs(
        runs: list[RunResult],
    ) -> RepeatSummary:
        """Calculate average metrics across runs."""

        if not runs:
            raise ValueError("Cannot summarize an empty run list")

        costs = [run.cost_usd for run in runs]

        average_cost = (
            mean(costs)
            if all(cost is not None for cost in costs)
            else None
        )

        return RepeatSummary(
            runs=runs,
            average_input_tokens=mean(
                run.input_tokens for run in runs
            ),
            average_output_tokens=mean(
                run.output_tokens for run in runs
            ),
            average_total_tokens=mean(
                run.input_tokens + run.output_tokens
                for run in runs
            ),
            average_cost_usd=average_cost,
            average_latency_ms=mean(
                run.latency_ms for run in runs
            ),
            average_llm_calls=mean(
                run.llm_calls for run in runs
            ),
            average_tool_calls=mean(
                run.tool_calls for run in runs
            ),
            average_retries=mean(
                run.retries for run in runs
            ),
        )

    def run_repeated(
        self,
        task: Task,
        approach: BaseApproach,
        provider: LLMProvider,
        provider_name: str,
        model: str,
        params: ModelParams,
        repeats: int = 3,
        sweep_id: str | None = None,
        evaluator: QualityEvaluator | None = None,
        judge_provider: LLMProvider | None = None,
        judge_model: str | None = None,
        judge_params: ModelParams | None = None,
    ) -> RepeatSummary:
        """Execute an approach multiple times."""

        if repeats < 1:
            raise ValueError("repeats must be at least 1")

        runs = []

        for repeat_index in range(1, repeats + 1):
            result = self.run_task(
                task=task,
                approach=approach,
                provider=provider,
                provider_name=provider_name,
                model=model,
                params=params,
                sweep_id=sweep_id,
                repeat_index=repeat_index,
                evaluator=evaluator,
                judge_provider=judge_provider,
                judge_model=judge_model,
                judge_params=judge_params,
            )

            runs.append(result)

        return self._summarize_runs(runs)

    @staticmethod
    def _estimated_llm_calls(
        approach: BaseApproach,
    ) -> int:
        """Estimate the maximum number of calls for an approach."""

        if approach.name == "plan_execute":
            return 2

        if approach.name == "react":
            return getattr(approach, "max_tool_calls", 0) + 1

        return 1

    def estimate_sweep_cost(
        self,
        tasks: list[Task],
        approaches: list[BaseApproach],
        model: str,
        params: ModelParams,
        repeats: int,
        judge_model: str | None = None,
        judge_params: ModelParams | None = None,
    ) -> float | None:
        """Estimate benchmark and optional judge costs."""

        estimated_cost = 0.0

        for task in tasks:
            for approach in approaches:
                messages = approach.build_messages(task)

                prompt_characters = sum(
                    len(message["content"])
                    for message in messages
                )

                # Rough estimate: approximately 4 characters per token.
                estimated_input_tokens = ceil(
                    prompt_characters / 4
                )

                calls = self._estimated_llm_calls(approach)

                input_tokens = estimated_input_tokens * calls
                output_tokens = params.max_output_tokens * calls

                model_cost = self.pricing.calculate_cost(
                    model=model,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                )

                if model_cost is None:
                    return None

                run_cost = model_cost

                # Include estimated judge cost when enabled.
                if judge_model is not None:
                    judge_config = judge_params or params

                    judge_prompt = (
                        "Evaluate factual correctness and relevance. "
                        f"Question: {task.question} "
                        f"Reference answer: {task.reference_answer} "
                        "Generated answer: "
                    )

                    # Reserve space for the generated answer.
                    judge_prompt_tokens = ceil(
                        (
                            len(judge_prompt)
                            + judge_config.max_output_tokens * 4
                        ) / 4
                    )

                    judge_cost = self.pricing.calculate_cost(
                        model=judge_model,
                        input_tokens=judge_prompt_tokens,
                        output_tokens=judge_config.max_output_tokens,
                    )

                    if judge_cost is None:
                        return None

                    run_cost += judge_cost

                estimated_cost += run_cost * repeats

        return estimated_cost

    def run_sweep(
        self,
        tasks: list[Task],
        approaches: list[BaseApproach],
        provider: LLMProvider,
        provider_name: str,
        model: str,
        params: ModelParams,
        repeats: int = 3,
        sweep_id: str | None = None,
        max_budget_usd: float | None = None,
        confirm_over_budget: bool = False,
        evaluator: QualityEvaluator | None = None,
        judge_provider: LLMProvider | None = None,
        judge_model: str | None = None,
        judge_params: ModelParams | None = None,
    ) -> SweepSummary:
        """Run all approaches against all tasks with budget protection."""

        if not tasks:
            raise ValueError("At least one task is required")

        if not approaches:
            raise ValueError("At least one approach is required")

        if repeats < 1:
            raise ValueError("repeats must be at least 1")

        if max_budget_usd is not None and max_budget_usd <= 0:
            raise ValueError("Budget must be greater than zero")

        if judge_provider is not None and not judge_model:
            raise ValueError(
                "judge_model is required when using a judge provider"
            )

        approach_names = [
            approach.name for approach in approaches
        ]

        if len(approach_names) != len(set(approach_names)):
            raise ValueError("Approach names must be unique")

        # Estimate total cost before execution.
        estimated_cost = self.estimate_sweep_cost(
            tasks=tasks,
            approaches=approaches,
            model=model,
            params=params,
            repeats=repeats,
            judge_model=judge_model if judge_provider else None,
            judge_params=judge_params,
        )

        if max_budget_usd is not None:
            if estimated_cost is None:
                raise ValueError(
                    "Cannot enforce a budget because model pricing "
                    "is unknown."
                )

            if (
                estimated_cost > max_budget_usd
                and not confirm_over_budget
            ):
                raise ValueError(
                    f"Estimated cost ${estimated_cost:.6f} exceeds "
                    f"budget ${max_budget_usd:.6f}. "
                    "Set confirm_over_budget=True to proceed."
                )

        # Load and update the sweep record.
        sweep = None

        if sweep_id is not None:
            sweep = self.store.get_sweep(sweep_id)

            if sweep is None:
                raise KeyError(f"Sweep not found: {sweep_id}")

            sweep = sweep.model_copy(
                update={"estimated_cost": estimated_cost}
            )

            self.store.update_sweep(sweep)

        all_runs = []

        runs_by_approach = {
            name: [] for name in approach_names
        }

        actual_cost = 0.0
        actual_judge_cost = 0.0
        total_actual_cost = 0.0
        stopped_early = False

        # Execute runs individually to enforce the budget.
        for task in tasks:
            for approach in approaches:
                for repeat_index in range(1, repeats + 1):

                    # Check budget before starting another run.
                    if (
                        max_budget_usd is not None
                        and total_actual_cost >= max_budget_usd
                    ):
                        stopped_early = True
                        break

                    result = self.run_task(
                        task=task,
                        approach=approach,
                        provider=provider,
                        provider_name=provider_name,
                        model=model,
                        params=params,
                        sweep_id=sweep_id,
                        repeat_index=repeat_index,
                        evaluator=evaluator,
                        judge_provider=judge_provider,
                        judge_model=judge_model,
                        judge_params=judge_params,
                    )

                    all_runs.append(result)

                    runs_by_approach[approach.name].append(
                        result
                    )

                    if result.cost_usd is not None:
                        actual_cost += result.cost_usd

                    if result.judge_cost_usd is not None:
                        actual_judge_cost += result.judge_cost_usd

                    total_actual_cost = (
                        actual_cost + actual_judge_cost
                    )

                    # Persist total actual cost after each run.
                    if sweep is not None:
                        sweep = sweep.model_copy(
                            update={
                                "actual_cost": total_actual_cost
                            }
                        )

                        self.store.update_sweep(sweep)

                if stopped_early:
                    break

            if stopped_early:
                break

        # Summarize approaches that actually executed.
        approach_summaries = {
            name: self._summarize_runs(runs)
            for name, runs in runs_by_approach.items()
            if runs
        }

        # Mark sweep as finished.
        if sweep is not None:
            sweep = sweep.model_copy(
                update={
                    "actual_cost": total_actual_cost,
                    "finished_at": datetime.now(UTC),
                }
            )

            self.store.update_sweep(sweep)

        return SweepSummary(
            runs=all_runs,
            approach_summaries=approach_summaries,
            estimated_cost_usd=estimated_cost,
            actual_cost_usd=total_actual_cost,
            actual_judge_cost_usd=actual_judge_cost,
            stopped_early=stopped_early,
        )
