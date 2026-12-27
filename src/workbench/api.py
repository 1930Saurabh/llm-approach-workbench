
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.encoders import jsonable_encoder
from pydantic import BaseModel, Field

from workbench.approaches.base import BaseApproach
from workbench.metrics.evaluator import QualityEvaluator
from workbench.providers.base import LLMProvider, ModelParams
from workbench.runner import BenchmarkRunner
from workbench.store.models import Sweep, Task


class SweepRequest(BaseModel):
    tasks: list[Task] = Field(min_length=1)
    approaches: list[str] = Field(min_length=1)
    params: ModelParams = Field(default_factory=ModelParams)
    repeats: int = Field(default=3, ge=1)
    max_budget_usd: float | None = Field(default=None, gt=0)
    confirm_over_budget: bool = False
    use_judge: bool = False


def create_app(
    runner: BenchmarkRunner | None = None,
    provider: LLMProvider | None = None,
    provider_name: str | None = None,
    model: str | None = None,
    approaches: dict[str, BaseApproach] | None = None,
    judge_provider: LLMProvider | None = None,
    judge_model: str | None = None,
) -> FastAPI:
    app = FastAPI(
        title="LLM Approach Workbench",
        description="Benchmark and compare different LLM approaches.",
        version="0.1.0",
    )

    app.state.runner = runner
    app.state.provider = provider
    app.state.provider_name = provider_name
    app.state.model = model
    app.state.approaches = approaches or {}
    app.state.judge_provider = judge_provider
    app.state.judge_model = judge_model

    @app.get("/health")
    def health_check():
        return {
            "status": "healthy",
            "service": "LLM Approach Workbench",
        }

    @app.post("/sweeps")
    def create_sweep(request: SweepRequest) -> dict[str, Any]:
        if (
            app.state.runner is None
            or app.state.provider is None
            or app.state.provider_name is None
            or app.state.model is None
        ):
            raise HTTPException(
                status_code=503,
                detail="Benchmark runtime is not configured.",
            )

        selected_approaches = []

        for name in request.approaches:
            approach = app.state.approaches.get(name)

            if approach is None:
                raise HTTPException(
                    status_code=400,
                    detail=f"Unknown approach: {name}",
                )

            selected_approaches.append(approach)

        if request.use_judge and (
            app.state.judge_provider is None
            or app.state.judge_model is None
        ):
            raise HTTPException(
                status_code=400,
                detail="Judge provider and model are not configured.",
            )

        sweep = Sweep(
            config_snapshot={
                "provider": app.state.provider_name,
                "model": app.state.model,
                "approaches": request.approaches,
                "temperature": request.params.temperature,
                "max_output_tokens": request.params.max_output_tokens,
                "repeats": request.repeats,
                "use_judge": request.use_judge,
            }
        )

        app.state.runner.store.save_sweep(sweep)

        try:
            summary = app.state.runner.run_sweep(
                tasks=request.tasks,
                approaches=selected_approaches,
                provider=app.state.provider,
                provider_name=app.state.provider_name,
                model=app.state.model,
                params=request.params,
                repeats=request.repeats,
                sweep_id=sweep.id,
                max_budget_usd=request.max_budget_usd,
                confirm_over_budget=request.confirm_over_budget,
                evaluator=QualityEvaluator(),
                judge_provider=(
                    app.state.judge_provider
                    if request.use_judge
                    else None
                ),
                judge_model=(
                    app.state.judge_model
                    if request.use_judge
                    else None
                ),
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=400,
                detail=str(exc),
            ) from exc
        except KeyError as exc:
            raise HTTPException(
                status_code=404,
                detail=str(exc),
            ) from exc

        updated_sweep = app.state.runner.store.get_sweep(sweep.id)

        return {
            "sweep": jsonable_encoder(updated_sweep or sweep),
            "summary": jsonable_encoder(summary),
        }

    @app.get("/sweeps/{sweep_id}")
    def get_sweep(sweep_id: str) -> dict[str, Any]:
        if app.state.runner is None:
            raise HTTPException(
                status_code=503,
                detail="Benchmark runtime is not configured.",
            )

        sweep = app.state.runner.store.get_sweep(sweep_id)

        if sweep is None:
            raise HTTPException(
                status_code=404,
                detail="Sweep not found.",
            )

        return {
            "sweep": jsonable_encoder(sweep),
            "runs": jsonable_encoder(
                app.state.runner.store.list_runs(sweep_id)
            ),
        }

    @app.get("/sweeps/{sweep_id}/runs")
    def get_sweep_runs(sweep_id: str) -> list[dict[str, Any]]:
        if app.state.runner is None:
            raise HTTPException(
                status_code=503,
                detail="Benchmark runtime is not configured.",
            )

        sweep = app.state.runner.store.get_sweep(sweep_id)

        if sweep is None:
            raise HTTPException(
                status_code=404,
                detail="Sweep not found.",
            )

        return jsonable_encoder(
            app.state.runner.store.list_runs(sweep_id)
        )

    return app


# Default app supports health checks.
# Configure dependencies through create_app() for benchmark execution.
app = create_app()
