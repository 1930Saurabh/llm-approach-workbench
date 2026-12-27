
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.encoders import jsonable_encoder
from pydantic import BaseModel, Field
from pypdf import PdfReader

from workbench.approaches.base import BaseApproach
from workbench.approaches.cot import ChainOfThoughtApproach
from workbench.approaches.direct import DirectApproach
from workbench.approaches.few_shot import FewShotApproach
from workbench.approaches.plan_execute import PlanExecuteApproach
from workbench.approaches.rag import RAGApproach
from workbench.approaches.react import ReActApproach
from workbench.metrics.evaluator import QualityEvaluator
from workbench.metrics.pricing import PricingEngine
from workbench.providers.base import LLMProvider, ModelParams
from workbench.providers.groq import GroqProvider
from workbench.runner import BenchmarkRunner
from workbench.store.db import SQLiteStore
from workbench.store.models import Sweep, Task

MODEL_NAME = "openai/gpt-oss-20b"


class SweepRequest(BaseModel):
    tasks: list[Task] = Field(min_length=1)
    approaches: list[str] = Field(min_length=1)
    params: ModelParams = Field(default_factory=ModelParams)
    repeats: int = Field(default=3, ge=1)
    max_budget_usd: float | None = Field(default=None, gt=0)
    confirm_over_budget: bool = False
    use_judge: bool = False


def load_pdf_documents(docs_dir: Path) -> list[str]:
    """Extract one text document per readable PDF."""
    documents = []

    if not docs_dir.exists():
        return documents

    for pdf_path in sorted(docs_dir.glob("*.pdf")):
        try:
            reader = PdfReader(pdf_path)
            text = "\n".join(
                page.extract_text() or "" for page in reader.pages
            ).strip()
        except Exception as exc:
            raise ValueError(
                f"Could not read PDF {pdf_path.name}: {exc}"
            ) from exc

        if text:
            documents.append(f"Source: {pdf_path.name}\n{text}")

    return documents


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
            "benchmark_configured": (
                app.state.runner is not None
                and app.state.provider is not None
            ),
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
                detail=(
                    "Benchmark runtime unavailable. "
                    "Configure GROQ_API_KEY."
                ),
            )

        selected_approaches = []

        for name in request.approaches:
            approach = app.state.approaches.get(name)

            if approach is None:
                if name == "rag":
                    detail = (
                        "RAG is unavailable. Add readable PDF files "
                        "to the project docs/ folder."
                    )
                else:
                    detail = f"Unknown approach: {name}"

                raise HTTPException(status_code=400, detail=detail)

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
                    app.state.judge_provider if request.use_judge else None
                ),
                judge_model=(
                    app.state.judge_model if request.use_judge else None
                ),
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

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
            raise HTTPException(status_code=404, detail="Sweep not found.")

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
            raise HTTPException(status_code=404, detail="Sweep not found.")

        return jsonable_encoder(
            app.state.runner.store.list_runs(sweep_id)
        )

    return app


def create_default_app(project_root: Path | None = None) -> FastAPI:
    """Build the local application runtime from project configuration."""
    root = project_root or Path(__file__).resolve().parents[2]

    store = SQLiteStore(root / "data" / "workbench.db")
    pricing = PricingEngine(root / "config" / "models.yaml")
    runner = BenchmarkRunner(store=store, pricing=pricing)

    documents = load_pdf_documents(root / "docs")

    approaches: dict[str, BaseApproach] = {
        "direct": DirectApproach(),
        "cot": ChainOfThoughtApproach(),
        "react": ReActApproach(),
        "few_shot": FewShotApproach(),
        "plan_execute": PlanExecuteApproach(),
    }

    if documents:
        approaches["rag"] = RAGApproach(documents=documents)

    try:
        provider = GroqProvider(model=MODEL_NAME)
    except ValueError:
        provider = None

    return create_app(
        runner=runner,
        provider=provider,
        provider_name="groq" if provider else None,
        model=MODEL_NAME if provider else None,
        approaches=approaches,
    )


app = create_default_app()
