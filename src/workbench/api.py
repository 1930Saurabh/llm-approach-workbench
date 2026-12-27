
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from fastapi.encoders import jsonable_encoder
from pydantic import BaseModel, Field

from workbench.approaches.cot import ChainOfThoughtApproach
from workbench.approaches.direct import DirectApproach
from workbench.approaches.few_shot import FewShotApproach
from workbench.approaches.plan_execute import PlanExecuteApproach
from workbench.approaches.rag import RAGApproach
from workbench.approaches.react import ReActApproach
from workbench.metrics.pricing import PricingEngine
from workbench.providers.base import LLMProvider, ModelParams
from workbench.providers.groq import GroqProvider
from workbench.providers.openai import OpenAIProvider
from workbench.runner import BenchmarkRunner
from workbench.store.db import SQLiteStore
from workbench.store.models import Sweep, Task

MODEL_NAME = "openai/gpt-oss-20b"
JUDGE_MODEL_NAME = "openai/gpt-oss-120b"
OPENAI_MODEL_NAME = "gpt-4.1-mini"


class SweepRequest(BaseModel):
    tasks: list[Task]
    approaches: list[str]
    params: ModelParams = Field(default_factory=ModelParams)
    repeats: int = Field(default=3, ge=1)
    max_budget_usd: float | None = Field(default=None, gt=0)
    confirm_over_budget: bool = False
    use_judge: bool = False
    provider: Literal["groq", "openai"] = "groq"


def create_app(
    runner: BenchmarkRunner | None = None,
    provider: LLMProvider | None = None,
    provider_name: str | None = None,
    model: str | None = None,
    approaches: dict[str, Any] | None = None,
    judge_provider: LLMProvider | None = None,
    judge_model: str | None = None,
    providers: dict[str, tuple[LLMProvider, str]] | None = None,
) -> FastAPI:
    app = FastAPI(
        title="LLM Approach Workbench",
        description="Benchmark and compare different LLM approaches.",
        version="1.0.0",
    )

    app.state.runner = runner
    app.state.approaches = approaches or {}
    app.state.judge_provider = judge_provider
    app.state.judge_model = judge_model

    # Register multiple providers or preserve the original single-provider setup.
    if providers is not None:
        app.state.providers = providers
    elif provider is not None and provider_name and model:
        app.state.providers = {
            provider_name: (provider, model)
        }
    else:
        app.state.providers = {}

    def retrieve_runs(sweep_id: str):
        store = app.state.runner.store

        if hasattr(store, "get_runs"):
            return store.get_runs(sweep_id)

        return store.list_runs(sweep_id)

    @app.get("/health")
    def health():
        return {
            "status": "healthy",
            "service": "LLM Approach Workbench",
            "benchmark_configured": (
                app.state.runner is not None
                and bool(app.state.providers)
            ),
            "available_providers": list(app.state.providers.keys()),
            "judge_configured": app.state.judge_provider is not None,
            "judge_model": app.state.judge_model,
        }

    @app.post("/sweeps")
    def create_sweep(request: SweepRequest):
        if app.state.runner is None:
            raise HTTPException(
                status_code=503,
                detail="Benchmark runtime is not configured.",
            )

        # Validate approaches before provider selection.
        selected_approaches = {}

        for approach_name in request.approaches:
            approach = app.state.approaches.get(approach_name)

            if approach is None:
                raise HTTPException(
                    status_code=400,
                    detail=f"Unknown approach: {approach_name}",
                )

            selected_approaches[approach_name] = approach

        if not selected_approaches:
            raise HTTPException(
                status_code=400,
                detail="At least one approach must be selected.",
            )

        # Resolve the requested provider.
        selected_provider = app.state.providers.get(request.provider)

        if selected_provider is None:
            raise HTTPException(
                status_code=503,
                detail=f"Provider '{request.provider}' is not configured.",
            )

        active_provider, active_model = selected_provider

        if request.use_judge and app.state.judge_provider is None:
            raise HTTPException(
                status_code=503,
                detail="Judge provider is not configured.",
            )

        sweep = Sweep(
            config_snapshot={
                "provider": request.provider,
                "model": active_model,
                "approaches": request.approaches,
                "repeats": request.repeats,
                "temperature": request.params.temperature,
                "max_output_tokens": request.params.max_output_tokens,
                "use_judge": request.use_judge,
                "judge_model": (
                    app.state.judge_model if request.use_judge else None
                ),
            }
        )

        app.state.runner.store.save_sweep(sweep)

        try:
            summary = app.state.runner.run_sweep(
                tasks=request.tasks,
                approaches=list(selected_approaches.values()),
                provider=active_provider,
                provider_name=request.provider,
                model=active_model,
                params=request.params,
                repeats=request.repeats,
                sweep_id=sweep.id,
                max_budget_usd=request.max_budget_usd,
                confirm_over_budget=request.confirm_over_budget,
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

        return jsonable_encoder(
            {
                "sweep": sweep,
                "summary": summary,
            }
        )

    @app.get("/sweeps/{sweep_id}")
    def get_sweep(sweep_id: str):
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

        runs = retrieve_runs(sweep_id)

        return jsonable_encoder(
            {
                "sweep": sweep,
                "runs": runs,
            }
        )

    @app.get("/sweeps/{sweep_id}/runs")
    def get_sweep_runs(sweep_id: str):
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

        return jsonable_encoder(retrieve_runs(sweep_id))

    return app


def load_pdf_documents(docs_dir: Path) -> list[str]:
    from pypdf import PdfReader
    from pypdf.errors import PdfReadError

    documents = []

    if not docs_dir.exists():
        return documents

    for pdf_path in docs_dir.glob("*.pdf"):
        try:
            reader = PdfReader(str(pdf_path))
            text = "\n".join(
                page.extract_text() or ""
                for page in reader.pages
            )

            if text.strip():
                documents.append(text)

        except (PdfReadError, OSError, ValueError) as exc:
            print(f"Could not read {pdf_path.name}: {exc}")

    return documents

def create_default_app(
    project_root: Path | None = None,
) -> FastAPI:
    if project_root is None:
        project_root = Path(__file__).resolve().parents[2]

    data_dir = project_root / "data"
    config_dir = project_root / "config"
    docs_dir = project_root / "docs"

    data_dir.mkdir(parents=True, exist_ok=True)

    store = SQLiteStore(data_dir / "workbench.db")
    pricing_engine = PricingEngine(config_dir / "models.yaml")

    runner = BenchmarkRunner(
        store=store,
        pricing =pricing_engine,
    )

    documents = load_pdf_documents(docs_dir)

    approaches = {
        "direct": DirectApproach(),
        "cot": ChainOfThoughtApproach(),
        "react": ReActApproach(),
        "few_shot": FewShotApproach(),
        "plan_execute": PlanExecuteApproach(),
    }

    if documents:
        approaches["rag"] = RAGApproach(documents=documents)

    providers: dict[str, tuple[LLMProvider, str]] = {}

    try:
        groq_provider = GroqProvider(model=MODEL_NAME)
        providers["groq"] = (groq_provider, MODEL_NAME)
    except ValueError:
        pass

    try:
        openai_provider = OpenAIProvider(model=OPENAI_MODEL_NAME)
        providers["openai"] = (
            openai_provider,
            OPENAI_MODEL_NAME,
        )
    except ValueError:
        pass

    default_provider = providers.get("groq")

    judge_provider = None

    try:
        judge_provider = GroqProvider(model=JUDGE_MODEL_NAME)
    except ValueError:
        pass

    return create_app(
        runner=runner,
        provider=default_provider[0] if default_provider else None,
        provider_name="groq" if default_provider else None,
        model=default_provider[1] if default_provider else None,
        approaches=approaches,
        providers=providers,
        judge_provider=judge_provider,
        judge_model=JUDGE_MODEL_NAME if judge_provider else None,
    )


app = create_default_app(Path.cwd())
