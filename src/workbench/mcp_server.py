
import json
from pathlib import Path
from typing import Any

from fastapi.encoders import jsonable_encoder
from fastmcp import FastMCP

from workbench.api import create_default_app
from workbench.providers.base import ModelParams
from workbench.store.models import Task


def list_approaches(approaches: dict[str, Any]) -> str:
    """Return the approaches available to the benchmark engine."""
    return json.dumps(
        [
            {"name": name, "description": approach.__class__.__doc__ or ""}
            for name, approach in approaches.items()
        ],
        indent=2,
    )


def run_benchmark(
    runner: Any,
    providers: dict[str, tuple[Any, str]],
    approaches: dict[str, Any],
    tasks: list[dict[str, Any]],
    approach_names: list[str],
    provider_name: str = "groq",
    repeats: int = 1,
    temperature: float = 0.0,
    max_output_tokens: int = 512,
) -> str:
    """Execute a benchmark sweep using the configured provider."""
    if provider_name not in providers:
        raise ValueError(f"Provider is not configured: {provider_name}")

    unknown = set(approach_names) - set(approaches)
    if unknown:
        raise ValueError(f"Unknown approaches: {sorted(unknown)}")

    provider, model = providers[provider_name]

    parsed_tasks = [Task.model_validate(task) for task in tasks]
    selected_approaches = [
        approaches[name] for name in approach_names
    ]

    params = ModelParams(
        temperature=temperature,
        max_output_tokens=max_output_tokens,
    )

    summary = runner.run_sweep(
        tasks=parsed_tasks,
        approaches=selected_approaches,
        provider=provider,
        provider_name=provider_name,
        model=model,
        params=params,
        repeats=repeats,
    )

    return json.dumps(jsonable_encoder(summary), indent=2)


def get_sweep_results(runner: Any, sweep_id: str) -> str:
    """Retrieve a saved sweep and its run results."""
    sweep = runner.store.get_sweep(sweep_id)

    if sweep is None:
        raise ValueError(f"Sweep not found: {sweep_id}")

    runs = runner.store.list_runs(sweep_id)

    return json.dumps(
        {
            "sweep": jsonable_encoder(sweep),
            "runs": jsonable_encoder(runs),
        },
        indent=2,
    )


def create_mcp_server(
    runner: Any,
    providers: dict[str, tuple[Any, str]],
    approaches: dict[str, Any],
) -> FastMCP:
    """Create an MCP server backed by the existing benchmark engine."""
    mcp = FastMCP("LLM Approach Workbench")

    @mcp.tool
    def available_approaches() -> str:
        """List the six supported LLM approaches."""
        return list_approaches(approaches)

    @mcp.tool
    def execute_benchmark(
        tasks: list[dict[str, Any]],
        approach_names: list[str],
        provider_name: str = "groq",
        repeats: int = 1,
        temperature: float = 0.0,
        max_output_tokens: int = 512,
    ) -> str:
        """Run a benchmark sweep and return measured results."""
        return run_benchmark(
            runner=runner,
            providers=providers,
            approaches=approaches,
            tasks=tasks,
            approach_names=approach_names,
            provider_name=provider_name,
            repeats=repeats,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
        )

    @mcp.tool
    def retrieve_sweep_results(sweep_id: str) -> str:
        """Retrieve a previously saved sweep by its ID."""
        return get_sweep_results(runner, sweep_id)

    return mcp


def main() -> None:
    """Start the MCP server using the project runtime configuration."""
    app = create_default_app(Path.cwd())

    mcp = create_mcp_server(
        runner=app.state.runner,
        providers=app.state.providers,
        approaches=app.state.approaches,
    )

    mcp.run()


if __name__ == "__main__":
    main()

