# LLM Approach Workbench

A lightweight experimentation platform for comparing six LLM approaches on the same tasks. It records token usage, latency, estimated cost, tool usage, exact-match results and optional LLM-as-a-Judge scores.

## Approaches

- Direct prompting
- Chain-of-Thought prompting (systematic problem-solving instruction; private reasoning is not exposed)
- ReAct with a controlled arithmetic calculator
- Few-shot prompting
- Plan-and-Execute
- Retrieval-Augmented Generation (RAG)

## Architecture

```text
Streamlit UI --HTTP--> FastAPI --> BenchmarkRunner
                                  |-- Approaches
                                  |-- Groq / OpenAI provider adapters
                                  |-- Metrics, pricing and optional judge
                                  `-- SQLite persistence
MCP client --stdio--> MCP server --> benchmark runtime
```

**Stack:** Python 3.12+, uv, FastAPI, Streamlit, Pydantic, SQLite, Groq SDK, OpenAI SDK, FastMCP, pytest and Ruff.

## Quick start (Windows PowerShell)

1. Install Python 3.12+ and [uv](https://docs.astral.sh/uv/).
2. Clone the repository and enter its directory.
3. Install dependencies:

   ```powershell
   uv sync --dev
   ```

4. Create a local environment file and add your Groq key:

   ```powershell
   Copy-Item .env.example .env
   ```

   Set `GROQ_API_KEY` in `.env`. Set `OPENAI_API_KEY` only if you want to use the OpenAI provider. Never commit `.env` or API keys.

5. Start the backend in terminal 1:

   ```powershell
   uv run python -m uvicorn workbench.api:app --host 127.0.0.1 --port 8001
   ```

6. Start the UI in terminal 2:

   ```powershell
   uv run streamlit run src/workbench/ui.py
   ```

   Open the URL printed by Streamlit (normally http://localhost:8501). The UI defaults to API URL `http://127.0.0.1:8001`.

7. API health: http://127.0.0.1:8001/health  
   Interactive API docs: http://127.0.0.1:8001/docs

## Tests and lint

Tests use deterministic mocks and should run without API keys or network access:

```powershell
uv run ruff check .
uv run pytest -q
```

## Benchmark dataset and API

The curated dataset is `data/benchmark/tasks.json`: 30 tasks split across factual QA, reasoning and tool-needed categories. Start with a small pilot to validate provider access and configuration.

Example PowerShell request:

```powershell
$tasks = Get-Content .\data\benchmark\tasks.json -Raw | ConvertFrom-Json
$payload = @{
    provider = "groq"
    tasks = @($tasks | Select-Object -First 3)
    approaches = @("direct", "cot", "react", "few_shot", "plan_execute", "rag")
    params = @{ temperature = 0.0; max_output_tokens = 512 }
    repeats = 1
    use_judge = $false
}
$body = $payload | ConvertTo-Json -Depth 10
Invoke-RestMethod -Uri "http://127.0.0.1:8001/sweeps" -Method Post -ContentType "application/json" -Body $body
```

Groq request-per-minute limits apply. ReAct and Plan-and-Execute can make multiple model requests per task. The runner's cost estimate is approximate; actual usage is authoritative and a single run may exceed the budget before the next spend check.

## Pricing and result integrity

Model prices live in `config/models.yaml`. Unknown prices must remain `null`; costs are not fabricated. Generation and judge usage are tracked separately. If a model's price is unknown, its cost cannot be calculated.

Do not draw comparative conclusions from partial sweeps, one-repeat pilots or incomplete data. Report the task count, repetitions, model, settings, failed runs and limitations alongside any findings.

## Implementation notes and limitations

- RAG currently uses **keyword-overlap retrieval** over text extracted from PDFs in `docs/`; it is not embedding/vector search.
- ReAct's calculator is constrained to basic arithmetic and is not general-purpose code execution.
- The optional judge uses a separate configured model; judge cost remains unknown until verified pricing is added.
- OpenAI support is available when `OPENAI_API_KEY` is configured; live availability depends on credentials and account limits.
- The benchmark API runs sweeps synchronously. Provider failures and rate limits can interrupt a sweep, while completed run records remain in SQLite.
- A pilot demonstrates workflow functionality, not a universal best approach. Results depend on task mix, model, prompt and evaluation design.

## Docker

Create `.env` from `.env.example`, add `GROQ_API_KEY`, then run:

```powershell
docker compose up --build
```

- UI: http://localhost:8501
- API: http://localhost:8001
- SQLite data persists in the local `data/` directory.

## MCP

The stdio MCP server command is:

```powershell
uv run llm-workbench-mcp
```

Example VS Code configuration (replace the working directory with your absolute project path):

```json
{
  "servers": {
    "llmWorkbench": {
      "type": "stdio",
      "command": "uv",
      "args": ["run", "llm-workbench-mcp"],
      "cwd": "ABSOLUTE_PATH_TO_PROJECT"
    }
  }
}
```

Tools: `available_approaches`, `execute_benchmark`, `retrieve_sweep_results`.

## API endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | Runtime and provider status |
| POST | `/sweeps` | Run a benchmark sweep |
| GET | `/sweeps/{sweep_id}` | Retrieve sweep and runs |
| GET | `/sweeps/{sweep_id}/runs` | Retrieve individual runs |

## Project structure

```text
config/                 Model pricing configuration
data/benchmark/         Curated task dataset
data/calibration/       Judge calibration examples
docs/                   PDF source documents for RAG
src/workbench/
  approaches/           Six approach implementations
  metrics/              Usage, pricing and quality evaluation
  providers/            Provider interface and adapters
  store/                SQLite persistence and data models
  api.py                FastAPI application
  runner.py             Benchmark orchestration
  ui.py                 Streamlit interface
  mcp_server.py         MCP server and tools
tests/                  Offline unit and API tests
```

## License

Add a license before distributing this repository publicly.
