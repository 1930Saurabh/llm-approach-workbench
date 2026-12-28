# LLM Approach Workbench

<div align="center">

### Compare LLM approaches. Measure what matters. Make evidence-based decisions.

A lightweight, reproducible workbench for running the same tasks through six LLM approaches and comparing **quality, token usage, latency, tool activity, and cost**.

[![CI](https://github.com/1930Saurabh/llm-approach-workbench/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/1930Saurabh/llm-approach-workbench/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![Tests](https://img.shields.io/badge/Tests-88%20passing-success)

</div>

---

## Why this project?

A prompt that works well on one task may be slow, expensive, or unreliable on another. The workbench provides a consistent way to compare approaches under the same model and generation settings—then inspect the measured results instead of relying on assumptions.

> **Core experiment:** keep the task set, model, temperature, and output-token limit consistent; change the LLM approach and compare the outcomes.

## At a glance

| | |
|---|---|
| **Approaches** | 6: Direct, CoT, ReAct, Few-Shot, Plan-and-Execute, RAG |
| **Providers** | Groq and OpenAI adapters |
| **Evaluation** | Exact match and optional LLM-as-a-Judge |
| **Measurements** | Tokens, latency, estimated cost, LLM calls, tool calls, retries |
| **Dataset** | 30 curated tasks across 3 categories |
| **Interface** | Streamlit UI + FastAPI |
| **Persistence** | SQLite |
| **Automation interface** | MCP tools over stdio |

## How it works

```mermaid
flowchart TD
    A[Benchmark tasks] --> B[Streamlit UI / REST API / MCP]
    B --> C[Benchmark Runner]
    C --> D[Approach]
    D --> E[Groq or OpenAI Provider]
    E --> F[LLM Response]
    F --> G[Metrics and Quality Evaluation]
    G --> H[(SQLite Results)]
    H --> I[Comparison Report in UI / API]
    J[Model Pricing Config] --> G
    K[Optional LLM Judge] --> G
```

### The six approaches

| Approach | What it does |
|---|---|
| **Direct Prompting** | Sends the task directly to the model with a focused instruction. |
| **Chain-of-Thought (CoT)** | Uses a systematic problem-solving instruction and requests a concise answer; private reasoning is not exposed. |
| **ReAct** | Alternates model responses with controlled calculator-tool execution. |
| **Few-Shot Prompting** | Adds examples to the prompt before the task. |
| **Plan-and-Execute** | Separates planning and execution into model calls. |
| **RAG** | Retrieves relevant document text and supplies it as context to the model. |

### What gets measured?

- **Usage:** input and output tokens.
- **Performance:** elapsed latency and time to first token where available.
- **Execution:** LLM calls, tool calls, retries, and failures.
- **Cost:** calculated from configured model prices and reported token usage.
- **Quality:** exact-match comparison and optional judge score with notes.
- **Judge overhead:** judge tokens, latency, and cost are tracked separately from generation.

## Quick start

### 1. Requirements

- Python **3.12 or newer**
- [uv](https://docs.astral.sh/uv/)
- A [Groq API key](https://console.groq.com/keys) for live benchmark runs

### 2. Clone and install

```powershell
git clone https://github.com/1930Saurabh/llm-approach-workbench.git
cd llm-approach-workbench
uv sync --dev
```

### 3. Configure credentials

```powershell
Copy-Item .env.example .env
```

Add your key to `.env`:

```dotenv
GROQ_API_KEY=your_groq_api_key
OPENAI_API_KEY=
```

Groq is the default runtime provider. Set `OPENAI_API_KEY` only when you intend to use the OpenAI provider. **Never commit `.env` or API keys.**

### 4. Start the backend

In terminal 1:

```powershell
uv run python -m uvicorn workbench.api:app --host 127.0.0.1 --port 8001
```

Check that it is responding:

- Health: [http://127.0.0.1:8001/health](http://127.0.0.1:8001/health)
- Interactive API docs: [http://127.0.0.1:8001/docs](http://127.0.0.1:8001/docs)

### 5. Start the UI

In terminal 2:

```powershell
uv run streamlit run src/workbench/ui.py
```

Open [http://localhost:8501](http://localhost:8501). The UI defaults to the backend at `http://127.0.0.1:8001`; the API URL can also be configured in the sidebar.

## Run a benchmark

The included dataset is `data/benchmark/tasks.json` and contains **30 tasks**:

| Category | Tasks | Focus |
|---|---:|---|
| Factual QA | 10 | Short factual questions |
| Reasoning | 10 | Multi-step reasoning and calculations |
| Tool-needed | 10 | Tasks designed to exercise tool use |

Start with a small pilot to confirm provider access, model configuration, and rate limits before running a larger sweep.

Example request using PowerShell:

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

The API returns the sweep summary and individual run measurements. Results are also persisted in SQLite and can be retrieved using the sweep endpoints below.

### Fair-comparison checklist

For a meaningful comparison:

1. Use the same task set for every approach.
2. Keep provider, model, temperature, and output-token limit fixed.
3. Use multiple repetitions; a single run is not a reliable estimate.
4. Record failures and incomplete runs rather than silently excluding them.
5. Include the dataset, run count, model, settings, and limitations when reporting findings.

## API reference

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/health` | Runtime and provider status |
| `POST` | `/sweeps` | Execute a benchmark sweep |
| `GET` | `/sweeps/{sweep_id}` | Retrieve a sweep and its runs |
| `GET` | `/sweeps/{sweep_id}/runs` | Retrieve individual run records |

## Run with Docker Compose

Create `.env` from `.env.example` and add your Groq key, then run:

```powershell
docker compose up --build
```

| Service | Local URL |
|---|---|
| Streamlit UI | [http://localhost:8501](http://localhost:8501) |
| FastAPI | [http://localhost:8001](http://localhost:8001) |
| API docs | [http://localhost:8001/docs](http://localhost:8001/docs) |

The Compose configuration mounts the local `data/` directory so SQLite data persists outside the containers.

## Connect through MCP

Start the stdio MCP server:

```powershell
uv run llm-workbench-mcp
```

Available tools:

- `available_approaches`
- `execute_benchmark`
- `retrieve_sweep_results`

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

## Development

Install the development dependencies and run the quality checks:

```powershell
uv sync --dev
uv run ruff check .
uv run pytest -q
```

The test suite uses deterministic mocks and is designed to run without API keys or network access.

GitHub Actions runs Ruff and pytest on pushes to `main` and pull requests targeting `main`.

## Project layout

```text
.
├── config/
│   └── models.yaml           # Model and pricing configuration
├── data/
│   ├── benchmark/            # Curated benchmark tasks
│   └── calibration/          # Judge calibration examples
├── docs/
│   ├── adr/                  # Architecture decision records
│   └── architecture.md       # System architecture
├── src/workbench/
│   ├── approaches/           # Six approach implementations
│   ├── metrics/              # Usage, pricing, and evaluation
│   ├── providers/            # Provider interface and adapters
│   ├── store/                # SQLite persistence and models
│   ├── api.py                # FastAPI application
│   ├── runner.py             # Benchmark orchestration
│   ├── ui.py                 # Streamlit interface
│   └── mcp_server.py         # MCP server and tools
└── tests/                    # Unit and API tests
```

## Important limitations and result integrity

- **No fabricated pricing:** model prices are configured in `config/models.yaml`. Unknown prices remain `null`; cost is not calculated when pricing is unknown.
- **RAG implementation:** retrieval currently uses keyword overlap over text extracted from PDFs in `docs/`. It is not embedding-based or vector-database retrieval.
- **ReAct tool scope:** the calculator supports basic arithmetic only; it is not general-purpose code execution.
- **Judge cost:** judge usage is measured separately, but judge cost remains unknown until its pricing is verified and configured.
- **Provider limits:** Groq rate limits can interrupt a sweep. ReAct and Plan-and-Execute may issue multiple model requests per task.
- **Sweep execution:** the API runs sweeps synchronously. A provider exception can interrupt a sweep; already completed run records remain persisted. The approximate budget estimate cannot guarantee that a single run will stay within the limit.
- **Benchmark evidence:** a partial pilot validates workflow behavior, not which approach is universally best. No winning approach should be claimed without a sufficiently complete, repeated benchmark and documented evaluation method.

## Documentation

- [Architecture](docs/architecture.md)
- [Architecture Decision Records](docs/adr/)
- [Interview Preparation Guide](docs/interview_guide.md)

---

<div align="center">

**Built to replace LLM guesswork with measured experiments.**

</div>
