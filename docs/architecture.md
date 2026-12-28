# Architecture

## Runtime flow

1. A user configures tasks, approaches, provider, model parameters, repetitions and optional budget/judge settings in Streamlit or sends a request to FastAPI.
2. FastAPI validates the request, resolves configured providers and approaches, and creates a sweep record.
3. BenchmarkRunner executes each task/approach/repetition combination.
4. Each approach builds messages and calls the shared provider interface. ReAct can call a provider's native tool interface for the constrained calculator; Plan-and-Execute performs separate planning and execution calls.
5. MetricsCollector records provider calls, tokens, latency, failures, retries and tool invocations.
6. PricingEngine calculates cost only when both configured input and output prices are known.
7. Optional QualityEvaluator scores answers with a separate judge provider and records judge usage separately.
8. SQLiteStore persists sweep metadata and run results.

## Main components

| Component | Responsibility |
|---|---|
| `api.py` | FastAPI endpoints, runtime/provider configuration |
| `runner.py` | Sweep orchestration, repeats and budget checks |
| `approaches/` | Six interchangeable prompting/retrieval strategies |
| `providers/` | Common provider interface plus Groq and OpenAI adapters |
| `metrics/collector.py` | Aggregates model-call metrics |
| `metrics/pricing.py` | Configuration-driven cost calculation |
| `metrics/evaluator.py` | Exact match, LLM judge and calibration |
| `store/` | Pydantic records and SQLite persistence |
| `ui.py` | Streamlit experiment interface |
| `mcp_server.py` | MCP tools over the same runtime |

## Fair comparison requirements

For an interpretable comparison, hold the task set, provider/model, temperature and output-token limit constant. Change the approach being evaluated. Use repeated runs where possible, retain failed runs, and report sample size. Judge calls and costs must be reported separately from generation calls.

## Known design limitations

- RAG retrieval is keyword-overlap based and does not use embeddings or a vector database.
- The ReAct calculator supports a deliberately small arithmetic expression set.
- Budget estimates are approximate; actual usage can exceed a limit within a single in-flight run.
- Sweep execution is synchronous. Provider rate limits or errors can interrupt a sweep.
- A small pilot is a functional check, not evidence of a generally best-performing approach.
