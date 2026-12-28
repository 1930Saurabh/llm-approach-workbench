# Interview guide

## 60-second project explanation

LLM Approach Workbench is an experimentation platform that runs the same tasks through six LLM approaches—Direct, Chain-of-Thought prompting, ReAct, Few-Shot, Plan-and-Execute and RAG. It uses a shared provider interface so Groq and OpenAI adapters can be swapped without rewriting approach logic. A benchmark runner orchestrates task/approach/repetition combinations, while a metrics collector records tokens, latency, model calls, tool calls, failures and retries. Pricing is configuration-driven, results are persisted in SQLite, and an optional separate LLM judge records quality scores and its own usage. FastAPI exposes the runtime, Streamlit provides the UI, and FastMCP exposes benchmark tools to MCP clients.

## Architecture questions

**Why a shared provider interface?**  
It decouples approach implementations from vendor SDKs and makes deterministic mock providers possible for offline tests.

**Why hold temperature constant?**  
The benchmark is intended to compare approaches. Changing temperature at the same time introduces another variable and weakens attribution.

**How does ReAct work here?**  
The model can request a calculator tool. The application validates and executes a restricted arithmetic expression, returns the observation to the model, and lets it produce a final answer. Tool execution is not arbitrary Python evaluation.

**How is Plan-and-Execute measured?**  
Planning and execution are separate model calls, so both contribute to model-call, token, latency and cost metrics.

**What is the current RAG implementation?**  
It extracts text from PDFs and retrieves chunks/documents using keyword overlap. It is not semantic embedding retrieval and does not use a vector database.

**How is cost calculated?**  
Input/output token usage is multiplied by prices configured per model in YAML. If a price is unknown, cost remains null rather than being guessed.

**Why use a separate LLM judge?**  
It evaluates generated answers against a rubric independently of the generation approach. Judge tokens, latency and cost are tracked separately to avoid hiding evaluation overhead.

**What happens when a provider rate-limits a request?**  
The provider can reject the call and interrupt the synchronous sweep. Completed run records remain persisted. The current runner does not provide automatic resume/retry orchestration for every provider failure.

**How do you keep tests offline?**  
Provider interfaces allow deterministic mock implementations. Unit and API tests can run without API keys or network calls.

## Be precise about evidence

Do not claim one approach is best without a completed, sufficiently repeated benchmark. Report the actual task count, model, parameters, repetitions, failed runs, price source and evaluation method. Distinguish implemented features from future improvements.
