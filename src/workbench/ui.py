
import json
import os
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import pandas as pd
import streamlit as st

# -----------------------------
# Page configuration
# -----------------------------

st.set_page_config(
    page_title="LLM Approach Workbench",
    page_icon="🧪",
    layout="wide",
    initial_sidebar_state="expanded",
)


# -----------------------------
# Configuration
# -----------------------------

APPROACHES = {
    "direct": "Direct Prompting",
    "cot": "Chain of Thought",
    "react": "ReAct",
    "few_shot": "Few-Shot Prompting",
    "plan_execute": "Plan and Execute",
    "rag": "Retrieval-Augmented Generation",
}

CATEGORY_OPTIONS = {
    "Factual QA": "factual_qa",
    "Reasoning": "reasoning",
    "Tool Needed": "tool_needed",
}

DEFAULT_TASKS = [
    {
        "id": "task-001",
        "category": "factual_qa",
        "question": "What is the purpose of retrieval-augmented generation?",
        "reference_answer": (
            "RAG retrieves relevant external information and "
            "provides it to an LLM to improve its response."
        ),
        "context_doc_ids": [],
    }
]


# -----------------------------
# API client
# -----------------------------

def api_request(base_url, method, endpoint, payload=None):
    url = f"{base_url.rstrip('/')}{endpoint}"

    data = (
        json.dumps(payload).encode("utf-8")
        if payload is not None
        else None
    )

    request = Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method=method,
    )

    try:
        with urlopen(request, timeout=180) as response:
            return json.loads(response.read().decode("utf-8"))

    except HTTPError as exc:
        detail = exc.read().decode("utf-8")
        raise RuntimeError(
            f"API error {exc.code}: {detail}"
        ) from exc

    except URLError as exc:
        raise RuntimeError(
            f"Cannot connect to API: {exc.reason}"
        ) from exc


# -----------------------------
# Display helpers
# -----------------------------

def show_metric(label, value, help_text=None):
    st.metric(label, value, help=help_text)


def result_rows(summary):
    rows = []

    for approach, data in summary.get(
        "approach_summaries", {}
    ).items():
        rows.append(
            {
                "Approach": APPROACHES.get(approach, approach),
                "Avg Input Tokens": data.get(
                    "average_input_tokens", 0
                ),
                "Avg Output Tokens": data.get(
                    "average_output_tokens", 0
                ),
                "Avg Total Tokens": data.get(
                    "average_total_tokens", 0
                ),
                "Avg Latency (ms)": data.get(
                    "average_latency_ms", 0
                ),
                "Avg Cost (USD)": data.get(
                    "average_cost_usd"
                ),
                "Avg LLM Calls": data.get(
                    "average_llm_calls", 0
                ),
                "Avg Tool Calls": data.get(
                    "average_tool_calls", 0
                ),
            }
        )

    return rows


def show_run_details(summary):
    runs = summary.get("runs", [])

    if not runs:
        st.info("No individual run records are available.")
        return

    rows = [
        {
            "Task": run.get("task_id"),
            "Approach": APPROACHES.get(
                run.get("approach"),
                run.get("approach"),
            ),
            "Provider": run.get("provider"),
            "Model": run.get("model"),
            "Input Tokens": run.get("input_tokens"),
            "Output Tokens": run.get("output_tokens"),
            "Latency (ms)": round(
                run.get("latency_ms", 0), 2
            ),
            "Cost (USD)": run.get("cost_usd"),
            "Exact Match": run.get("exact_match"),
            "Quality Score": run.get("quality_score"),
            "Error": run.get("error"),
        }
        for run in runs
    ]

    st.dataframe(
        pd.DataFrame(rows),
        use_container_width=True,
        hide_index=True,
    )


# -----------------------------
# Session state
# -----------------------------

if "last_result" not in st.session_state:
    st.session_state.last_result = None

if "api_url" not in st.session_state:
    st.session_state.api_url = os.getenv(
        "WORKBENCH_API_URL", "http://127.0.0.1:8001"
    )

if "task_items" not in st.session_state:
    st.session_state.task_items = [
        {
            "id": 1,
            "question": DEFAULT_TASKS[0]["question"],
            "category": "factual_qa",
            "reference_answer": DEFAULT_TASKS[0]["reference_answer"],
        }
    ]

if "next_task_id" not in st.session_state:
    st.session_state.next_task_id = 2


# -----------------------------
# Styling
# -----------------------------

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1500px;
    }

    [data-testid="stMetric"] {
        background: #f7f9fc;
        border: 1px solid #e7ebf0;
        padding: 16px;
        border-radius: 12px;
    }

    .hero {
        padding: 24px 28px;
        border: 1px solid #e7ebf0;
        border-radius: 16px;
        background: linear-gradient(120deg, #f7f9fc, #ffffff);
        margin-bottom: 24px;
    }

    .muted {
        color: #64748b;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# -----------------------------
# Sidebar
# -----------------------------

with st.sidebar:
    st.title("🧪 Workbench")
    st.caption("LLM experimentation platform")

    st.divider()

    st.subheader("Connection")

    st.session_state.api_url = st.text_input(
        "Backend API",
        value=st.session_state.api_url,
    ).rstrip("/")

    if st.button(
        "Check connection",
        use_container_width=True,
    ):
        try:
            health = api_request(
                st.session_state.api_url,
                "GET",
                "/health",
            )

            st.session_state.health = health
            st.success("Backend connected")

        except RuntimeError as exc:
            st.session_state.health = None
            st.error(str(exc))

    health = st.session_state.get("health")

    if health:
        st.caption("Backend status")
        st.success(health.get("status", "Unknown"))

        available = health.get("available_providers", [])

        st.caption("Available providers")

        for provider in available:
            st.write(f"• {provider}")

    st.divider()

    st.caption("Benchmark configuration")
    st.write("Temperature: `0.0`")
    st.write("Approaches: `6`")
    st.write("Storage: `SQLite`")


# -----------------------------
# Header
# -----------------------------

st.markdown(
    """
    <div class="hero">
        <h1>LLM Approach Workbench</h1>
        <p class="muted">
            Benchmark, compare and evaluate different LLM approaches
            using measurable experiments.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)


overview_tab, experiment_tab, results_tab, technical_tab = st.tabs(
    [
        "Overview",
        "Run Experiment",
        "Results",
        "Technical Analysis",
    ]
)


# -----------------------------
# Overview
# -----------------------------

with overview_tab:
    st.subheader("Experiment overview")

    result = st.session_state.last_result

    if result:
        summary = result.get("summary", {})
        runs = summary.get("runs", [])

        total_runs = len(runs)

        total_tokens = sum(
            run.get("input_tokens", 0)
            + run.get("output_tokens", 0)
            for run in runs
        )

        total_latency = (
            sum(
                run.get("latency_ms", 0)
                for run in runs
            ) / total_runs
            if total_runs
            else 0
        )

        cost_values = [
            run.get("cost_usd")
            for run in runs
            if run.get("cost_usd") is not None
        ]

        total_cost = (
            sum(cost_values)
            if cost_values
            else None
        )

        c1, c2, c3, c4 = st.columns(4)

        with c1:
            show_metric("Total runs", total_runs)

        with c2:
            show_metric("Total tokens", f"{total_tokens:,}")

        with c3:
            show_metric(
                "Average latency",
                f"{total_latency:,.1f} ms",
            )

        with c4:
            show_metric(
                "Measured cost",
                (
                    f"${total_cost:.6f}"
                    if total_cost is not None
                    else "Unknown"
                ),
            )

        st.divider()

        st.subheader("Latest experiment")

        sweep = result.get("sweep", {})

        st.write(
            f"**Sweep ID:** `{sweep.get('id', 'Unavailable')}`"
        )

        st.write(
            f"**Started:** {sweep.get('started_at', 'Unavailable')}"
        )

        st.write(
            f"**Finished:** {sweep.get('finished_at', 'Unavailable')}"
        )

        rows = result_rows(summary)

        if rows:
            st.dataframe(
                pd.DataFrame(rows),
                use_container_width=True,
                hide_index=True,
            )

    else:
        st.info(
            "No experiment has been run in this session yet. "
            "Open Run Experiment to start your first benchmark."
        )

    st.divider()

    st.subheader("Supported approaches")

    cols = st.columns(3)

    for index, (key, label) in enumerate(APPROACHES.items()):
        with cols[index % 3]:
            st.markdown(f"**{label}**")
            st.caption(f"`{key}`")


# -----------------------------
# Run experiment
# -----------------------------

with experiment_tab:
    st.subheader("Configure benchmark")

    # -------------------------
    # Task builder
    # -------------------------

    st.subheader("Benchmark dataset")

    st.caption(
        "Add the questions you want to evaluate. "
        "You don't need to write JSON."
    )

    for index, task in enumerate(
        st.session_state.task_items
    ):
        task_id = task["id"]

        with st.container(border=True):
            header_col, remove_col = st.columns([5, 1])

            with header_col:
                st.markdown(f"**Task {index + 1}**")

            with remove_col:
                if st.button(
                    "Remove",
                    key=f"remove_task_{task_id}",
                    disabled=(
                        len(st.session_state.task_items) == 1
                    ),
                    use_container_width=True,
                ):
                    st.session_state.task_items = [
                        item
                        for item in st.session_state.task_items
                        if item["id"] != task_id
                    ]

                    st.rerun()

            st.text_area(
                "Question",
                key=f"task_question_{task_id}",
                value=task["question"],
                height=90,
                placeholder="Enter your benchmark question...",
            )

            st.selectbox(
                "Category",
                options=list(CATEGORY_OPTIONS.keys()),
                index=list(CATEGORY_OPTIONS.values()).index(
                    task["category"]
                ),
                key=f"task_category_{task_id}",
            )

            st.text_area(
                "Expected answer (optional)",
                key=f"task_answer_{task_id}",
                value=task["reference_answer"],
                height=75,
                placeholder="Enter the expected answer, if available...",
            )

    if st.button(
        "＋ Add another task",
        use_container_width=True,
    ):
        new_id = st.session_state.next_task_id

        st.session_state.task_items.append(
            {
                "id": new_id,
                "question": "",
                "category": "factual_qa",
                "reference_answer": "",
            }
        )

        st.session_state.next_task_id += 1
        st.rerun()

    st.caption(
        f"{len(st.session_state.task_items)} task(s) added."
    )

    st.divider()

    # -------------------------
    # Experiment configuration
    # -------------------------

    st.subheader("Experiment configuration")

    with st.form("benchmark_form"):
        col1, col2 = st.columns(2)

        with col1:
            provider = st.selectbox(
                "Provider",
                ["groq", "openai"],
                index=0,
                help=(
                    "OpenAI requires OPENAI_API_KEY "
                    "to be configured."
                ),
            )

            selected_labels = st.multiselect(
                "Approaches",
                options=list(APPROACHES.values()),
                default=[
                    "Direct Prompting",
                    "Chain of Thought",
                    "Few-Shot Prompting",
                ],
            )

            selected_approaches = [
                key
                for key, label in APPROACHES.items()
                if label in selected_labels
            ]

        with col2:
            repeats = st.number_input(
                "Repeats per task",
                min_value=1,
                max_value=20,
                value=3,
            )

            max_tokens = st.number_input(
                "Maximum output tokens",
                min_value=1,
                max_value=8192,
                value=512,
                step=64,
            )

            use_judge = st.checkbox(
                "LLM-as-a-judge evaluation",
                value=False,
                help=(
                    "Uses a separate Groq model (openai/gpt-oss-120b) "
                    "to score each answer. Judge tokens and latency are "
                    "tracked separately; judge pricing is currently unknown."
                ),
            )

        st.divider()

        # -------------------------
        # Budget controls
        # -------------------------

        st.subheader("Budget limit")

        use_budget = st.checkbox(
            "Enable maximum experiment budget",
            value=False,
        )

        max_budget = None
        confirm_over_budget = False

        if use_budget:
            max_budget = st.number_input(
                "Maximum budget (USD)",
                min_value=0.01,
                value=1.00,
                step=0.10,
                help=(
                    "The experiment will stop if actual spending "
                    "reaches this limit."
                ),
            )

            confirm_over_budget = st.checkbox(
                "Allow execution when estimated cost exceeds budget",
                value=False,
                help=(
                    "Approves an estimate above your budget. "
                    "The actual spending guard still applies."
                ),
            )

        st.divider()

        st.caption(
            "Temperature is fixed at 0.0 to keep comparisons fair. "
            "Use the same tasks and configuration when comparing approaches."
        )

        submitted = st.form_submit_button(
            "Run benchmark",
            type="primary",
            use_container_width=True,
        )

    # -------------------------
    # Submit experiment
    # -------------------------

    if submitted:
        if not selected_approaches:
            st.error("Select at least one approach.")

        else:
            try:
                tasks = []

                for index, task in enumerate(
                    st.session_state.task_items,
                    start=1,
                ):
                    task_id = task["id"]

                    question = st.session_state[
                        f"task_question_{task_id}"
                    ].strip()

                    if not question:
                        raise ValueError(
                            f"Please enter a question for Task {index}."
                        )

                    category_label = st.session_state[
                        f"task_category_{task_id}"
                    ]

                    reference_answer = st.session_state[
                        f"task_answer_{task_id}"
                    ].strip()

                    tasks.append(
                        {
                            "id": f"task-{index:03d}",
                            "category": CATEGORY_OPTIONS[
                                category_label
                            ],
                            "question": question,
                            "reference_answer": reference_answer,
                            "context_doc_ids": [],
                        }
                    )

                payload = {
                    "provider": provider,
                    "tasks": tasks,
                    "approaches": selected_approaches,
                    "params": {
                        "temperature": 0.0,
                        "max_output_tokens": int(max_tokens),
                    },
                    "repeats": int(repeats),
                    "max_budget_usd": max_budget,
                    "confirm_over_budget": confirm_over_budget,
                    "use_judge": use_judge,
                }

                with st.spinner(
                    "Running experiments. This may take a while..."
                ):
                    result = api_request(
                        st.session_state.api_url,
                        "POST",
                        "/sweeps",
                        payload,
                    )

                st.session_state.last_result = result

                st.success("Benchmark execution finished.")

                st.info(
                    "Open Results to inspect the measurements."
                )

            except (ValueError, RuntimeError) as exc:
                st.error(str(exc))


# -----------------------------
# Results
# -----------------------------

with results_tab:
    st.subheader("Benchmark results")

    result = st.session_state.last_result

    if result:
        summary = result.get("summary", {})
        rows = result_rows(summary)

        if rows:
            st.subheader("Approach comparison")

            comparison = pd.DataFrame(rows)

            st.dataframe(
                comparison,
                use_container_width=True,
                hide_index=True,
            )

            chart_col1, chart_col2 = st.columns(2)

            with chart_col1:
                st.markdown("**Average latency by approach**")

                latency_data = comparison.set_index(
                    "Approach"
                )[["Avg Latency (ms)"]]

                st.bar_chart(latency_data)

            with chart_col2:
                st.markdown("**Average token usage**")

                token_data = comparison.set_index(
                    "Approach"
                )[
                    [
                        "Avg Input Tokens",
                        "Avg Output Tokens",
                    ]
                ]

                st.bar_chart(token_data)

            cost_rows = comparison.dropna(
                subset=["Avg Cost (USD)"]
            )

            if not cost_rows.empty:
                st.markdown(
                    "**Average cost by approach (USD)**"
                )

                st.bar_chart(
                    cost_rows.set_index("Approach")[
                        ["Avg Cost (USD)"]
                    ]
                )

        st.divider()

        st.subheader("Individual runs")

        show_run_details(summary)

        with st.expander("Raw sweep response"):
            st.json(result)

    else:
        st.info(
            "Run a benchmark to see comparison charts and metrics."
        )

    st.divider()

    st.subheader("Retrieve a saved sweep")

    sweep_id = st.text_input("Existing sweep ID")

    if st.button("Load saved sweep"):
        if not sweep_id.strip():
            st.warning("Enter a sweep ID.")

        else:
            try:
                saved = api_request(
                    st.session_state.api_url,
                    "GET",
                    f"/sweeps/{sweep_id.strip()}",
                )

                st.json(saved)

            except RuntimeError as exc:
                st.error(str(exc))


# -----------------------------
# Technical analysis
# -----------------------------

with technical_tab:
    st.subheader("System architecture")

    st.markdown(
        """
        ```text
        Streamlit UI
             |
             v
        FastAPI backend
             |
             v
        Benchmark Runner
             |
             +---- Approach implementations
             |       +-- Direct Prompting
             |       +-- Chain of Thought
             |       +-- ReAct
             |       +-- Few-Shot
             |       +-- Plan and Execute
             |       +-- RAG
             |
             +---- Provider abstraction
             |       +-- Groq
             |       +-- OpenAI
             |
             +---- Metrics and evaluation
             |
             v
        SQLite experiment storage
        ```
        """
    )

    st.divider()

    st.subheader("Core components")

    with st.expander("Approach layer"):
        st.write(
            "Implements six interchangeable prompting and execution "
            "strategies behind a common approach interface."
        )

    with st.expander("Provider layer"):
        st.write(
            "Provides a shared interface for model providers. "
            "Groq and OpenAI implementations can be selected through "
            "the API configuration."
        )

    with st.expander("Metrics and evaluation"):
        st.write(
            "Tracks token usage, latency, estimated or measured cost "
            "when pricing is configured, tool calls, exact match and "
            "optional LLM judge scores."
        )

    with st.expander("RAG implementation"):
        st.write(
            "The current RAG implementation uses keyword-overlap "
            "retrieval over loaded documents. It does not currently "
            "use embedding-based semantic retrieval."
        )

    with st.expander("MCP integration"):
        st.write(
            "The MCP server exposes approach discovery, benchmark "
            "execution and saved sweep retrieval as tools. "
            "It reuses the existing benchmark runner."
        )

    with st.expander("Benchmark fairness"):
        st.write(
            "Temperature is held at 0.0. Comparisons should use "
            "the same dataset, provider, model, output-token limit "
            "and repeat count. The approach is the independent variable."
        )

    st.caption(
        "This page documents the current implementation, not "
        "unimplemented future capabilities."
    )


# -----------------------------
# Footer
# -----------------------------

st.divider()

st.caption(
    "LLM Approach Workbench · Experimental benchmarking platform"
)
