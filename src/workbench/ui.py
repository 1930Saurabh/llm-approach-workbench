
import json
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import streamlit as st

API_URL = "http://127.0.0.1:8000"

APPROACHES = [
    "direct",
    "cot",
    "react",
    "few_shot",
    "plan_execute",
    "rag",
]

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


def api_request(method: str, endpoint: str, payload=None):
    url = f"{API_URL}{endpoint}"
    data = None

    headers = {"Content-Type": "application/json"}

    if payload is not None:
        data = json.dumps(payload).encode("utf-8")

    request = Request(
        url,
        data=data,
        headers=headers,
        method=method,
    )

    try:
        with urlopen(request, timeout=120) as response:
            return json.loads(response.read().decode("utf-8"))

    except HTTPError as exc:
        detail = exc.read().decode("utf-8")
        raise RuntimeError(
            f"API returned {exc.code}: {detail}"
        ) from exc

    except URLError as exc:
        raise RuntimeError(
            f"Cannot connect to API: {exc.reason}"
        ) from exc


st.set_page_config(
    page_title="LLM Approach Workbench",
    page_icon="🧪",
    layout="wide",
)

st.title("LLM Approach Workbench")
st.caption("Compare LLM approaches using measurable experiments.")

with st.sidebar:
    st.header("Backend")

    api_url = st.text_input(
        "API URL",
        value=API_URL,
    )

    API_URL = api_url.rstrip("/")

    if st.button("Check API", use_container_width=True):
        try:
            health = api_request("GET", "/health")
            st.success(health["status"])
        except RuntimeError as exc:
            st.error(str(exc))

st.header("Configure experiment")

col1, col2 = st.columns(2)

with col1:
    selected_approaches = st.multiselect(
        "Select approaches",
        options=APPROACHES,
        default=["direct", "cot", "few_shot"],
    )

    repeats = st.number_input(
        "Repeats per task",
        min_value=1,
        max_value=20,
        value=3,
        step=1,
    )

with col2:
    max_output_tokens = st.number_input(
        "Maximum output tokens",
        min_value=1,
        max_value=8192,
        value=512,
        step=64,
    )

    use_budget = st.checkbox("Set a budget limit")

    max_budget = None
    if use_budget:
        max_budget = st.number_input(
            "Maximum budget (USD)",
            min_value=0.01,
            value=1.0,
            step=0.10,
        )

confirm_over_budget = st.checkbox(
    "Allow experiment if estimated cost exceeds budget"
)

st.caption("Temperature is fixed at 0.0 for fair comparisons.")

st.divider()

st.header("Benchmark tasks")

tasks_json = st.text_area(
    "Tasks (JSON)",
    value=json.dumps(DEFAULT_TASKS, indent=2),
    height=280,
)

run_button = st.button(
    "Run benchmark",
    type="primary",
    use_container_width=True,
)

if run_button:
    if not selected_approaches:
        st.error("Select at least one approach.")

    else:
        try:
            tasks = json.loads(tasks_json)

            if not isinstance(tasks, list) or not tasks:
                raise ValueError("Tasks must be a non-empty JSON list.")

            payload = {
                "tasks": tasks,
                "approaches": selected_approaches,
                "params": {
                    "temperature": 0.0,
                    "max_output_tokens": int(max_output_tokens),
                },
                "repeats": int(repeats),
                "max_budget_usd": max_budget,
                "confirm_over_budget": confirm_over_budget,
                "use_judge": False,
            }

            with st.spinner("Running benchmark..."):
                result = api_request(
                    "POST",
                    "/sweeps",
                    payload,
                )

            st.session_state["last_result"] = result
            st.success("Benchmark completed.")

        except json.JSONDecodeError as exc:
            st.error(f"Invalid JSON: {exc}")

        except (ValueError, RuntimeError) as exc:
            st.error(str(exc))

if "last_result" in st.session_state:
    result = st.session_state["last_result"]

    st.divider()
    st.header("Benchmark results")

    st.subheader("Sweep")
    st.json(result.get("sweep", {}))

    st.subheader("Summary")
    st.json(result.get("summary", {}))
