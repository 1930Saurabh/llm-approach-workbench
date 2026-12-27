
from workbench.approaches.base import BaseApproach
from workbench.providers.base import LLMProvider, LLMResponse, ModelParams
from workbench.store.models import Task


class PlanExecuteApproach(BaseApproach):
    name = "plan_execute"

    def build_messages(self, task: Task) -> list[dict[str, str]]:
        return [
            {
                "role": "system",
                "content": (
                    "Break the user's problem into clear, "
                    "ordered steps. Return only the plan."
                ),
            },
            {"role": "user", "content": task.question},
        ]

    def run(
        self,
        task: Task,
        provider: LLMProvider,
        params: ModelParams,
    ) -> LLMResponse:
        # Stage 1: Generate a plan.
        plan_response = provider.complete(
            self.build_messages(task),
            params,
        )

        # Stage 2: Execute the plan.
        execution_messages = [
            {
                "role": "system",
                "content": (
                    "Follow the supplied plan to solve the problem. "
                    "Return a clear, concise final answer."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Original question:\n{task.question}\n\n"
                    f"Plan:\n{plan_response.text}\n\n"
                    "Execute the plan and provide the final answer."
                ),
            },
        ]

        final_response = provider.complete(
            execution_messages,
            params,
        )

        return LLMResponse(
            text=final_response.text,
            input_tokens=(
                plan_response.input_tokens
                + final_response.input_tokens
            ),
            output_tokens=(
                plan_response.output_tokens
                + final_response.output_tokens
            ),
            latency_ms=(
                plan_response.latency_ms
                + final_response.latency_ms
            ),
            raw_usage={
                "stages": 2,
                "planning": plan_response.raw_usage,
                "execution": final_response.raw_usage,
            },
        )
