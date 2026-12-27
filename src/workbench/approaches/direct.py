
from workbench.approaches.base import BaseApproach
from workbench.store.models import Task


class DirectApproach(BaseApproach):
    """Send the task directly to the LLM without extra reasoning steps."""

    name = "direct"

    def build_messages(self, task: Task) -> list[dict[str, str]]:
        return [
            {
                "role": "system",
                "content": (
                    "You are a helpful and accurate assistant. "
                    "Answer the user's question clearly and directly. "
                    "Do not invent facts."
                ),
            },
            {
                "role": "user",
                "content": task.question,
            },
        ]
