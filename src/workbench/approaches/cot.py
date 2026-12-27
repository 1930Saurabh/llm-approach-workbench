
from workbench.approaches.base import BaseApproach
from workbench.store.models import Task


class ChainOfThoughtApproach(BaseApproach):
    """Encourage structured problem-solving before giving a final answer."""

    name = "cot"

    def build_messages(self, task: Task) -> list[dict[str, str]]:
        return [
            {
                "role": "system",
                "content": (
                    "Solve the problem carefully and systematically. "
                    "Check your answer for accuracy. "
                    "Return a concise final answer with a brief explanation. "
                    "Do not invent facts."
                ),
            },
            {
                "role": "user",
                "content": task.question,
            },
        ]
