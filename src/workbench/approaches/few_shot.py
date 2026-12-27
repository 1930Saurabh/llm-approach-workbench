
from workbench.approaches.base import BaseApproach
from workbench.store.models import Task


class FewShotApproach(BaseApproach):
    name = "few_shot"

    def __init__(
        self,
        examples: list[tuple[str, str]] | None = None,
    ):
        self.examples = examples or [
            (
                "What is an API?",
                "An API allows different software systems to communicate.",
            ),
            (
                "What is SQL?",
                "SQL is a language used to manage relational databases.",
            ),
        ]

    def build_messages(self, task: Task) -> list[dict[str, str]]:
        messages = [
            {
                "role": "system",
                "content": (
                    "Answer the user's question by following the "
                    "style and format demonstrated in the examples. "
                    "Keep the answer clear and concise."
                ),
            }
        ]

        for question, answer in self.examples:
            messages.append({"role": "user", "content": question})
            messages.append({"role": "assistant", "content": answer})

        messages.append(
            {"role": "user", "content": task.question}
        )

        return messages
