
import ast
import operator

from workbench.approaches.base import BaseApproach
from workbench.providers.base import LLMProvider, LLMResponse, ModelParams
from workbench.store.models import Task


class ReActApproach(BaseApproach):
    """A simple ReAct loop with a controlled calculator tool."""

    name = "react"

    def __init__(self, max_tool_calls: int = 3):
        if max_tool_calls < 0:
            raise ValueError("max_tool_calls cannot be negative")

        self.max_tool_calls = max_tool_calls

    def build_messages(self, task: Task) -> list[dict[str, str]]:
        return [
            {
                "role": "system",
                "content": (
                    "You solve tasks using a Reason and Act process. "
                    "You have access to one tool: calculator.\n\n"
                    "To use it, respond in exactly this format:\n"
                    "ACTION: calculator\n"
                    "ACTION_INPUT: 25 * 48\n\n"
                    "After receiving an observation, continue solving. "
                    "When finished, respond in this format:\n"
                    "FINAL: your answer\n\n"
                    "Only request tools when needed. Do not invent tool results."
                ),
            },
            {
                "role": "user",
                "content": task.question,
            },
        ]

    def _calculate(self, expression: str) -> str:
        """Evaluate basic arithmetic without using eval()."""

        if len(expression) > 100:
            raise ValueError("Expression is too long")

        allowed_operators = {
            ast.Add: operator.add,
            ast.Sub: operator.sub,
            ast.Mult: operator.mul,
            ast.Div: operator.truediv,
        }

        def evaluate(node):
            if isinstance(node, ast.Expression):
                return evaluate(node.body)

            if isinstance(node, ast.Constant) and type(node.value) in (int, float):
                return node.value

            if isinstance(node, ast.BinOp):
                operation = allowed_operators.get(type(node.op))
                if operation is None:
                    raise ValueError("Unsupported operator")
                return operation(evaluate(node.left), evaluate(node.right))

            if isinstance(node, ast.UnaryOp) and isinstance(
                node.op, (ast.UAdd, ast.USub)
            ):
                value = evaluate(node.operand)
                return value if isinstance(node.op, ast.UAdd) else -value

            raise ValueError("Invalid calculator expression")

        try:
            tree = ast.parse(expression, mode="eval")
            result = evaluate(tree)
            return str(result)
        except (SyntaxError, ZeroDivisionError, OverflowError) as exc:
            raise ValueError("Invalid calculator expression") from exc

    def _execute_tool(self, tool_name: str, tool_input: str) -> str:
        if tool_name != "calculator":
            return f"Tool error: unsupported tool '{tool_name}'"

        try:
            return self._calculate(tool_input)
        except ValueError as exc:
            return f"Tool error: {exc}"

    def run(
        self,
        task: Task,
        provider: LLMProvider,
        params: ModelParams,
    ) -> LLMResponse:
        messages = self.build_messages(task)
        tool_calls = 0

        while True:
            response = provider.complete(messages, params)
            response_text = response.text.strip()

            if response_text.startswith("FINAL:"):
                return response.model_copy(
                    update={"text": response_text.removeprefix("FINAL:").strip()}
                )

            lines = response_text.splitlines()
            action = next(
                (line.split(":", 1)[1].strip()
                 for line in lines if line.startswith("ACTION:")),
                None,
            )
            action_input = next(
                (line.split(":", 1)[1].strip()
                 for line in lines if line.startswith("ACTION_INPUT:")),
                None,
            )

            if action is None or action_input is None:
                return response

            if tool_calls >= self.max_tool_calls:
                return response.model_copy(
                    update={
                        "text": "Stopped: maximum tool-call limit reached. "
                        + response_text
                    }
                )

            observation = self._execute_tool(action, action_input)
            tool_calls += 1

            record_tool_call = getattr(provider, "record_tool_call", None)
            if callable(record_tool_call):
                record_tool_call()

            messages.extend(
                [
                    {"role": "assistant", "content": response_text},
                    {
                        "role": "user",
                        "content": f"Observation: {observation}",
                    },
                ]
            )
