
import re
from time import perf_counter

from workbench.approaches.base import BaseApproach
from workbench.providers.base import LLMProvider, LLMResponse, ModelParams
from workbench.store.models import Task


class RAGApproach(BaseApproach):
    name = "rag"

    def __init__(self, documents: list[str], top_k: int = 3):
        if not documents:
            raise ValueError("At least one document is required")
        if top_k < 1:
            raise ValueError("top_k must be at least 1")

        self.documents = documents
        self.top_k = top_k

    @staticmethod
    def _tokenize(text: str) -> set[str]:
        return set(re.findall(r"\b[a-zA-Z0-9]+\b", text.lower()))

    def retrieve(self, question: str) -> list[str]:
        query_terms = self._tokenize(question)

        scored_documents = []

        for document in self.documents:
            document_terms = self._tokenize(document)
            score = len(query_terms & document_terms)

            if score > 0:
                scored_documents.append((score, document))

        scored_documents.sort(key=lambda item: item[0], reverse=True)

        return [
            document
            for _, document in scored_documents[:self.top_k]
        ]

    def build_messages(self, task: Task) -> list[dict[str, str]]:
        context = self.retrieve(task.question)

        context_text = "\n\n".join(context) or "No relevant context found."

        return [
            {
                "role": "system",
                "content": (
                    "Answer using the supplied context. "
                    "If the context does not contain the answer, "
                    "say that the information is unavailable."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Context:\n{context_text}\n\n"
                    f"Question:\n{task.question}"
                ),
            },
        ]

    def run(
        self,
        task: Task,
        provider: LLMProvider,
        params: ModelParams,
    ) -> LLMResponse:
        retrieval_start = perf_counter()
        context = self.retrieve(task.question)
        retrieval_latency_ms = (
            perf_counter() - retrieval_start
        ) * 1000

        context_text = "\n\n".join(context) or "No relevant context found."

        messages = [
            {
                "role": "system",
                "content": (
                    "Answer using the supplied context. "
                    "If the context does not contain the answer, "
                    "say that the information is unavailable."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Context:\n{context_text}\n\n"
                    f"Question:\n{task.question}"
                ),
            },
        ]

        response = provider.complete(messages, params)

        return LLMResponse(
            text=response.text,
            input_tokens=response.input_tokens,
            output_tokens=response.output_tokens,
            latency_ms=response.latency_ms,
            raw_usage={
                "retrieval_latency_ms": retrieval_latency_ms,
                "retrieved_chunks": len(context),
                "top_k": self.top_k,
                "llm_usage": response.raw_usage,
            },
        )
