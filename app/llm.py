"""Answer generation. Without an API key the service still works and returns the best passages."""

from typing import Protocol

from .store.base import Hit

SYSTEM_PROMPT = (
    "Answer the question using only the numbered sources. Cite sources like [1] or [2]. "
    "If the sources do not contain the answer, say you don't know."
)


def build_prompt(question: str, hits: list[Hit]) -> str:
    sources = "\n\n".join(f"[{i}] ({h.title})\n{h.text}" for i, h in enumerate(hits, start=1))
    return f"Sources:\n{sources}\n\nQuestion: {question}"


class Generator(Protocol):
    def answer(self, question: str, hits: list[Hit]) -> str: ...


class ExtractiveGenerator:
    """No LLM: returns the top passage, labelled as such."""

    def answer(self, question, hits):
        if not hits:
            return "I don't know — no documents matched the question."
        return f"Most relevant passage [1]: {hits[0].text}"


class OpenAIGenerator:
    def __init__(self, api_key: str, model: str):
        from openai import OpenAI

        self.client = OpenAI(api_key=api_key)
        self.model = model

    def answer(self, question, hits):
        if not hits:
            return "I don't know — no documents matched the question."
        resp = self.client.chat.completions.create(
            model=self.model,
            temperature=0,
            messages=[{"role": "system", "content": SYSTEM_PROMPT},
                      {"role": "user", "content": build_prompt(question, hits)}],
        )
        return resp.choices[0].message.content or ""
