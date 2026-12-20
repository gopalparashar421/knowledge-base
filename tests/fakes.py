from collections.abc import Callable
from typing import Any

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda


class FakeLLM:
    """Stands in for ChatOllama: structured calls are answered by per-schema handlers that
    receive the prompt text; plain calls by `text_handler`."""

    def __init__(
        self,
        structured: dict[type, Callable[[str], Any]] | None = None,
        text_handler: Callable[[str], str] | None = None,
    ):
        self.structured = structured or {}
        self.text_handler = text_handler or (lambda prompt: "")
        self.calls: list[tuple[str, str]] = []

    @staticmethod
    def _prompt(messages) -> str:
        if isinstance(messages, str):
            return messages
        return "\n".join(str(m.content) for m in messages)

    def with_structured_output(self, schema, **_):
        def run(messages):
            prompt = self._prompt(messages)
            self.calls.append((schema.__name__, prompt))
            handler = self.structured.get(schema)
            if handler is None:
                raise RuntimeError(f"no handler for {schema.__name__}")
            return handler(prompt)

        return RunnableLambda(run)

    async def ainvoke(self, messages, **_):
        prompt = self._prompt(messages)
        self.calls.append(("text", prompt))
        return AIMessage(content=self.text_handler(prompt))
