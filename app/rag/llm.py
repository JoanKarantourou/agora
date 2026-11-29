"""The local LLM, served by Ollama."""

from collections.abc import AsyncIterator

from ollama import AsyncClient, ChatResponse, Client

from app.config import get_ollama_keep_alive, get_ollama_model, get_ollama_url
from app.timing import ns_to_ms, record

TEMPERATURE = 0.1  # low: stick to the passages rather than improvise


def record_stats(response: ChatResponse) -> None:
    """Record the stats Ollama sends with the final response (durations in ns, converted to ms).

    Any of them can be missing from a response; that is passed on as None, never guessed.
    """
    record(
        load_ms=ns_to_ms(response.load_duration),
        prompt_eval_ms=ns_to_ms(response.prompt_eval_duration),
        prompt_tokens=response.prompt_eval_count,
        gen_ms=ns_to_ms(response.eval_duration),
        gen_tokens=response.eval_count,
    )


class OllamaLLM:
    def __init__(
        self, model: str | None = None, url: str | None = None, keep_alive: str | None = None
    ) -> None:
        self.model = model or get_ollama_model()
        # Long enough that the model is still loaded for the next question (reloading takes ~15 s).
        self.keep_alive = keep_alive or get_ollama_keep_alive()
        host = url or get_ollama_url()
        self.client = Client(host=host)
        # Used by streaming endpoints, so a long answer doesn't hold up other requests.
        self.async_client = AsyncClient(host=host)

    def chat(self, messages: list[dict[str, str]]) -> str:
        response = self.client.chat(
            model=self.model,
            messages=messages,
            options={"temperature": TEMPERATURE},
            keep_alive=self.keep_alive,
        )
        record_stats(response)
        return response.message.content

    def warm_up(self) -> None:
        """Load the model now, with our keep_alive, by generating at most one token."""
        self.client.generate(
            model=self.model, prompt="Hi", options={"num_predict": 1}, keep_alive=self.keep_alive
        )

    async def stream(self, messages: list[dict[str, str]]) -> AsyncIterator[str]:
        """The answer's text pieces as Ollama produces them."""
        parts = await self.async_client.chat(
            model=self.model,
            messages=messages,
            options={"temperature": TEMPERATURE},
            keep_alive=self.keep_alive,
            stream=True,
        )
        async for part in parts:
            if part.message.content:
                yield part.message.content
            if part.done:  # only the last part carries the stats
                record_stats(part)
