from langchain_ollama import ChatOllama, OllamaEmbeddings

from knowledge_base_mcp_server.config import Settings


def chat_model(settings: Settings, temperature: float | None = None) -> ChatOllama:
    return ChatOllama(
        model=settings.chat_model,
        base_url=settings.ollama_base_url,
        temperature=settings.llm_temperature if temperature is None else temperature,
        num_ctx=settings.llm_num_ctx,
        reasoning=False,
    )


def vision_model(settings: Settings) -> ChatOllama:
    return ChatOllama(
        model=settings.vision_model,
        base_url=settings.ollama_base_url,
        temperature=0.0,
        num_ctx=settings.llm_num_ctx,
    )


def embeddings(settings: Settings) -> OllamaEmbeddings:
    return OllamaEmbeddings(model=settings.embedding_model, base_url=settings.ollama_base_url)
