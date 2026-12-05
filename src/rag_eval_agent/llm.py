"""Step 5: the chat model client and LangFuse tracing, shared by the baseline RAG and the agent."""

from langchain_openai import ChatOpenAI

from rag_eval_agent.config import CHAT_MODEL, LLM_API_KEY, LLM_BASE_URL, LLM_TEMPERATURE, TRACING


def make_llm() -> ChatOpenAI:
    """Connect to any OpenAI-compatible server (local vLLM by default; set in .env)."""
    return ChatOpenAI(base_url=LLM_BASE_URL, api_key=LLM_API_KEY, model=CHAT_MODEL, temperature=LLM_TEMPERATURE)


def tracing_callbacks() -> list:
    """Return the LangFuse callback handler if tracing is on: it records every model and tool call as a trace."""
    if not TRACING:
        return []
    from langfuse.langchain import CallbackHandler   # imported here, so the project runs without LangFuse
    return [CallbackHandler()]


def flush_traces() -> None:
    """Send buffered traces to LangFuse before the program exits."""
    if TRACING:
        from langfuse import get_client
        get_client().flush()
