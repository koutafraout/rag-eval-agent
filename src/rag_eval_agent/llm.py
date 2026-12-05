"""Step 5: the chat model client, shared by the baseline RAG and the agent."""

from langchain_openai import ChatOpenAI

from rag_eval_agent.config import CHAT_MODEL, LLM_API_KEY, LLM_BASE_URL, LLM_TEMPERATURE


def make_llm() -> ChatOpenAI:
    """Connect to any OpenAI-compatible server (local vLLM by default; set in .env)."""
    return ChatOpenAI(base_url=LLM_BASE_URL, api_key=LLM_API_KEY, model=CHAT_MODEL, temperature=LLM_TEMPERATURE)
