import os
import time
from functools import lru_cache
from pathlib import Path
import yaml
from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)

# Locally, let .env override stale shell/Windows env vars.
# In CI (GitHub Actions sets CI=true), keep workflow env vars intact.
load_dotenv(override=not os.getenv("CI"))

ROOT = Path(__file__).resolve().parent.parent
DOC_PATH = ROOT / "docs" / "refund_policy.md"
DEFAULT_PROMPT_PATH = ROOT / "app" / "prompts" / "v1_baseline.yaml"

ALLOWED_CHAT_MODELS = {"gpt-4o-mini", "gpt-5.4-nano", "gpt-5.5"}
ALLOWED_EMBEDDING_MODELS = {"text-embedding-3-small"}
JUDGE_MODEL = "gpt-4o-mini"

# Approximate pricing per 1M tokens (USD) for eval cost visibility.
MODEL_PRICING_PER_1M = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-5.4-nano": (0.20, 1.25),
    "gpt-5.5": (5.00, 30.00),
}


def _require_allowed_model(value: str, allowed: set[str], var_name: str) -> str:
    if value not in allowed:
        raise ValueError(
            f"{var_name}={value!r} is not allowed. Use one of {sorted(allowed)}."
        )
    return value


MODEL_NAME = _require_allowed_model(
    os.getenv("OPENAI_MODEL_NAME", "gpt-4o-mini"),
    ALLOWED_CHAT_MODELS,
    "OPENAI_MODEL_NAME",
)
EMBEDDING_MODEL = _require_allowed_model(
    os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"),
    ALLOWED_EMBEDDING_MODELS,
    "OPENAI_EMBEDDING_MODEL",
)


def _estimate_cost_usd(
    prompt_tokens: int, completion_tokens: int, model_name: str
) -> float:
    """Turn raw token counts into a rough dollar estimate."""
    in_rate, out_rate = MODEL_PRICING_PER_1M.get(model_name, (0.0, 0.0))
    in_cost = (prompt_tokens / 1_000_000) * in_rate
    out_cost = (completion_tokens / 1_000_000) * out_rate
    return round(in_cost + out_cost, 6)


def _load_prompt() -> dict:
    prompt_path = Path(os.getenv("PROMPT_FILE", str(DEFAULT_PROMPT_PATH)))
    if not prompt_path.is_absolute():
        prompt_path = ROOT / prompt_path
    return yaml.safe_load(prompt_path.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def _get_retriever():
    text = DOC_PATH.read_text(encoding="utf-8")

    # Keep each policy section intact under its Markdown heading
    header_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=[("#", "h1"), ("##", "h2")],
        strip_headers=False,
    )
    sections = header_splitter.split_text(text)

    # Subdivide only if a single section grows larger than 600 chars
    char_splitter = RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=80)
    docs = char_splitter.split_documents(sections)

    embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL)
    vectorstore = FAISS.from_documents(docs, embedding=embeddings)

    # k=4 ensures multi-section queries never drop a required policy section
    return vectorstore.as_retriever(search_kwargs={"k": 4})


def answer_query(question: str) -> dict:
    prompt_cfg = _load_prompt()
    start = time.perf_counter()

    docs = _get_retriever().invoke(question)
    contexts = [d.page_content for d in docs]
    context_block = "\n\n---\n\n".join(contexts)

    llm = ChatOpenAI(model=MODEL_NAME, temperature=0)
    messages = [
        ("system", prompt_cfg["system_prompt"]),
        ("human", f"Context:\n{context_block}\n\nQuestion: {question}"),
    ]
    response = llm.invoke(messages)
    latency_ms = round((time.perf_counter() - start) * 1000, 1)

    usage = response.response_metadata.get("token_usage", {})
    prompt_tokens = usage.get("prompt_tokens", 0)
    completion_tokens = usage.get("completion_tokens", 0)
    total_tokens = usage.get("total_tokens", prompt_tokens + completion_tokens)

    return {
        "answer": response.content,
        "contexts": contexts,
        "prompt_version": prompt_cfg.get("version", "unknown"),
        "model": MODEL_NAME,
        "latency_ms": latency_ms,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "estimated_cost_usd": _estimate_cost_usd(
            prompt_tokens, completion_tokens, MODEL_NAME
        ),
    }