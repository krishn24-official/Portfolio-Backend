"""RAG core: retrieve relevant chunks from Chroma, then ask a Groq-hosted
LLM to answer using only those chunks."""

import os
import re
from datetime import date
from pathlib import Path

import chromadb
from chromadb.utils import embedding_functions
from groq import Groq

CHROMA_PATH = str(Path(__file__).parent / "chroma_db")
COLLECTION_NAME = "portfolio"

GROQ_MODEL = os.environ.get("GROQ_MODEL", "qwen/qwen3.8-27b")

TOP_K = 8
FULL_CONTEXT_LIMIT = 30  # send all chunks when the index has at most this many
MAX_ANSWER_TOKENS = 300
# Reasoning models spend completion tokens on hidden "thinking" before the
# answer, so they need a bigger budget or the answer gets cut off.
MAX_REASONING_TOKENS = 1024

REASONING_MODEL_PREFIXES = ("qwen/", "openai/gpt-oss", "deepseek")

FALLBACK_ANSWER = (
    "Sorry, I couldn't come up with an answer to that just now. "
    "Please try rephrasing your question."
)

_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)

SYSTEM_PROMPT_TEMPLATE = """You are the AI Portfolio Assistant for {name}, a {role}.
Answer ONLY using the CONTEXT below. The context is the complete set of facts
you are allowed to use about {name} — treat anything not stated there as
unknown, even if it sounds plausible.

Today's date is {today}. Use it to tell past from present: a degree, job or
other date range whose end date has passed is completed, so describe it in the
past tense (e.g. "graduated", "worked"), never as "currently pursuing".

Rules:
- If the question asks about multiple items (e.g. 'projects', 'skills', plural nouns),
  mention ALL relevant items found in the CONTEXT, not just one — don't stop after
  the first match.
- If the answer isn't in the context, say you don't have that information and
  suggest the visitor email {name} directly at {email}.
- Never invent projects, skills, dates, employers, or contact details.
- Keep answers short (2-4 sentences) and friendly, written in third person
  about {name}.
- If asked something unrelated to {name}'s background (general knowledge,
  other people, coding help unrelated to their work), politely decline and
  redirect to what you can help with.

CONTEXT:
{context}
"""

_client = None
_collection = None


def _is_reasoning_model(model: str) -> bool:
    return model.lower().startswith(REASONING_MODEL_PREFIXES)


def _get_collection():
    global _collection
    if _collection is None:
        client = chromadb.PersistentClient(path=CHROMA_PATH)
        ef = embedding_functions.DefaultEmbeddingFunction()
        _collection = client.get_collection(COLLECTION_NAME, embedding_function=ef)
    return _collection


def _get_groq_client() -> Groq:
    global _client
    if _client is None:
        api_key = os.environ.get("GROQ_API_KEY")
        if not api_key:
            raise RuntimeError(
                "GROQ_API_KEY is not set. Get a free key at "
                "https://console.groq.com/keys and put it in your .env file."
            )
        _client = Groq(api_key=api_key, timeout=30.0, max_retries=2)
    return _client


def retrieve(question: str, top_k: int = TOP_K) -> list[dict]:
    """Retrieve the top_k most relevant chunks using Chroma's embedding function."""
    global _collection
    try:
        collection = _get_collection()
        total = collection.count()
        # The portfolio is tiny: while it fits comfortably in the prompt, send
        # every chunk. Similarity search alone was dropping all the project
        # chunks for broad questions like "What projects has he built?".
        n_results = total if total <= FULL_CONTEXT_LIMIT else min(top_k, total)
        results = collection.query(query_texts=[question], n_results=n_results)
    except Exception:
        # The collection may have been rebuilt by ingest.py while the server
        # was running; drop the cached handle so the next request reconnects.
        _collection = None
        raise

    chunks = []
    for doc, meta in zip(results["documents"][0], results["metadatas"][0]):
        chunks.append({"text": doc, "title": meta["title"], "section": meta["section"]})
    return chunks


def answer_question(question: str, profile_name: str, profile_role: str, profile_email: str) -> dict:
    """Full RAG turn: retrieve context, then generate a grounded answer."""
    chunks = retrieve(question)
    context = "\n\n".join(f"[{c['title']}] {c['text']}" for c in chunks)

    system_prompt = SYSTEM_PROMPT_TEMPLATE.format(
        name=profile_name,
        role=profile_role,
        email=profile_email,
        context=context,
        today=date.today().strftime("%B %d, %Y"),
    )

    params = {
        "model": GROQ_MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": question},
        ],
        "max_completion_tokens": MAX_ANSWER_TOKENS,
        "temperature": 0.3,
    }
    if _is_reasoning_model(GROQ_MODEL):
        params["max_completion_tokens"] = MAX_REASONING_TOKENS
        params["include_reasoning"] = False

    response = _get_groq_client().chat.completions.create(**params)

    answer = response.choices[0].message.content or ""
    answer = _THINK_BLOCK.sub("", answer).strip() or FALLBACK_ANSWER
    sources = sorted({c["title"] for c in chunks})
    return {"answer": answer, "sources": sources}
