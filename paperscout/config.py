"""Settings. Every value can be changed in .env or in the host's environment."""

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

# LangSmith only logs warnings if tracing is on without a key, so turn it off instead.
if not os.getenv("LANGSMITH_API_KEY"):
    os.environ["LANGSMITH_TRACING"] = "false"


def _int(name: str, default: int) -> int:
    return int(os.getenv(name) or default)


GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
# Planning is easy, so it runs on a smaller model. That also spreads load over two rate limits.
PLAN_MODEL = os.getenv("PLAN_MODEL") or "openai/gpt-oss-20b"
WRITE_MODEL = os.getenv("WRITE_MODEL") or "openai/gpt-oss-120b"
JUDGE_MODEL = os.getenv("JUDGE_MODEL") or "qwen/qwen3.8-27b"  # a different family from the writer, so it does not favour its own style
# Compare each sentence with its sources. The first is not the model that wrote them, so it does not share its mistakes.
# Groq's free plan gives it only 1,000 output tokens a minute, so the second steps in when it is busy.
CHECK_MODEL = os.getenv("CHECK_MODEL") or "qwen/qwen3.8-27b"
CHECK_BACKUP = os.getenv("CHECK_BACKUP") or WRITE_MODEL
CHECK_BATCH = 8  # sentences per call, to stay under that limit
# Answers when every Groq model for a step is over its limit. Leave the key out to stay on Groq alone.
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL") or "gemini-3.5-flash-lite"
SAFETY_MODEL = os.getenv("SAFETY_MODEL") or "openai/gpt-oss-safeguard-20b"

MAX_NAMED = 5  # papers the question names that get their own searches
MAX_KNOWN = 3  # papers the planning model knows that answer the question without being named
MAX_SEARCHES = 8  # Hugging Face allows 50 in five minutes
MIN_PAPERS = 3  # widen the search once below this
PAPERS_TO_SCORE = _int("PAPERS_TO_SCORE", 16)
SEARCH_SECONDS = 6  # a source slower than this is skipped
PAPERS_SHOWN = 12
PAPERS_PRESELECTED = 5
MAX_PAPERS = 8
CHUNK_SIZE = 600  # characters. Smaller chunks were found more often than 900 in evals/run_retrieval.py
CHUNKS_PER_PAPER = _int("CHUNKS_PER_PAPER", 1000)  # how many get a vector. The default means all of them
CHUNKS_TO_RERANK = _int("CHUNKS_TO_RERANK", 20)
EVIDENCE_SIZE = _int("EVIDENCE_SIZE", 10)

CACHE_SECONDS = _int("CACHE_SECONDS", 6 * 3600)  # 0 turns caching off

# Cross-encoder scores. Above 0 a passage is probably relevant to a question.
RELEVANT = 0.0
RELEVANT_IF_NAMED = -3.0  # lower, because an original paper may not use the question's words. Unrelated text is near -10
SUPPORTED = -0.5

MODEL_THREADS = _int("MODEL_THREADS", min(4, os.cpu_count() or 1))
# Protects the Groq quota when the app is public.
MAX_RUNS_PER_HOUR = _int("MAX_RUNS_PER_HOUR", 20)
MAX_RUNS_PER_VISITOR = _int("MAX_RUNS_PER_VISITOR", 6)
MAX_PARALLEL_RUNS = _int("MAX_PARALLEL_RUNS", 2)  # more at once could run a small server out of memory
