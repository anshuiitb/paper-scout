"""The two small neural models that rank text. They run on the CPU from files in models/."""

from functools import lru_cache

import numpy as np
import onnxruntime as ort
from langsmith import traceable
from tokenizers import Tokenizer

from .config import MODEL_THREADS, ROOT

EMBEDDER = "all-MiniLM-L6-v2"  # text -> vector, fast
RERANKER = "ms-marco-MiniLM-L-6-v2"  # (question, passage) -> relevance score, slower but more accurate


@lru_cache
def _load(name: str, max_length: int):
    folder = ROOT / "models" / "Xenova" / name
    tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
    tokenizer.enable_truncation(max_length)
    tokenizer.enable_padding()
    options = ort.SessionOptions()
    options.intra_op_num_threads = MODEL_THREADS
    options.enable_cpu_mem_arena = False  # keeps memory low enough for small servers
    session = ort.InferenceSession(str(folder / "onnx" / "model_quantized.onnx"), options,
                                   providers=["CPUExecutionProvider"])
    return tokenizer, session


def _run(name: str, items: list, max_length: int, batch: int = 8):
    """Yield (positions, output, attention mask) per batch. Similar lengths go together to avoid padding."""
    tokenizer, session = _load(name, max_length)
    wanted = {i.name for i in session.get_inputs()}
    by_length = sorted(range(len(items)), key=lambda i: len("".join(items[i])))
    for start in range(0, len(items), batch):
        part = by_length[start:start + batch]
        encoded = tokenizer.encode_batch([items[i] for i in part])
        inputs = {
            "input_ids": np.array([e.ids for e in encoded], dtype=np.int64),
            "attention_mask": np.array([e.attention_mask for e in encoded], dtype=np.int64),
            "token_type_ids": np.array([e.type_ids for e in encoded], dtype=np.int64),
        }
        yield part, session.run(None, {k: v for k, v in inputs.items() if k in wanted})[0], inputs["attention_mask"]


def _shape(inputs: dict) -> dict:
    """Log how much was scored, not the full text, which other steps already record."""
    return {"count": len(next(iter(inputs.values())))}


@traceable(run_type="embedding", process_inputs=_shape, process_outputs=lambda out: {"count": 0 if out is None else len(out)})
def embed(texts: list[str]) -> np.ndarray:
    """One normalised vector per text, so a dot product is the cosine similarity."""
    out = np.zeros((len(texts), 384), dtype=np.float32)
    for part, hidden, mask in _run(EMBEDDER, texts, 256):
        weights = mask[..., None]
        pooled = (hidden * weights).sum(1) / weights.sum(1)
        out[part] = pooled / np.linalg.norm(pooled, axis=1, keepdims=True)
    return out


@traceable(process_inputs=_shape, process_outputs=lambda out: {"count": len(out or [])})
def rerank(pairs: list[tuple[str, str]]) -> list[float]:
    """Relevance of each passage to its question. Higher is better, and 0 is the borderline."""
    out = [0.0] * len(pairs)
    for part, logits, _ in _run(RERANKER, pairs, 320):
        for i, score in zip(part, logits[:, 0]):
            out[i] = float(score)
    return out
