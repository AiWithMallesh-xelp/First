#!/usr/bin/env python3
"""RAG pipeline using only free/open models."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer


EMBEDDING_MODELS: Dict[str, str] = {
    "bge-small": "BAAI/bge-small-en-v1.5",
    "all-minilm-l6-v2": "sentence-transformers/all-MiniLM-L6-v2",
    "e5-small-v2": "intfloat/e5-small-v2",
}

GENERATION_MODELS: Dict[str, str] = {
    "flan-t5-base": "google/flan-t5-base",
    "tinyllama-chat": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    "phi-2": "microsoft/phi-2",
}


def list_text_files(docs_dir: Path) -> List[Path]:
    return [p for p in docs_dir.rglob("*") if p.suffix.lower() in {".txt", ".md"}]


def load_documents(docs_dir: Path) -> List[Tuple[str, str]]:
    docs: List[Tuple[str, str]] = []
    for path in list_text_files(docs_dir):
        text = path.read_text(encoding="utf-8", errors="ignore")
        docs.append((str(path), text))
    return docs


def chunk_text(text: str, chunk_size: int = 700, overlap: int = 120) -> List[str]:
    chunks: List[str] = []
    start = 0
    length = len(text)
    while start < length:
        end = min(start + chunk_size, length)
        chunks.append(text[start:end])
        if end == length:
            break
        start = max(end - overlap, 0)
    return [c.strip() for c in chunks if c.strip()]


def build_chunks(documents: List[Tuple[str, str]], chunk_size: int, overlap: int) -> List[dict]:
    records: List[dict] = []
    for source, content in documents:
        for i, chunk in enumerate(chunk_text(content, chunk_size, overlap)):
            records.append({"source": source, "chunk_id": i, "text": chunk})
    return records


def embed_texts(model_name: str, texts: List[str]) -> np.ndarray:
    model = SentenceTransformer(model_name)
    embeddings = model.encode(texts, normalize_embeddings=True, show_progress_bar=True)
    return np.array(embeddings, dtype="float32")


def save_index(index_dir: Path, vectors: np.ndarray, records: List[dict], metadata: dict) -> None:
    index_dir.mkdir(parents=True, exist_ok=True)
    dim = vectors.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(vectors)

    faiss.write_index(index, str(index_dir / "chunks.faiss"))
    (index_dir / "chunks.json").write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    (index_dir / "meta.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")


def load_index(index_dir: Path):
    index = faiss.read_index(str(index_dir / "chunks.faiss"))
    records = json.loads((index_dir / "chunks.json").read_text(encoding="utf-8"))
    metadata = json.loads((index_dir / "meta.json").read_text(encoding="utf-8"))
    return index, records, metadata


def retrieve(
    index, records: List[dict], embed_model_name: str, question: str, top_k: int
) -> List[dict]:
    question_vector = embed_texts(embed_model_name, [question])
    scores, ids = index.search(question_vector, top_k)
    results = []
    for score, idx in zip(scores[0], ids[0]):
        if idx < 0:
            continue
        item = dict(records[idx])
        item["score"] = float(score)
        results.append(item)
    return results


def build_prompt(question: str, retrieved_chunks: List[dict]) -> str:
    context = "\n\n".join(
        [f"[Source: {c['source']} | chunk {c['chunk_id']}]\n{c['text']}" for c in retrieved_chunks]
    )
    return (
        "You are a helpful assistant. Answer using ONLY the provided context. "
        "If the answer is not in context, say you don't know.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {question}\n\n"
        "Answer:"
    )


def generate_answer(model_name: str, prompt: str, max_new_tokens: int = 220) -> str:
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    if "t5" in model_name.lower():
        model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True)
        outputs = model.generate(**inputs, max_new_tokens=max_new_tokens)
        return tokenizer.decode(outputs[0], skip_special_tokens=True)

    model = AutoModelForCausalLM.from_pretrained(model_name)
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True)
    outputs = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=True, temperature=0.2)
    new_tokens = outputs[0][inputs["input_ids"].shape[-1] :]
    return tokenizer.decode(new_tokens, skip_special_tokens=True)


def cmd_ingest(args: argparse.Namespace) -> None:
    embed_model = EMBEDDING_MODELS[args.embedding_model]
    docs = load_documents(Path(args.docs_dir))
    if not docs:
        raise ValueError(f"No .txt/.md files found under: {args.docs_dir}")

    records = build_chunks(docs, args.chunk_size, args.overlap)
    vectors = embed_texts(embed_model, [r["text"] for r in records])

    metadata = {
        "embedding_model_alias": args.embedding_model,
        "embedding_model": embed_model,
        "chunk_size": args.chunk_size,
        "overlap": args.overlap,
        "num_chunks": len(records),
    }
    save_index(Path(args.index_dir), vectors, records, metadata)

    print(f"Indexed {len(records)} chunks with {embed_model} -> {args.index_dir}")


def cmd_query(args: argparse.Namespace) -> None:
    index, records, metadata = load_index(Path(args.index_dir))
    embed_model = metadata["embedding_model"]
    gen_model = GENERATION_MODELS[args.generator_model]

    retrieved = retrieve(index, records, embed_model, args.question, args.top_k)
    prompt = build_prompt(args.question, retrieved)
    answer = generate_answer(gen_model, prompt, args.max_new_tokens)

    print("\n=== Retrieved Context ===")
    for r in retrieved:
        print(f"- score={r['score']:.4f} source={r['source']} chunk={r['chunk_id']}")

    print("\n=== Answer ===")
    print(answer)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="RAG with free/open models")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ingest = sub.add_parser("ingest", help="Build FAISS index from local docs")
    p_ingest.add_argument("--docs-dir", required=True, help="Directory containing .txt/.md files")
    p_ingest.add_argument("--index-dir", required=True, help="Output directory for index artifacts")
    p_ingest.add_argument("--embedding-model", choices=EMBEDDING_MODELS.keys(), default="bge-small")
    p_ingest.add_argument("--chunk-size", type=int, default=700)
    p_ingest.add_argument("--overlap", type=int, default=120)
    p_ingest.set_defaults(func=cmd_ingest)

    p_query = sub.add_parser("query", help="Query indexed docs")
    p_query.add_argument("--index-dir", required=True)
    p_query.add_argument("--question", required=True)
    p_query.add_argument("--generator-model", choices=GENERATION_MODELS.keys(), default="flan-t5-base")
    p_query.add_argument("--top-k", type=int, default=4)
    p_query.add_argument("--max-new-tokens", type=int, default=220)
    p_query.set_defaults(func=cmd_query)

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
