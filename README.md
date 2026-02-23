# Free-Model RAG Starter

This repository provides a **Retrieval-Augmented Generation (RAG)** pipeline that uses only **free/open models** from Hugging Face.

## What this gives you

- Document loading from `.txt` and `.md`
- Chunking with overlap
- Embeddings with free models
- FAISS vector index
- Retrieval + prompt augmentation
- Answer generation with free instruction models
- Simple CLI for ingest + query

## Free model options included

### Embedding models (free/open)
- `BAAI/bge-small-en-v1.5` (default)
- `sentence-transformers/all-MiniLM-L6-v2`
- `intfloat/e5-small-v2`

### Generation models (free/open)
- `google/flan-t5-base` (default, fast)
- `TinyLlama/TinyLlama-1.1B-Chat-v1.0`
- `microsoft/phi-2`

> All models are free/open to use, but still subject to each model license on Hugging Face.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

### 1) Ingest documents

```bash
python rag_free_models.py ingest \
  --docs-dir ./docs \
  --index-dir ./rag_index \
  --embedding-model bge-small
```

### 2) Ask questions

```bash
python rag_free_models.py query \
  --index-dir ./rag_index \
  --question "What is the refund policy?" \
  --generator-model flan-t5-base \
  --top-k 4
```

## CLI reference

```bash
python rag_free_models.py --help
```

## Notes

- First run downloads models from Hugging Face.
- For low-RAM machines, use:
  - embedding: `all-minilm-l6-v2`
  - generation: `flan-t5-base`
