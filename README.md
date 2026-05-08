# RAG-INTRO

A Retrieval-Augmented Generation (RAG) system that answers questions about local news articles using a fully local LLM stack — no external API required.

## How it works

```
news_articles/*.txt
        │
        ▼
  [vector.py] — chunk → embed (mxbai-embed-large) → store in ChromaDB
        │
        ▼
  ChromaDB (persisted locally)
        │
        ▼
  [app.py]           — basic RAG: similarity search → answer with llama3.2
  [advanced_rag.py]  — advanced RAG: query expansion + multi-query → answer
```

## Stack

| Component       | Tool                        |
|-----------------|-----------------------------|
| LLM             | `llama3.2` via Ollama       |
| Embeddings      | `mxbai-embed-large` via Ollama |
| Vector store    | ChromaDB (local, persisted) |
| Orchestration   | LangChain                   |

## Project structure

```
RAG-INTRO/
├── news_articles/          # Source documents (.txt files)
├── chroma_persistent_storage/  # ChromaDB data (auto-created)
├── vector.py               # Step 1: index documents
├── app.py                  # Step 2a: basic RAG query
├── advanced_rag.py         # Step 2b: advanced RAG query
└── requirements.txt
```

## Prerequisites

- Python 3.11+
- [Ollama](https://ollama.com) installed and running locally
- Required Ollama models pulled:

```bash
ollama pull llama3.2
ollama pull mxbai-embed-large
```

## Setup

```bash
python -m venv venv
venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

## Usage

### 1. Index the documents

Run this first (or whenever you add new articles to `news_articles/`):

```bash
python vector.py
```

This chunks every `.txt` file (1200-char chunks, 200-char overlap), embeds them, and persists the vectors to `chroma_persistent_storage/`.

### 2a. Basic RAG — ask a question

```bash
python app.py
```

Retrieves the top-5 most relevant chunks and generates an answer grounded strictly in those sources.

### 2b. Advanced RAG — ask a question with query expansion

```bash
python advanced_rag.py
```

Applies two retrieval improvements before searching:
- **Query expansion** — rewrites your question with richer keywords
- **Multi-query** — generates 3 paraphrased variants, searches all of them, deduplicates results

This increases recall for questions where the exact wording doesn't match the document text.

## Adding documents

Drop any `.txt` file into `news_articles/`, then re-run `vector.py` to rebuild the index.
