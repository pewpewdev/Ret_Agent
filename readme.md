# KiRAG Book QA System

A fully dockerized Retrieval-Augmented Generation (RAG) pipeline for question answering over books, powered by [KiRAG](https://github.com/jyfang6/kirag) iterative retrieval and a HuggingFace-hosted LLM.

---

## Architecture

```
OpenWebUI  (localhost:3000)
    │
    ▼
Agent Orchestrator  (localhost:8002)
    │            │
    ▼            ▼
KiRAG        LLM Service
Retriever    (HuggingFace
(localhost:  Inference API)
8000)
```

| Service | Port | Description |
|---|---|---|
| `openwebui` | 3000 | Chat UI — talk to the system here |
| `agent` | 8002 | Orchestrator — wires retrieval + LLM together |
| `kirag` | 8000 | Dense retrieval over books using E5 + FAISS |
| `llm-service` | 8001 | Calls HuggingFace Inference API for answer generation |

---

## Project Structure

```
project/
│── docker-compose.yml
├── OpenwebUI (Repository Cloned)
│   └── Dockerfile
├── kirag/
│   ├── Dockerfile
│   ├── kirag_server.py         # FastAPI wrapper around KiRAG retriever
│   ├── requirements.txt
│   ├── retrieve.py             # KiRAG source
│   ├── retriever/              # KiRAG source
│   ├── knowledge_graph/        # KiRAG source
│   └── checkpoint/
│       ├── e5_retriever/
│       │   └── books/
│       │       ├── index.faiss         # built in Colab (see Setup)
│       │       └── index_meta.faiss    # built in Colab (see Setup)
│       └── kg_corpus/
│           └── books_kg_triples.pkl    # built in Colab (see Setup)
│
├── llm-service/
│   ├── Dockerfile
│   ├── llm_server.py
│   └── requirements.txt
│
├── agent/
│   ├── Dockerfile
│   ├── requirements.txt
│   ├── orchestration.py        # FastAPI orchestrator + OpenAI-compatible endpoint
│   └── tools/
│       ├── kirag_tool.py       # HTTP client for kirag service
│       └── llm_tool.py         # HTTP client for llm service
│
└── data_prep/ (optional)
    ├── app/
    │   └── ingest_pdf.py       # ingests PDFs into ChromaDB
    ├── data/                   # put your PDF books here
    ├── chroma_db/              # persisted ChromaDB store
    ├── export_corpus.py        # exports ChromaDB → books_corpus.json for KiRAG
    ├── Dockerfile
    └── docker-compose.yml
```

---

## Prerequisites

- Docker Desktop (Mac/Windows) or Docker Engine (Linux)
- A [HuggingFace account](https://huggingface.co) with an API token
- For `meta-llama` models: approved access at huggingface.co/meta-llama (optional — Mistral works without approval)

---

## Setup

### Step 1 — Clone and prepare

```bash
git clone <your-repo-url>
cd project
```

### Step 2 — Add your PDF books (optional if custom data need to be add )

```bash
cp your_books/*.pdf data_prep/data/
```

### Step 3 — Ingest PDFs into ChromaDB (optional)

```bash
cd data_prep
docker compose build
docker compose up
# wait for: "Ingestion Complete! Total Chunks in DB: XXXX"
cd ..
```

### Step 4 — Export corpus for KiRAG 

```bash
pip install chromadb
python data_prep/export_corpus.py
# produces: kirag/dataset/books_corpus.json
Follow Kirag repository https://github.com/jyfang6/kirag and download checkpoints and Data
```

### Step 5 — Build KG triples and FAISS index (Colab, one-time)

This step requires a GPU. Use the provided Colab notebook:

1. Open `kirag_kg_construction.ipynb` in [Google Colab](https://colab.research.google.com)
2. Set runtime to **T4 GPU**: Runtime → Change runtime type → T4
3. Run all cells — upload `books_corpus.json` when prompted, enter your HF token
4. Download the three output files at the end

Place the downloaded files at:

```
kirag/checkpoint/e5_retriever/books/index.faiss
kirag/checkpoint/e5_retriever/books/index_meta.faiss
kirag/dataset/books_kg/books_kg_triples.pkl
```

### Step 6 — Start the full system

```bash
docker compose up --build
```

Services start in dependency order. KiRAG takes the longest (~2 minutes) to load its models. Once all four services are healthy, open:

```
http://localhost:3000
```

Select the `kirag` model in OpenWebUI and start asking questions about your books.

---

## Usage

### Via OpenWebUI (recommended)

Open `http://localhost:3000`, select `kirag` from the model dropdown, and chat normally. Answers include source citations showing which book and passage was used.

### Via API directly

**Ask a question through the full pipeline:**

```bash
curl -X POST http://localhost:8002/chat \
  -H "Content-Type: application/json" \
  -d '{
    "question": "Who is the main character in Dracula?",
    "topk": 5,
    "max_tokens": 512
  }'
```

**Retrieve documents only (no LLM):**

```bash
curl -X POST http://localhost:8000/retrieve \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the One Ring?", "num_beams": 2}'
```

**Generate answer from your own context:**

```bash
curl -X POST http://localhost:8001/answer \
  -H "Content-Type: application/json" \
  -d '{
    "question": "Who wrote Pride and Prejudice?",
    "documents": [
      {"title": "Pride and Prejudice", "text": "It is a truth universally acknowledged...", "score": 0.97}
    ]
  }'
```

### Health checks

```bash
curl http://localhost:8000/health   # kirag
curl http://localhost:8001/health   # llm-service
curl http://localhost:8002/health   # agent
```

---

## Configuration

All runtime config is set directly in `docker-compose.yml` under each service's `environment` block.

| Variable | Default | Description |
|---|---|---|
| `HF_TOKEN` | — | HuggingFace API token (required, set in docker-compose.yml) |
| `HF_MODEL` | `mistralai/Mistral-7B-Instruct-v0.3` | Model used for answer generation |
| `MAX_TOKENS` | `512` | Max tokens in LLM response |
| `TOPK_DOCS` | `5` | Number of retrieved chunks passed to LLM |

**Recommended free-tier HuggingFace models:**

| Model | Notes |
|---|---|
| `mistralai/Mistral-7B-Instruct-v0.3` | Best balance, no approval needed |
| `HuggingFaceH4/zephyr-7b-beta` | Good instruction following |
| `microsoft/Phi-3-mini-4k-instruct` | Fastest, lightest |
| `meta-llama/Meta-Llama-3-8B-Instruct` | Best quality, requires HF access approval |

To change the model, edit the `HF_MODEL` value in `docker-compose.yml` under `llm-service`.

---

## GPU Deployment

To run KiRAG on a GPU, uncomment the `deploy` block in `docker-compose.yml`:

```yaml
kirag:
  deploy:
    resources:
      reservations:
        devices:
          - driver: nvidia
            count: all
            capabilities: [gpu]
```

Requires [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html).

---

## How It Works

### Data preparation (offline, one-time)

1. PDFs are loaded and split into 800-token chunks with 150-token overlap
2. Chunks are embedded with `BAAI/bge-small-en-v1.5` and stored in ChromaDB
3. Chunks are exported to `books_corpus.json` for KiRAG
4. KiRAG extracts knowledge triples `(subject, relation, object)` from each chunk using Llama on a GPU (Colab)
5. E5 embeddings are computed for the corpus and indexed in FAISS

### Query time (online, per question)

1. OpenWebUI sends the question to the agent's `/v1/chat/completions` endpoint
2. The agent calls KiRAG `/retrieve`, which runs dense E5 retrieval over FAISS
3. Top-k retrieved chunks are sent to the LLM service
4. The LLM service calls HuggingFace Inference API with the question + context
5. The grounded answer with source citations is returned to OpenWebUI

---

## Troubleshooting

**KiRAG container exits immediately**
Check that `checkpoint/e5_retriever/books/index.faiss` exists. KiRAG will crash on startup if the FAISS index is missing.

**`ModuleNotFoundError` in kirag container**
The kirag source files (`retrieve.py`, `retriever/`, `knowledge_graph/`) must be present inside `kirag/`. They are not installed as a package — they are copied directly.

**OpenWebUI shows no models**
Check that `OPENAI_API_BASE_URL=http://agent:8002/v1` is set in the openwebui environment. All four containers must be on the same `rag-network`.

**HuggingFace 401 error in llm-service**
Your `HF_TOKEN` in `docker-compose.yml` is missing or invalid. Get a token at `https://huggingface.co/settings/tokens`.

**HuggingFace 403 error for Llama models**
You need to request access at `https://huggingface.co/meta-llama`. Use Mistral instead for immediate access.

**Agent returns 502**
One of the upstream services (kirag or llm-service) is not healthy yet. Wait for all healthchecks to pass — kirag can take up to 2 minutes to load.

---

## Development

To rebuild a single service after code changes:

```bash
docker compose build kirag
docker compose up -d kirag
```

To view logs for a specific service:

```bash
docker compose logs -f kirag
docker compose logs -f llm-service
docker compose logs -f agent
```

To stop everything:

```bash
docker compose down
```

To stop and remove all data volumes:

```bash
docker compose down -v
```
