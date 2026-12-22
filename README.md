# 🔬 Agentic AI Academic Researcher 2.0

An autonomous, multi-agent literature intelligence engine that scours preprint repositories (arXiv, Semantic Scholar), ingests academic research literature into a **Hybrid Retrieval Engine (TF-IDF + BM25 with Reciprocal Rank Fusion)**, and generates structured comparative analyses, empirical benchmarks, critical research gaps, and actionable future directions with direct read and download links.

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    User([User Research Query / Topic]) --> Interface{Interface}
    Interface -->|CLI| CLI[app.py]
    Interface -->|REST API| FastAPI[api.py]
    Interface -->|Web UI / SPA| WebUI[static/index.html]

    subgraph "Multi-Agent Orchestration (CrewAI)"
        Agent1["1. Literature Scout (arXiv + Semantic Scholar)"]
        Agent2["2. Document Ingestion & RAG Engineer"]
        Agent3["3. Systematic Reviewer & Comparative Analyst"]
        Agent4["4. Principal Research Strategist"]

        CLI --> Agent1
        FastAPI --> Agent1
        WebUI --> Agent1

        Agent1 -->|Paper Metadata & Direct Links| Agent2
        Agent2 -->|Indexed Session Knowledge Base| Agent3
        Agent3 -->|Comparative Matrix & Citations| Agent4
    end

    subgraph "Hybrid RAG Engine (rag/hybrid_rag.py)"
        Agent2 -->|Metadata & Abstracts| Embedder[Fast n-gram TF-IDF Vectorizer]
        Embedder -->|TF-IDF Weights| DenseVec[(In-Memory TF-IDF Index)]
        Agent2 -->|Sparse Tokenization| BM25[(BM25Okapi Lexical Index)]
        
        DenseVec & BM25 -->|RRF Fusion k=60| RRFEngine[Reciprocal Rank Fusion]
        RRFEngine -->|Grounded Context with Direct Paper Links| Agent3
    end

    Agent4 --> Report[Executive Research Dossier with Direct Paper Links]
```

---

## 🌟 Key Technical Innovations

### 1. Ultra-Lightweight Hybrid Search with Reciprocal Rank Fusion (RRF)
* **The Problem with Naive RAG & Heavy Embedders:** Standard embeddings (like PyTorch or heavy ONNX runtimes) consume 150MB–450MB of RAM, causing immediate Out-of-Memory (OOM) crashes on 512MB cloud environments like Render. Furthermore, academic papers are filled with specialized acronyms (*LoRA*, *DPO*, *Mamba*, *SSM*, *KV-Cache*) that pure dense vectors often blur into generic clusters.
* **The Solution:** Combine TF-IDF cosine and BM25 rankings with **Reciprocal Rank Fusion (RRF)**.
  $$RRF(d) = \sum_{m \in M} \frac{1}{k + r_m(d)}$$
  with $k=60$. The benchmark below compares the combined ranking with each component.

### 2. Cloud-Native Ingestion with Direct Paper Links
* Rather than downloading heavy 20MB binary PDF files over HTTP and running CPU-intensive parsers on constrained cloud servers, the ingestion engine extracts high-density academic abstracts, methodologies, and findings directly from arXiv and Semantic Scholar.
* Every analyzed paper preserves its verified open-access URL and PDF link in vector metadata. Section 6 of every generated report provides clickable `**[Paper Title](direct_pdf_url)**` links, allowing users to inspect, read, or download the original publications directly.

### 3. Tiered Model Specialization (High Speed + Deep Reasoning)
* **Agents 1 & 2 (Literature Scout & RAG Ingestion):** Powered by `openai/gpt-oss-20b` for rapid preprint filtering, metadata extraction, and vector indexing with minimal latency and high throughput.
* **Agents 3 & 4 (Systematic Reviewer & Principal Strategist):** Powered by `openai/gpt-oss-120b` with a 3,000 token output ceiling for rigorous multi-paper meta-analysis, empirical benchmark comparisons, and publication-grade executive dossier synthesis.
* **Zero Redundant Passes:** Agent 3 extracts the comparative matrix, benchmark figures, and citations from Hybrid RAG. Agent 4 directly synthesizes the executive dossier, unresolved research gaps, and future directions from Agent 3's context without redundant RAG calls, cutting execution latency significantly.

### 4. Isolated Vector Sessions (Zero Cross-Topic Contamination)
* Rather than a static, hardcoded vector database, each query dynamically provisions an isolated session (`session_<slug>_<timestamp>`). This eliminates cross-topic hallucination and vector pollution across research queries.

### 5. Pydantic Structured Data Contracts
* Type-safe schemas defined in [`schemas/research_models.py`](file:///D:/PV/agentic-ai-researcher/schemas/research_models.py) enforce structured handoffs between agents:
  * `PaperMetadata`: Metadata and direct PDF links.
  * `PaperComparisonItem`: Standardized dimensions (Methodology, Datasets, Results, Strengths, Limitations).
  * `StrategicInsights`: Unresolved research gaps and high-impact future directions.

### 6. Unified Full-Stack Architecture
* **CLI Runner (`app.py`):** Fast terminal execution with argument parsing and execution timing.
* **FastAPI Full-Stack Service (`api.py`):** Asynchronous background job worker with REST endpoints for health checks, job dispatch, polling, and report retrieval.
* **Modern Vanilla SPA Frontend (`static/`):** High-performance, zero-build Single Page Application built with Vanilla HTML5, modern CSS3 (Glassmorphism, Dark/Light modes), and ES6+ JavaScript. Requires **no React/Node compilation step**, loads in under 50ms, and features real-time agent execution steppers, live phase timers, client-side Blob Markdown export, and stored dossier management.

---

## 📊 Evaluation & Benchmark Suite

[The evaluation script](eval/evaluate_rag.py) indexes the 1,400 titles and abstracts in the [Cranfield collection](https://ir.dcs.gla.ac.uk/resources/test_collections/cran/) using the application's in-memory retriever. It scores all 225 queries against the collection's document judgments. Grades 1 through 4 count as relevant, including items of minimal interest. The script excludes grade -1. The query positions in the archive correspond to the judgment IDs.

| Ranking method | Relevant first result | At least one relevant result in top 3 | MRR@3 | Mean recall@3 |
| --- | ---: | ---: | ---: | ---: |
| TF-IDF cosine | 66/225 (29.3%) | 139/225 (61.8%) | 0.442 | 18.1% |
| BM25 | 70/225 (31.1%) | 146/225 (64.9%) | 0.467 | 17.7% |
| Hybrid RRF | 76/225 (33.8%) | 145/225 (64.4%) | 0.480 | 18.7% |

The hybrid method ranked a relevant document first on six more queries than BM25. BM25 returned at least one relevant document in the top three on one more query than hybrid. MRR@3 measures the reciprocal rank of the first relevant result, with zero for a miss. Mean recall@3 averages the fraction of each query's relevant documents retrieved in three results.

[Optimized run](eval/cranfield_results.json) and [baseline run](https://github.com/PranjalPV/agentic-ai-researcher/blob/2faf7bff147cdd9bfd34d02486badf0f99034ca6/eval/cranfield_results.json) used Windows, Python 3.11.0, NumPy 1.26.4 and rank-bm25 0.2.2. Each run used ten warm-up searches and three shuffled passes over the same 225 queries (675 timed searches).

| Local hybrid search | Median | p95 |
| --- | ---: | ---: |
| Original | 33.92 ms | 58.45 ms |
| Inverted indexes and vectorized scoring | 0.98 ms | 1.72 ms |

Median latency fell by 97.1% with identical ordered top-three results for all 225 queries. The index precomputes per-term BM25 contributions and normalized TF-IDF weights. Rare terms use sparse postings and frequent terms use NumPy arrays. This trades additional indexing work and memory for faster searches. Timings exclude ingestion, network calls, formatting and report generation.

Run `python eval/evaluate_rag.py --output results.json` to download the checksum-verified archive and save a new run. For offline use, pass `--archive /path/to/cran.tar.gz`. Only NumPy and rank-bm25 are needed for this benchmark.

---

## 🚀 Quickstart & Setup

### 1. Clone & Set Up Virtual Environment
```bash
git clone https://github.com/PranjalPV/agentic-ai-researcher.git
cd agentic-ai-researcher
python -m venv venv
# Windows:
venv\Scripts\activate
# Linux/macOS:
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure Environment Variables
Create a `.env` file in the root directory:
```ini
GROQ_API_KEY=your_groq_api_key_here
# Optional fallback:
# OPENAI_API_KEY=your_openai_api_key_here
```

### 3. Launch Full-Stack Web Application
```bash
uvicorn api:app --reload --port 8000
```
Open your browser at:
* **Interactive Web Studio:** `http://localhost:8000/`
* **Swagger OpenAPI Docs:** `http://localhost:8000/docs`

### 4. Run via CLI
```bash
python app.py --query "Direct Preference Optimization vs RLHF in LLMs"
```

### 5. Run Evaluation Benchmarks
```bash
python eval/evaluate_rag.py
```

---

## ☁️ Deployment on Render

This project is pre-configured with [`render.yaml`](render.yaml) and [`Procfile`](Procfile) for deployment on Render as a **Web Service**:

1. **Push to GitHub:** Push this repository to your GitHub account.
2. **Create New Web Service on Render:**
   - Log into [Render Dashboard](https://dashboard.render.com/).
   - Click **New +** $\rightarrow$ **Web Service**.
   - Connect your GitHub repository `agentic-ai-researcher`.
3. **Configure Service Settings:**
   - **Environment:** `Python`
   - **Region:** `Oregon` (or closest to you)
   - **Branch:** `main`
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `uvicorn api:app --host 0.0.0.0 --port $PORT`
4. **Environment Variables:**
   - Add `GROQ_API_KEY` = your Groq API Key (`gsk_...`).
   - Add `GROQ_FAST_MODEL` = `groq/openai/gpt-oss-20b` (for high-speed literature scouting & indexing).
   - Add `GROQ_PRIMARY_MODEL` = `groq/openai/gpt-oss-120b` (for deep meta-review & strategic synthesis).
   - Add `PYTHON_VERSION` = `3.11.0`
5. **Deploy:** Click **Deploy Web Service**. Render builds and hosts both your interactive Web UI and FastAPI endpoints on a single public URL (`https://your-service.onrender.com`).

---

## 📁 Repository Structure

```
agentic-ai-researcher/
├── agents/
│   └── agents.py              # 4 specialized CrewAI agents with anti-hallucination backstories
├── config/
│   └── llm.py                 # Enterprise LLM factory (Groq OpenAI GPT-OSS 120B / 20B / Qwen fallback)
├── eval/
│   └── evaluate_rag.py        # RAG benchmarking suite (Hit Rate, MRR, Latency)
├── rag/
│   ├── hybrid_rag.py          # Inverted TF-IDF and BM25 indexes with RRF fusion
│   └── rag_tool.py            # CrewAI tool wrapper with session management
├── schemas/
│   ├── __init__.py
│   └── research_models.py     # Pydantic v2 data models for inter-agent communication
├── static/
│   ├── index.html             # Responsive Single Page Application frontend
│   ├── style.css              # Modern UI styling & typography
│   └── app.js                 # Asynchronous job polling & client-side export
├── tasks/
│   └── tasks.py               # Explicit task context pipelines and rubrics
├── tools/
│   ├── arxiv_tool.py          # arXiv API integration with sanitized queries
│   ├── Semantic_Scholar_tool.py# Semantic Scholar API with exponential backoff
│   ├── pdf_ingestion_tool.py  # Binary PDF streaming with magic-byte validation
│   └── rag_ingestion_tool.py  # Layout-aware vector store indexer
├── app.py                     # CLI entrypoint with execution metrics
├── api.py                     # Unified FastAPI backend & static web server
├── crew.py                    # Crew orchestration and report persistence
├── Procfile                   # Process entrypoint for Render
├── render.yaml                # Render Blueprint deployment definition
├── requirements.txt           # Production dependencies
└── README.md                  # System documentation
```
