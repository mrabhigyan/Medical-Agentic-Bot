# MedGuide AI (`Medical-Agentic-Bot`)

A stateful, citation-grounded medical education and triage RAG assistant built with **FastAPI**, **LangGraph**, **Gemini** (`gemini-embedding-001` + `gemini-3.8-flash`), **Pinecone Serverless**, and **Tavily** web fallback.

> **Educational Use Disclaimer:** MedGuide AI is built strictly for medical education and source exploration. It is not a licensed clinician, does not diagnose conditions, and does not prescribe medications or dosages.

---

## Why I Built This

General-purpose LLMs often answer health questions without verifiable page citations or blur historical reference material with current clinical guidelines. At the same time, grounding exclusively in a fixed local reference book introduces a strict **coverage and temporal boundary**:

- **Local Corpus:** *The Gale Encyclopedia of Medicine, 2nd Edition (2002), Volume 1 (Entries A–B, 637 pages)* — indexed into **3,097 overlapping chunks** in Pinecone (`768`-dim cosine).
- **Routing Challenge:** In-scope A–B queries (*Asthma*, *Acne*, *Appendicitis*, *Botulism*) can be answered with exact `[PDF p.N]` citations, whereas out-of-scope topics or time-sensitive clinical guideline questions require falling back to live web search while clearly distinguishing historical reference prose from current guidance.

---

## Architecture

```mermaid
flowchart LR
    U["User Query + Optional Image/Audio"] --> API["FastAPI (/api/chat)"]
    API --> RW["History-Aware Query Rewriter"]
    RW --> RET["Pinecone Retrieval (768-d cosine, per-page dedup)"]
    RET --> RT{"Route Gate"}
    RT -- "score >= 0.62 & no recency terms" --> ANS["Gemini Answer Synthesis"]
    RT -- "score < 0.62 or recency terms" --> WEB["Tavily Clinical Web Search"]
    WEB --> ANS
    ANS --> SRC["Citation-Verified Source Filter ([PDF p.N])"]
    SRC --> UI["MedGuide AI Web UI + SQLite Checkpointer"]
```

### Core Engineering Details

1. **Idempotent PDF Ingestion (`ingest.py`):**
   - Extracts per-page text with PyMuPDF (`fitz`), normalizes whitespace, and splits each page into sliding character windows (`size=1100`, `overlap=180`, filtering fragments `≤ 80` chars).
   - Computes deterministic SHA-256 vector IDs (`file:page:part:content`) for idempotent batch upserts (`50` chunks/batch) into Pinecone Serverless.
2. **Multi-Turn Retrieval & Per-Page Diversity (`app/agent.py`, `app/knowledge.py`):**
   - Uses `gemini-embedding-001` at `output_dimensionality=768`.
   - Rewrites multi-turn follow-ups (`rewrite_query`, `temperature=0.0`) into standalone medical search queries so pronouns/coreferences (*"What complications happen if it goes untreated?"*) resolve to the active clinical entity before embedding—while preserving explicit topic switches.
   - Fetches `top_k=10` candidates (`score ≥ 0.30`) and caps at `max 2 chunks/page` (`5` final chunks) so overlapping windows from a single dense page do not crowd out adjacent sections.
3. **Conditional Routing & Citation-Verified UI Attribution (`app/agent.py`, `app/main.py`):**
   - LangGraph `StateGraph` (`retrieve → route → [web | answer]`) persisted across turns via `SqliteSaver`.
   - Filters `response["sources"]` against `[PDF p.N]` tags actually emitted in the generated answer (`filter_cited_pdf_sources`), preventing uncited retrieved chunks from appearing in the UI `📚 Sources` panel.
4. **Multimodal Web Interface (`templates/index.html`, `static/app.js`, `static/style.css`):**
   - Responsive dark-mode chat interface supporting multi-turn threads, optional image inspection, browser voice recording (`/api/transcribe`), and optional Bearer token auth.

---

## Project Structure

```text
Medical-Agentic-Bot/
├── app/
│   ├── agent.py        # LangGraph state machine (rewrite, retrieve, route, web, answer)
│   ├── config.py       # Typed Pydantic settings loaded from .env
│   ├── knowledge.py    # Gemini 768-d embeddings & Pinecone serverless client
│   └── main.py         # FastAPI endpoints (/api/chat, /api/health, /api/transcribe)
├── data/
│   └── Medical_book.pdf
├── static/
│   ├── app.js          # Frontend chat state, source cards, image/audio handlers
│   └── style.css       # UI styling
├── templates/
│   └── index.html      # MedGuide AI single-page interface
├── eval/
│   └── evaluate_rag.py # Multi-turn coreference, topic-switch, & 16-query router benchmark
├── ingest.py           # PyMuPDF sliding-window chunker & Pinecone batch uploader
├── .env.example        # Environment variable template
└── requirements.txt    # Python dependencies
```

---

## Quickstart

### 1. Environment Setup

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and fill in your keys:

```bash
cp .env.example .env
```

### 2. Ingest the PDF Knowledge Base (First-Time Setup)

```bash
python ingest.py --pdf data/Medical_book.pdf
```

*(Creates the `medical-agent-demo` 768-dim cosine Pinecone index automatically if it does not already exist.)*

### 3. Run the Server

```bash
uvicorn app.main:app --reload --port 8000
```

Open `http://localhost:8000` in your browser.

### 4. Run the RAG Diagnostic & Regression Suite

```bash
python eval/evaluate_rag.py
```

Verifies multi-turn coreference recovery, mid-thread topic-switch preservation, and the 16-query A–B vs. C–Z cosine similarity distribution across the router boundary.

---

## Known Limitations & Next Iterations

- **Cosine Threshold Overlap on Out-of-Scope (C–Z) Queries:** Because `Medical_book.pdf` covers entries A–B only, out-of-scope C–Z queries without explicit recency keywords (e.g., *Type 2 diabetes* or *Migraine*) can match incidental A–B lab/drug entries (*Blood sugar tests*, *Antimigraine drugs*) with cosine similarity `0.64–0.72`—overlapping valid A–B queries (`0.71–0.81`) and bypassing the scalar `0.62` web-search gate. Replacing the static score cutoff with entry-title metadata indexing or a Corrective RAG (CRAG) sufficiency grader is the planned next step.
- **Contextual Chunk Headers:** Adding `[Entry Title | Section Heading]` prefixes during PDF ingestion will improve recall on continuation pages that do not repeat the primary condition name.
