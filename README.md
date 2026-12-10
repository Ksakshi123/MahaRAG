# Evidence Verification Agent (Critic Agent) Prototype

A modular research prototype for evaluating retrieved evidence before answer generation in a multilingual Indian government-schemes RAG system.

## Architecture

```text
User query
  -> lightweight query understanding
  -> retrieval
       local demo mode: dense (BGE-M3 + FAISS) + BM25 -> RRF
       real-data mode: per-language BM25 chunk indexes -> optional Neon hydration
  -> evidence normalization
  -> Evidence Verification Agent / Critic
       ACCEPT -> grounded answer
       REPAIR -> targeted re-retrieval (max 2 attempts)
       REJECT -> abstain
```

The Critic evaluates relevance, completeness, groundedness, source reliability, and consistency using criterion-level assessments rather than a single confidence score.

## Implemented components

- `data/schemes.json` and `data/passages.json`: 9 schemes and 61 demonstration passages across agriculture and education, including English passages plus clearly labelled Hindi/Marathi demonstration translations.
- `src/knowledge_base/`: passage loader, metadata store, dense index, lexical index, external multilingual BM25 loader, Neon chunk hydration, and index builder.
- `src/retrieval/`: dense retriever, BM25 retriever, multilingual external BM25 retriever, RRF fusion, and evidence normalization.
- `src/agents/`: query understanding, evidence critic, query repair, answer generation, and Groq client.
- `src/schemas/`: Pydantic models for passages, queries, retrieval, evidence, and Critic output.
- `src/pipeline/`: orchestrator for the bounded retrieval -> critique -> repair loop and a factory that selects local-demo vs real-data retrieval.
- `app.py`: Streamlit demonstration interface.
- `cli.py`: terminal interface for scenario testing.
- `tests/`: retrieval, fusion, critic, pipeline, and abstention tests.

## Setup

1. Create a virtual environment:

```bash
python -m venv .venv
.venv\Scripts\activate
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Configure Groq for live Critic/repair calls:

```bash
copy .env.example .env
```

Then set `GROQ_API_KEY` in `.env`. Without a key, the deterministic rule-based Critic fallback is used for local testing.

4. Optional real-data mode: place the per-language BM25 pickles in `bm25_index/` (`bm25_en.pkl`, `bm25_hi.pkl`, `bm25_mr.pkl`). When `EXTERNAL_BM25_MODE=auto` and those files exist, `cli.py` and `app.py` retrieve real scheme chunks through the multilingual BM25 indexes instead of the small local FAISS/BM25 demonstration indexes.

To hydrate chunk metadata from Neon/Postgres, set a read-only connection string and table mapping in `.env`:

```bash
DATABASE_URL=postgresql://user:password@host/dbname?sslmode=require
CHUNK_TABLE=chunks
CHUNK_ID_COLUMN=chunk_id
```

The database is only queried with `SELECT`; the code does not write to it. If `DATABASE_URL` is empty, chunks fall back to the metadata embedded in the BM25 pickles.

5. Build local demo indexes:

```bash
python -c "from src.knowledge_base.index_builder import build_indexes; build_indexes()"
```

The first run downloads `BAAI/bge-m3` from Hugging Face (roughly 2 GB). BGE-M3 is multilingual but substantially larger than `all-MiniLM-L6-v2`; set `EMBEDDING_MODEL` in `.env` if you need a lighter model, then rebuild indexes. Rebuild indexes whenever `data/passages.json` or `EMBEDDING_MODEL` changes.

## Run

Terminal scenarios:

```bash
python cli.py --scenario complete
python cli.py --scenario incomplete
python cli.py --scenario irrelevant
python cli.py --scenario conflict
python cli.py --scenario cross_lingual
python cli.py --scenario kusum
python cli.py --scenario pm_shri
python cli.py --scenario poshan
python cli.py --scenario marathi
```

Structured JSON output:

```bash
python cli.py --scenario complete --json
```

Streamlit UI:

```bash
streamlit run app.py
```

Tests:

```bash
python -m pytest -q
```

## Demonstration scenarios

- Complete evidence: PM-KISAN eligibility and assistance can be accepted and answered.
- Incomplete evidence: PMFBY application-process coverage can trigger repair and re-retrieval.
- Irrelevant evidence: unrelated queries should not produce unsupported answers.
- Conflicting evidence: KCC limit passages intentionally demonstrate unresolved conflict handling.
- Cross-lingual: Hindi/Marathi queries can retrieve English and translated demonstration passages where BGE-M3/BM25 provide support.
- New domains: PM-KUSUM, Soil Health Card, e-NAM, PM SHRI, NIPUN Bharat, and PM POSHAN are included alongside the original agriculture schemes.

## Important limitations

- The knowledge base is intentionally small and demonstration-focused, not a production corpus.
- `BAAI/bge-m3` is used for multilingual dense retrieval, but it is a large model and the first download/index build is resource-intensive.
- Hindi and Marathi passages are demonstration translations of official English sources unless marked otherwise; they are not official government translations.
- BM25 preprocessing is currently Unicode word tokenization. It complements BGE-M3 but is not a full language-aware Hindi/Marathi tokenizer.
- Query understanding is rule-based and intentionally lightweight.
- Query repair is deterministic and targeted rather than a sophisticated planner.
- Answer generation is template/evidence-citation based rather than a free-form LLM answer.
- The Critic can use Groq when `GROQ_API_KEY` is configured; otherwise it falls back to deterministic checks for offline development.
- Some passages are explicitly marked as synthetic test cases and should not be treated as official government information.
- Real-data mode currently uses the per-language BM25 pickles for retrieval and treats the local FAISS index as out of scope so local demo passage IDs are not mixed with database chunk IDs. A real-data dense index would be needed to restore hybrid retrieval over the Neon corpus.
- Neon hydration is read-only and depends on `CHUNK_TABLE`/`CHUNK_ID_COLUMN` matching the database schema. Without `DATABASE_URL`, evidence falls back to pickle metadata, which may lack official source URLs and dates.
- External BM25 tokenization uses Unicode-aware `regex` word tokens so Devanagari combining marks stay inside words, but it is still not a full Hindi/Marathi linguistic tokenizer.
- Real scheme data is state-specific in places; the Critic may accept a state implementation document unless the query or evidence makes the state constraint material.
