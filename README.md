<p align="center">
  <a href="README.md">English</a> | <a href="README.ko.md">한국어</a>
</p>

<h1 align="center">Maritime GraphRAG</h1>

<p align="center">A Neo4j knowledge-graph RAG system for maritime vessels, operators, ports, regulations, and casualties, combining a multi-hop retrieval benchmark (vector 0.70 to ensemble 0.90) with causal graph analytics over 139 KMST adjudications.</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/Neo4j-Knowledge_Graph-008CC1?logo=neo4j&logoColor=white" alt="Neo4j">
  <img src="https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi&logoColor=white" alt="FastAPI">
  <img src="https://img.shields.io/badge/React-Frontend-61DAFB?logo=react&logoColor=black" alt="React">
  <img src="https://img.shields.io/badge/Benchmark-0.70%E2%86%920.90-green.svg" alt="Benchmark">
  <a href="https://github.com/chaeminyoon/Maritime-GraphRAG/actions/workflows/ci.yml"><img src="https://github.com/chaeminyoon/Maritime-GraphRAG/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License: MIT"></a>
</p>

Maritime queries are inherently relational: *"Which operators call container ships at Busan?"* requires joining `operator -> vessel -> port`, and *"Which environmental rule applies to the vessel involved in the Ulsan incident?"* chains `incident -> vessel -> type -> regulation`. Vector search retrieves isolated entity mentions but fails to join across documents.

This project separates two workflows: **Part 1** measures four retrieval architectures against a controlled synthetic maritime graph with known ground truth, and **Part 2** applies the winning parallel ensemble + LLM judge architecture to a real corpus of **139 Korea Maritime Safety Tribunal (KMST) casualty adjudications** served through FastAPI and React.

---

## Part 1: Multi-Hop Retrieval Benchmark (Synthetic Maritime World)

Real maritime news lacks complete ground-truth relation tables, so Part 1 builds a deterministic synthetic corpus (`6` operators, `14` vessels, `6` ports, `4` regulations, `6` incidents) rendered into `42` news articles and `20` multi-hop QA pairs whose answers do not appear in any single article. A no-retrieval control confirms GPT-4o cannot answer from parametric memory.

### Synthetic Graph Schema

```text
Document layer   (Article)-[:HAS_CHUNK]->(Content {embedding})
                 (Article)-[:PUBLISHED_BY]->(Media)   (Article)-[:BELONGS_TO]->(Category)
                 (Article)-[:MENTIONS]->(entity)
Knowledge layer  (Company)-[:OPERATES]->(Vessel {type})
                 (Vessel)-[:CALLS_AT]->(Port)
                 (Regulation)-[:APPLIES_TO]->(Vessel)
                 (Vessel)-[:INVOLVED_IN]->(Incident)-[:OCCURRED_AT]->(Port)
```

Ground-truth entity tables (`data/corpus/entities.json`) isolate retrieval quality from extraction noise; for raw documents, `ingest/extract_entities.py` populates the same schema using an LLM extractor.

### Retrieval Comparison (GPT-4o, temp 0)

Score equals gold entities present in the generated answer. Reproduce with `python evaluation/retrieval_benchmark.py`:

| Retrieval | Entity recall | Strict acc | 1-hop (n=11) | 2-hop (n=8) | 3-hop (n=1) |
|---|---:|---:|---:|---:|---:|
| No retrieval (control) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| Vector (top-5 chunks) | 0.73 | 0.70 | 0.91 | 0.38 | 1.00 |
| Graph expansion (VectorCypher) | 0.82 | 0.75 | 0.91 | 0.50 | 1.00 |
| Text2Cypher (direct graph query) | 0.85 | 0.85 | 1.00 | 0.75 | 0.00 |
| LLM router (upfront selection) | 0.45 | 0.45 | 0.64 | 0.12 | 1.00 |
| **Ensemble (run all + judge)** | **0.92** | **0.90** | **1.00** | **0.75** | **1.00** |

![Retrieval benchmark](docs/analysis/retrieval_benchmark.png)

**Key takeaways:**

- **Vector search degrades on multi-hop joins**: Strict accuracy drops from `0.91` (1-hop) to `0.38` (2-hop) because the joined answer spans multiple chunks.
- **Graph expansion partially recovers context (`0.50` on 2-hop)**: Appending structured facts (`X -OPERATES- Y`) from mentioned entities lets the LLM complete simpler joins in-context.
- **Direct Text2Cypher is strongest among single retrievers (`0.85`)**: Database-level joins resolve 1-hop (`1.00`) and 2-hop (`0.75`) queries cleanly, but complex chains remain brittle (the 3-hop query generated syntactically valid Cypher that returned empty rows).
- **Upfront routing hurts accuracy (`0.45`)**: Predicting the best retriever before inspecting retrieved context misrouted 11/20 queries to empty results, forcing *"insufficient evidence"* refusals.
- **Post-retrieval selection fixes blind spots (`0.90`)**: Running all three retrievers in parallel and letting an LLM judge score evidential support eliminated single-retriever empty results (judge picked Text2Cypher `13x`, graph `6x`, vector `1x`).

**Scale and latency trade-off**: Because the benchmark is small (`20` queries, `3-hop n=1`), the ensemble improves strict accuracy over Text2Cypher by 1 query (`18/20` vs `17/20`) while increasing average latency (`3.7s` vs `1.2–1.9s`) and LLM/retriever calls. For latency-sensitive production workloads, confidence-gated fallback (invoking the parallel ensemble only when fast Text2Cypher returns empty or low-confidence results) offers a direct optimization.

*Implementation notes*: Grounding Text2Cypher answers required returning subject identifiers alongside values (`RETURN v.name, v.type`), and the curated schema prompt in `app.py` proved more reliable than Neo4j's auto-extracted schema string.

---

## Part 2: Real-Data Causal Graph & Web App (139 KMST Adjudications)

Part 2 applies the validated ensemble pipeline to real public-sector records: **139 marine casualty adjudication reports (2025–2026)** from the Korea Maritime Safety Tribunal (KMST, KOGL public domain). Reports were parsed (`PDF`/`HWP`/`HWPX`), normalized onto a fixed cause taxonomy via LLM extraction, and loaded into Neo4j:

```text
(Accident {type, night, weather})-[:INVOLVES]->(AVessel {type, tonnage})
(Accident)-[:HAS_CAUSE]->(Cause)-[:OF_TYPE]->(CauseCategory)
(Cause)-[:LEADS_TO]->(Cause)          # adjudicated causal chain
(Accident)-[:IMPOSED]->(Sanction)     (Accident)-[:CITES]->(Law)
```

### Cross-Document Causal Insights

Each individual report documents a single incident; querying across the graph surfaces systemic patterns:

| Cross-document question | Graph finding (139 cases) |
|---|---|
| Most frequent causal chain | **"Work-safety-rule violation -> inadequate safety-management system" (22 cases)**: individual errors are repeatedly adjudicated as organizational failures. |
| Dominant collision factor | **Lookout negligence** (44 findings across 35 collisions): evenly split day vs. night (`24` vs `24`), whereas ship-handling and weather factors cluster at night. |
| Fishing vessels vs. merchant ships | Fishing-vessel casualties account for most lookout negligence (`38` vs `14`) and maintenance neglect (`13` vs `2`). |
| Heaviest average sanctions | **Cargo-securing failures** draw `6.6` months average license suspension vs. `1.8` months for lookout negligence. |

![Accident insights](docs/analysis/accident_insights.png)

The structured extraction output (`data/kmst/accidents_graph.json`) is committed so the causal graph and insights script reproduce without re-scraping or calling OpenAI.

### Interactive Q&A Application

The FastAPI + React web app serves the real **139-case KMST accident graph**: every query runs vector search, graph expansion, and Text2Cypher in parallel, scores context support with an LLM judge, and returns the winning answer alongside its interactive `d3-force` evidence subgraph.

![Best-of retriever ensemble](docs/images/ensemble-architecture.svg)

![Aggregate query with evidence graph](docs/images/result_screen.png)

| Landing | Single-accident question (chunks -> accident -> causes) |
|---|---|
| ![Search screen](docs/images/search_screen.png) | ![Accident result](docs/images/result_accident.png) |

---

## Quick Start

Start Neo4j and configure Python first:

```bash
docker run -d --name maritime-neo4j -p 7474:7474 -p 7687:7687 \
  -e NEO4J_AUTH=neo4j/maritime123 neo4j:5

pip install -r requirements.txt
cp .env.example .env   # set OPENAI_API_KEY and NEO4J_PASSWORD
```

### Track A: Run the Web App (Part 2 Real KMST Accident Graph)

```bash
python graph/build_accident_graph.py       # loads committed data/kmst/accidents_graph.json
uvicorn app:app --port 8001                # FastAPI backend
cd frontend && npm install && npm run dev  # React UI at http://localhost:5173
```

*(Optional: rebuild KMST extractions from raw files via `ingest/fetch_kmst_verdicts.py` or `ingest/parse_manual_verdicts.py` -> `ingest/extract_accidents.py`, and run `python evaluation/accident_insights.py`.)*

### Track B: Reproduce the Retrieval Benchmark (Part 1 Synthetic Corpus)

```bash
python ingest/generate_corpus.py
python graph/build_graph.py
python evaluation/retrieval_benchmark.py
```

### Offline Unit Tests

```bash
pytest -q tests/
```

## Repository Layout

| Path | Contents |
|---|---|
| `ingest/generate_corpus.py` | Deterministic synthetic maritime corpus, entity tables, and QA pairs |
| `ingest/extract_entities.py` | LLM entity/relation extractor matching the Part 1 schema |
| `ingest/fetch_kmst_verdicts.py`, `parse_manual_verdicts.py`, `extract_accidents.py` | KMST verdict collection, parsing, and causal-chain extraction |
| `graph/build_graph.py`, `graph/build_accident_graph.py` | Neo4j graph builders (Part 1 synthetic world & Part 2 KMST accidents) |
| `evaluation/retrieval_benchmark.py`, `accident_insights.py` | Multi-hop retrieval benchmark & cross-document causal queries |
| `app.py`, `frontend/` | FastAPI parallel ensemble backend & React `d3-force` search UI |
| `tests/`, `docs/` | Offline unit tests (CI verified) & architecture/analysis assets |
| `data/` | Committed synthetic corpus (`corpus/`) and KMST accident graph (`kmst/`) |

## Limitations

- **Benchmark sample size**: Part 1 uses `42` templated articles and `20` QA pairs (`3-hop n=1`) at temperature `0`. Real-world paraphrased text would lower absolute scores across all strategies, most sharply for vector-only retrieval.
- **Unvalidated LLM cause labels**: Part 2 causal categories were extracted with `gpt-4o` without human annotation across `139` recent cases (`2025–2026`); treat insights as graph-analytics demonstrations rather than longitudinal maritime statistics.
- **Ground-truth Part 1 schema**: Part 1 isolates retrieval performance using clean ground-truth entity tables; end-to-end extraction noise from `extract_entities.py` compounds on top in raw-text ingestion.

## Related Projects & License

- [Parse-Everything](https://github.com/chaeminyoon/Parse-Everything): Self-healing document parsing upstream of RAG ingestion
- [Vehicle-Anomaly-Algorithm](https://github.com/chaeminyoon/Vehicle-Anomaly-Algorithm) · [AIS-Traffic-Model](https://github.com/chaeminyoon/AIS-Traffic-Model) · [CBM-Anomaly-Dashboard](https://github.com/chaeminyoon/CBM-Anomaly-Dashboard)
- License: [MIT](LICENSE)
