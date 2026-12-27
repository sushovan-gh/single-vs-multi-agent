# Single-Agent vs Multi-Agent Local Research Synthesis

Same task, built twice on the exact same local 7B model (`qwen2.5:7b-instruct` via Ollama), benchmarked honestly on CPU-only hardware.

**Task:** Given a technical topic and 5 local `.txt` source files (zero web search, zero cloud APIs), produce a concise, factual, inline-cited research summary (`[filename.txt]`).

## Why This Exists

Multi-agent frameworks are often adopted on faith. This project isolates the architectural trade-off by holding the model, context window (`num_ctx=4096`), temperature (`0.2`), source corpus (15 topics x 5 local files = 75 documents), and evaluation rubric constant while comparing:

- **Version A — Single Agent (ReAct):** One `qwen2.5:7b-instruct` loop with three local tools (`search_docs`, `read_doc`, `write_summary`).
- **Version B — Multi-Agent (LangGraph):** A 4-node `StateGraph` (`Planner -> Researcher -> Writer -> Critic`) with a bounded 1-revision Critic loop, all running `qwen2.5:7b-instruct`.

## Architecture

```mermaid
flowchart TB
    subgraph A["Version A: Single Agent (ReAct Loop)"]
        direction TB
        A_IN["Topic + Prompt"] --> A_LLM["qwen2.5:7b-instruct<br/>(ReAct Tool Loop, max 9 steps)"]
        A_LLM <-->|"search_docs / read_doc"| A_DOCS[("5 Local .txt Files<br/>(BM25 Search)")]
        A_LLM -->|"write_summary"| A_OUT["Cited Summary"]
    end

    subgraph B["Version B: Multi-Agent (LangGraph StateGraph)"]
        direction TB
        B_IN["Topic + Prompt"] --> B_P["Planner<br/>(JSON sub-questions & queries)"]
        B_P --> B_R["Researcher<br/>(BM25 search + read all ranked docs)"]
        B_R <--> B_DOCS[("5 Local .txt Files<br/>(BM25 Search)")]
        B_R --> B_W["Writer<br/>(Draft cited summary from notes)"]
        B_W --> B_C["Critic<br/>(Verify citations & coverage)"]
        B_C -->|"REVISE (max 1)"| B_W
        B_C -->|"APPROVED or budget reached"| B_OUT["Cited Summary"]
    end

    A_OUT --> EVAL["Deterministic Checks + Local Qwen Judge (1-10)"]
    B_OUT --> EVAL
```

## Benchmark Results (15 Topics, CPU-Only)

> **Status:** Full 15-topic x 2 benchmark is currently running locally via `results/logs/run_chunked.sh`. Real numbers, charts, honest conclusion, and 2 quoted failure examples per architecture will be populated here as soon as all 30 runs complete. No synthetic or placeholder metrics are shown.

### Hardware & Measurement Environment

- **Machine:** 8-core Intel Xeon CPU, 15 GB RAM, **no GPU** (100% CPU inference via Ollama `qwen2.5:7b-instruct`).
- **Background load note:** One unrelated host process uses roughly 1 CPU core continuously during runs; all timed benchmark chunks are serialized with `flock /workspace/aep-bench.lock` so no two LLM benchmarks overlap.
- **Reproducibility:** Every run is persisted to `results/runs/<topic_id>_<arch>.json` (including raw LLM outputs, `done_reason`, token counts, tool traces, and judge rationales) and aggregated into `results/benchmark.csv`.

### Evaluation Criteria

1. **Deterministic Success:** Non-empty summary (>= 80 words), >= 3 distinct valid `[filename.txt]` citations, and 0 fabricated filenames.
2. **Quality Score (1-10):** Local `qwen2.5:7b-instruct` judge at `temperature=0.0` scoring an additive rubric: `faithfulness` (0-4) + `citation_accuracy` (0-3) + `coverage` (0-3).

## Repository Structure

```text
single-vs-multi-agent/
├── benchmark.py                   # CLI entrypoint (--resume, --topics, --only)
├── data/
│   ├── topics.json                # 15 technical topics + expected key facts
│   └── sources/topic_01..15/      # 5 local .txt source files per topic (75 total)
├── src/agent_bench/
│   ├── config.py                  # Shared inference settings & thresholds
│   ├── llm.py                     # Direct Ollama /api/chat client + token accounting
│   ├── tools.py                   # Local BM25 search_docs, read_doc, write_summary
│   ├── citations.py               # Strict [filename.txt] citation validator
│   ├── metrics.py                 # Typed RunResult, success checks, aggregation
│   ├── judge.py                   # Local LLM-as-judge (additive 1-10 rubric)
│   ├── charts.py                  # Matplotlib PNG chart generator
│   ├── benchmark.py               # Resumable runner + CSV/chart writer
│   └── agents/
│       ├── single_agent.py        # Version A: ReAct loop
│       └── multi_agent.py         # Version B: LangGraph 4-node StateGraph
├── tests/                         # Unit tests (mocked LLM client, no network)
├── results/                       # Generated CSV, per-run JSONs, and PNG charts
├── docker-compose.yml             # Optional local Ollama container
├── requirements.txt               # Pinned Python dependencies
└── LICENSE                        # MIT License
```

## How to Run Locally

### 1. Start Ollama and pull the model

```bash
# Option A: Native Ollama
ollama serve
ollama pull qwen2.5:7b-instruct

# Option B: Docker Compose
docker compose up -d
docker exec -it agent-bench-ollama ollama pull qwen2.5:7b-instruct
```

### 2. Install Python dependencies (Python 3.13 + `uv`)

```bash
uv venv --python 3.13 .venv
uv pip install --python .venv/bin/python -r requirements.txt
uv pip install --python .venv/bin/python -e .
```

### 3. Run unit tests

```bash
.venv/bin/pytest -v
```

### 4. Run the benchmark (resumable)

```bash
# Smoke test 1 topic on both architectures
.venv/bin/python -u benchmark.py --topics topic_01 --resume

# Full 15-topic benchmark (saves after every run; safe to interrupt and resume)
.venv/bin/python -u benchmark.py --resume

# Regenerate CSV and PNG charts from saved results/runs/*.json
.venv/bin/python -u benchmark.py --only charts
```

## License

MIT — see [LICENSE](LICENSE).
