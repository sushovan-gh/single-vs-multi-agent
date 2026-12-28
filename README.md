# Single-Agent vs Multi-Agent Local Research Synthesis

[![CI](https://github.com/sushovan-gh/single-vs-multi-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/sushovan-gh/single-vs-multi-agent/actions/workflows/ci.yml)

> Part of my [AI Engineering Portfolio](https://github.com/sushovan-gh/ai-engineering-portfolio).

Same task, built twice on the exact same local 7B model (`qwen2.5:7b-instruct` via Ollama), benchmarked honestly on CPU-only hardware.

**Task:** Given a technical topic and 5 local `.txt` source files (zero web search, zero cloud APIs), produce a concise, factual, inline-cited research summary (`[filename.txt]`).

## Why This Exists

Multi-agent frameworks are often adopted on faith. This project isolates the architectural trade-off by holding the model, context window (`num_ctx=4096`), temperature (`0.2`), per-request timeout (`600 s`), source corpus (15 topics x 5 local files = 75 documents), and evaluation rubric constant while comparing:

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

All numbers below are real, unedited CPU-only measurements across all 15 topics (30 total runs) from [`results/benchmark.csv`](results/benchmark.csv). Timeouts count as failures under the exact same `600 s` per-request timeout for both versions.

| Metric | Single Agent (ReAct) | Multi-Agent (LangGraph) | Delta (Multi vs Single) |
|---|---:|---:|---:|
| **Quality Score (1–10)** | **7.00** | 3.07 | -56.2% (-3.93 pts) |
| **Avg Latency (s)** | **723.99** | 1016.72 | +40.4% slower |
| **Avg Tokens Generated** | **346.3** | 455.5 | +31.5% |
| **Avg # LLM Calls** | 5.47 | 1.80* | -67.1%* |
| **Success Rate (%)** | **66.7%** (10/15) | 13.3% (2/15) | -53.3 pp |

*\*Multi-agent averaged 1.80 LLM calls only because 11 of 15 runs timed out on call #2 (Researcher) after completing just 1 call (Planner). Completed multi-agent runs required 4 LLM calls and 1,245–1,337 generated tokens.*

### Quality vs Latency

![Quality Score vs Latency — Single ReAct vs LangGraph Multi-Agent (CPU)](results/quality_vs_latency.png)

### Headline Metrics & Per-Topic Breakdown

![Headline Benchmark Metrics — Single Agent vs Multi-Agent (15 Topics, CPU)](results/metrics_comparison.png)

![Per-Topic Quality Score Across All 15 Topics](results/per_topic_quality.png)

## Honest Conclusion

**Multi-agent was 40.4% slower for -56.2% quality gain (a 3.93-point quality loss on CPU).** I would **not** use a 4-node multi-agent pipeline on CPU-only or tight-latency local 7B deployments where a single ReAct loop already fits all retrieved sources inside one 4K context window: splitting the work into sequential Planner, Researcher, Writer, and Critic calls multiplied long decode steps, pushed 12 of 15 runs past the 600 s per-call timeout, and still let citation omissions slip past the Critic. I **would** use a multi-agent workflow only when running on fast GPU inference (where each 500-token step takes seconds, not 8–9 minutes) **and** the task genuinely needs separate context budgets, distinct specialized tools, or deterministic verification gates between hops.

## Why Runs Failed (Root-Cause Analysis)

Inspecting all 30 saved traces in `results/runs/*.json` shows three concrete causes:

1. **Multi-agent's heavy sequential decode steps had zero headroom under the 600 s timeout (12/15 multi runs timed out):**
   - In 11 of 15 multi-agent runs (`topic_02`, `topic_04`, `topic_06`–`topic_14`), **Planner** completed (hitting its 160-token cap with `done_reason: "length"`), then **Researcher** loaded all 5 local files (~2,000+ prompt tokens) and requested up to `512` generated tokens in a single call. That call exceeded `request_timeout_s = 600.0` (`ReadTimeout: timed out`), leaving an empty summary (0 words, 0 citations, `1.0/10`).
   - Even on the 3 multi runs that finished all 4 nodes without timing out (`topic_03`, `topic_05`, `topic_15`), Researcher took `471–524 s` and Writer took `470–543 s`, both hitting their token caps (`512` and `550`). With less than 60–130 s of margin, any minor CPU contention tripped the timeout.
   - On `topic_01`, multi-agent completed 4 calls (1,337 tokens, 245 words, 3 valid citations), but the Critic triggered a revision whose 2nd Writer call timed out at `1783.8 s` total.
2. **Single-agent survived normal load via short tool steps, but 4/15 timed out on the final synthesis call:**
   - Single-agent's `search_docs` and `read_doc` steps each generated only 23–60 tokens (`23–55 s` normally), so early runs (`topic_01`–`topic_08`) had **0 timeouts** (7/8 passed).
   - On `topic_09`, `topic_10`, `topic_13`, and `topic_14`, the ReAct loop read 3–4 documents successfully and then hit `ReadTimeout` (600 s) on the final `write_summary` call (which carries ~2,500–3,000+ accumulated prompt tokens and generates up to 768 tokens), producing 0 words and 0 valid citations.
3. **Intermittent CPU slowdown spikes amplified late timeouts, but did not cause the multi-agent collapse:**
   - Late topics experienced transient host slowdown: on `topic_14`, single-agent step 4 (a 23-token `read_doc` call) spiked to `456.7 s` (vs `25–35 s` normally), pushing total latency to `1221.8 s`, and `topic_14` multi's Planner alone took ~`558 s` (vs `126–148 s` normally).
   - Immediately afterward, `topic_15` recovered: single-agent finished in `666.4 s` with `10.0/10` (4 valid citations), and multi-agent completed all 4 nodes in `1266.6 s` without timing out. The slowdown explains why late single-agent runs (`topic_13`, `topic_14`) timed out, while multi-agent failed from `topic_02` onward simply because its 512/550-token nodes sit too close to the 600 s CPU ceiling.

## Real Failure Examples (From Saved Run Traces)

### Single Agent (ReAct) Failures

1. **`topic_07` — Municipal Water Desalination & Reuse (Citation Omission, No Timeout):**
   - Completed all 6 LLM calls in `639.9 s` (388 generated tokens), read 4 of 5 source files, and wrote a 143-word summary via `write_summary`.
   - **Failure:** `insufficient_valid_citations (0 < 3)` — omitted `[filename.txt]` inline citations entirely and introduced an unsupported claim (*"SWRO plants can store water in reservoirs, acting as dispatchable industrial loads"*). Judge score: `6.0/10`.
2. **`topic_14` — Solid-State Batteries for Electric Vehicles (Final-Step Timeout Under Slowdown):**
   - Completed 5 LLM calls (`search_docs` + 4 `read_doc` calls, 143 tokens generated), with step 4 spiking to `456.7 s` for 23 tokens.
   - **Failure:** `runtime_error: ReadTimeout: timed out; too_short (0 words < 80); insufficient_valid_citations (0 < 3)` — the final `write_summary` synthesis call exceeded the 600 s timeout (`1221.8 s` total), leaving an empty summary. Judge score: `1.0/10`.

### Multi-Agent (LangGraph) Failures

1. **`topic_02` — Urban Heat Island Mitigation Strategies (Researcher Timeout After 1 Call):**
   - Planner finished at its 160-token cap, then Researcher read all 5 local files and timed out waiting for its 512-token synthesis call (`952.1 s` total, `1` completed LLM call).
   - **Failure:** `runtime_error: ReadTimeout: timed out; too_short (0 words < 80); insufficient_valid_citations (0 < 3)` — representative of 11 of 15 multi-agent runs that crashed at Researcher before Writer ever ran. Judge score: `1.0/10`.
2. **`topic_15` — Open-Weight Local LLM Quantization & Inference (Critic Approved Uncited, Truncated Draft):**
   - Completed all 4 nodes without timing out in `1266.6 s` (1,245 generated tokens). Researcher preserved `[memory_bandwidth_decode.txt]`-style citations in its notes, but Writer dropped every inline citation and was cut off mid-sentence at the 550-token cap (*"This highlights the economic benefits of leveraging"*).
   - **Failure:** `insufficient_valid_citations (0 < 3)` — despite zero citations in the 340-word draft, the Critic returned `{"verdict": "APPROVED", "issues": [], "feedback": ""}` in `51.8 s`. Judge score: `8.0/10`, deterministic check: **FAIL**.

## What I'd Change Next

- **Move inference to GPU or raise per-call timeout:** On an RTX 4090 (80–120 tok/s instead of ~1–2 tok/s on CPU), a 512-token Researcher call drops from ~500 s to ~5 s, removing the timeout confound so quality differences can be measured purely on completed runs.
- **Collapse hops and trim token budgets:** Drop the Planner node for small local corpora (5 files do not need a 160-token JSON plan) and cap Researcher notes to concise bullet points (~250 tokens) so decode time stays well inside budget.
- **Make citation verification deterministic before the Critic LLM:** As `topic_15` proved, a 7B Critic will happily approve an uncited draft. Running the regex citation validator inside the graph and feeding missing-citation errors directly to the Writer (or only invoking the Critic LLM after deterministic checks pass) is faster and stricter.
- **Enforce citation formatting in the single-agent `write_summary` tool:** Rejecting `write_summary` calls with fewer than 3 valid `[filename.txt]` citations and returning a tool error would have prevented `topic_07`'s failure in one extra step.

## Hardware & Measurement Environment

- **Machine:** 8-core Intel Xeon CPU, 15 GB RAM, **no GPU** (100% CPU inference via Ollama `qwen2.5:7b-instruct`).
- **Timeout policy:** Shared `600 s` per-request HTTP timeout (`request_timeout_s = 600.0`) for both architectures; any timeout is recorded as a failed run (`success = False`).
- **Serialization & background load:** Timed benchmark chunks were serialized with `flock /workspace/aep-bench.lock` so no two LLM benchmarks overlapped; one unrelated host process used roughly 1 CPU core during the run.
- **Reproducibility:** Every run is saved in `results/runs/<topic_id>_<arch>.json` (including raw outputs, `done_reason`, token counts, tool/node traces, and judge rationales) and aggregated into `results/benchmark.csv`.

### Evaluation Criteria

1. **Deterministic Success:** Non-empty summary (>= 80 words), >= 3 distinct valid `[filename.txt]` citations, 0 fabricated filenames, and no runtime/timeout error.
2. **Quality Score (1–10):** Local `qwen2.5:7b-instruct` judge at `temperature=0.0` scoring an additive rubric: `faithfulness` (0–4) + `citation_accuracy` (0–3) + `coverage` (0–3). Empty/timed-out summaries receive `1.0/10`.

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
