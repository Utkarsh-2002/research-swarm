# research-swarm

[![CI](https://github.com/Utkarsh-2002/research-swarm/actions/workflows/ci.yml/badge.svg)](https://github.com/Utkarsh-2002/research-swarm/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)

A self-correcting, multi-agent research assistant built with **LangGraph**, running entirely on **open Hugging Face models** (no Claude/OpenAI dependency required).

Give it a question, and five cooperating agents plan it, research it, fact-check every claim against the actual source text, write it up, and critique their own draft — looping back to re-plan if the draft isn't good enough, instead of shipping the first thing they wrote.

## Why this isn't just another LangChain tutorial project

Most "AI agent" demos are a single LLM call wrapped in a for-loop that trusts whatever the model says. Two design choices here are meant to actually hold up under scrutiny:

- **Claims are verified, not trusted.** Every fact the researcher agent extracts is checked for entailment against the fetched source page using an open NLI model (`cross-encoder/nli-deberta-v3-small`). If the source doesn't actually support the claim, it's dropped before the synthesizer ever sees it — it never makes it into the report.
- **The graph can loop, not just chain.** A critic agent scores each draft and, if it's below threshold, sends concrete feedback back to the planner for a bounded number of refinement passes. This is a real cycle in the LangGraph state machine (`critique → plan` on failure), not a fixed five-step pipeline.
- **Zero-cost by default.** The LLM backend is pluggable between the free-tier Hugging Face Inference API and a fully local `transformers` model. Anyone can clone this and run it without an API key or a bill.

## Architecture

```mermaid
flowchart TD
    Q[User question] --> P[Planner]
    P -->|sub-questions| R[Researcher fan-out]
    R -->|web search + page fetch| R
    R -->|raw claims + sources| V[Verifier - NLI entailment check]
    V -->|verified findings only| S[Synthesizer]
    S -->|draft report| C[Critic]
    C -->|score >= 7 or out of iterations| DONE[Final report.md]
    C -->|score < 7 and iterations left| P
```

| Agent | Responsibility |
|---|---|
| **Planner** | Splits the question into focused sub-questions; re-plans using critic feedback on revision passes |
| **Researcher** | Web-searches each sub-question, fetches full page text, extracts a claim grounded in that specific source |
| **Verifier** | Runs NLI entailment between each claim and its source text; unsupported claims are discarded |
| **Synthesizer** | Writes a cited markdown report from verified findings only |
| **Critic** | Scores the draft (coverage / accuracy / clarity) and returns actionable feedback if it's weak |

## Quickstart

```bash
git clone https://github.com/Utkarsh-2002/research-swarm.git
cd research-swarm
python -m venv .venv && source .venv/bin/activate
pip install -e .

cp .env.example .env
# add a free Hugging Face token to .env, or set LLM_BACKEND=local to run
# a small open model on your own machine with no key at all

python -m research_swarm.cli "How do state-space models compare to transformers for long-context reasoning?"
```

This writes a cited `report.md` and prints the critic's final score.

### Running fully locally (no API key, no internet dependency for inference)

```bash
pip install -e ".[local]"
```

```env
# .env
LLM_BACKEND=local
LOCAL_MODEL=Qwen/Qwen2.5-1.5B-Instruct
```

## CLI options

```
python -m research_swarm.cli "<question>" \
    -o report.md          # output file
    -n 3                  # number of sub-questions to plan
    -i 2                  # max planner/critic refine loops
```

## Project layout

```
src/research_swarm/
  agents/
    planner.py        # question -> sub-questions
    researcher.py      # sub-question -> grounded claims + sources
    verifier.py         # claims -> NLI-checked, verified claims
    synthesizer.py      # verified claims -> cited markdown report
    critic.py            # report -> score + feedback
  llm/backend.py        # pluggable LLM backend (hf_inference | local)
  tools/
    web_search.py        # keyless DuckDuckGo search
    fetch_page.py         # page fetch + text cleaning
  graph.py                 # LangGraph wiring, including the critique->plan loop
  cli.py                    # entry point
tests/                      # fully offline unit + graph tests (FakeLLM, monkeypatched search/verifier)
.github/workflows/ci.yml   # lint (ruff) + pytest on every push
```

## Testing

The entire test suite runs offline — no model downloads, no network calls, no API keys — using a `FakeLLM` and monkeypatched search/verification, so it's safe to run in CI on every push:

```bash
pip install -e ".[dev]"
pytest -v
ruff check src tests
```

## Roadmap

This is the first of a small set of agentic AI projects:

- [x] **research-swarm** — self-correcting multi-agent research assistant (this repo)
- [ ] **autonomous coding agent** — reads a repo, plans a change, writes code, runs tests
- [ ] **RAG knowledge chatbot** — retrieval-augmented Q&A with citation-grounded answers

## License

MIT — see [LICENSE](LICENSE).
