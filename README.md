# RAG Eval Agent

A LangGraph agent that answers questions about aircraft engineering documents with cited sources, and a measured comparison against a plain RAG baseline.

All documents, parts and suppliers are **synthetic** (a fictional aircraft, the "AX-200"), so every correct answer is known and every step can be measured. Everything runs **locally**: the LLM on vLLM, tracing and evaluation in self-hosted LangFuse.

## The problem

Quality engineers investigating a failure need facts spread over many documents: specifications, test reports, non-conformance reports (NCRs) and maintenance reports. The same part is written differently in each one (`HPV-7`, `HPV 07`, `Hydraulic Pump Valve 7`, `hyd. pump valve #7`), and a different part looks almost the same (`HPV-17`). Plain semantic search misses documents and mixes up parts.

## Results

25 questions with expert answers and expected source documents: facts, multi-document questions, part-name variants and questions with no answer in the documents. Both systems use the same local model (Qwen3-8B, 4-bit).

| Metric | Baseline RAG | Agent + entity resolution |
|---|---|---|
| **Answer correct** (LLM judge ≥ 4 of 5) | 36 % | **82 %** |
| Part-name variants answered correctly | 14 % | **86 %** |
| Correct source found | 59 % | 77 % |
| Citations correct | 41 % | 77 % |
| Correct "I don't know" (no answer exists) | 3/3 | 3/3 |
| Median latency | 0.8 s | 2.3 s |

Classical ML, on the same data:

| Model | Result |
|---|---|
| Entity resolution of part names (32 spellings → 8 parts) | pair precision 1.0, recall 1.0 (naive fuzzy matching: 0.63 / 0.10) |
| Document-type classifier (TF-IDF + logistic regression, 4-fold CV) | macro F1 1.0 with class weights (0.72 without: the rare NCR class was always wrong) |

Full tables, error analysis and limits: [docs/results.md](docs/results.md).

## How it works

```mermaid
flowchart LR
    subgraph Ingest["Document processing"]
        D[".md / .pdf documents"] --> C["Chunks by section<br/>+ metadata + part mentions"]
        C --> V[("Chroma<br/>bge-small embeddings")]
        C --> R["Entity resolution<br/>→ parts registry"]
    end
    subgraph Agent["LangGraph agent"]
        Q["Question"] --> A["agent (LLM)"]
        A -- tool call --> T["tools:<br/>lookup_part<br/>search_documents"]
        T --> A
        A -- answer --> K["check_citations"]
        K -- invalid, retry once --> A
    end
    R --> T
    V --> T
    K --> O["Answer with<br/>document IDs"]
    Agent -. traces .-> L["LangFuse"]
```

1. **Synthetic documents** (`synthetic_docs.py`): 40 documents from templates with a fixed seed, a third of them as PDF. Failure chains run across documents: failed test → NCR with root cause and fix → passed retest.
2. **Document processing** (`ingest.py`): reads Markdown and PDF, splits by section, extracts part names with regex, and embeds the chunks into Chroma with their metadata.
3. **Classical ML**:
   - **Entity resolution** (`entity_resolution.py`): normalisation, a "same part number" rule, acronyms and fuzzy matching group all spellings into a **parts registry**.
   - **Classifier** (`classifier.py`): predicts the document type from the text, with titles removed so the label can't leak.
4. **Agent** (`agent.py`): the model calls `lookup_part`, which resolves any spelling to a part and its documents, and `search_documents`, which searches filtered by part and document type.
5. **Harness**: a step limit (the tools are taken away at the last step), a repeated-call guard, tool errors returned as messages, a **citation check** (cite only retrieved documents, otherwise one retry, then "I don't know"), and a LangFuse trace of every run.
6. **Evaluation** (`evaluation.py`): the eval set is a LangFuse dataset, and both systems run as LangFuse experiments.
   - **Rule-based scores**: source found, citation correctness, abstention, latency.
   - **LLM judge**: grades each answer 1–5 against the expert answer. In testing it misgraded "I don't know" answers, so those are now scored by a rule and the judge sees only real answers.

## Tech stack

Python 3.12 · uv · LangGraph · LangChain · vLLM (OpenAI-compatible API) · Qwen3-8B · sentence-transformers (BAAI/bge-small-en-v1.5) · Chroma · scikit-learn · rapidfuzz · LangFuse (self-hosted) · pytest

The code talks only to an **OpenAI-compatible API**, so switching to vLLM on a GPU server, Azure OpenAI or another provider is a change in `.env`.

## Run it

**Prerequisites:** [uv](https://docs.astral.sh/uv/), an OpenAI-compatible LLM server with tool calling, and optionally [LangFuse](https://langfuse.com/self-hosting) for tracing.

The local setup used here:
- **LLM:** vLLM with the `vllm-metal` plugin on Apple Silicon, serving `mlx-community/Qwen3-8B-4bit`.
- **LangFuse:** self-hosted with Docker.
- **Chat window (optional):** Open WebUI from `docker-compose.yml`.

```bash
uv sync
cp .env.example .env              # set the LLM endpoint and, optionally, LangFuse keys

# LLM server with tool calling (example for vLLM)
vllm serve mlx-community/Qwen3-8B-4bit --port 8000 \
  --enable-auto-tool-choice --tool-call-parser hermes --reasoning-parser qwen3

uv run python scripts/generate_documents.py   # 40 synthetic documents + ground truth
uv run python scripts/ingest.py               # chunks → Chroma
uv run python scripts/train_models.py         # entity resolution + classifier → docs/results.md
uv run python scripts/demo.py "Which test of the hydraulic pump valve failed, and what was the corrective action?"
uv run python scripts/demo.py "..." --baseline
uv run python scripts/run_eval.py             # both systems on the eval set, LLM judge → docs/results.md
uv run pytest                                 # 73 tests
```

Example run of the agent:

```
-> lookup_part(name='hydraulic pump valve')
-> search_documents(query='test failed', doc_type='test_report', part_id='HPV-7')
-> search_documents(query='corrective action', doc_type='ncr', part_id='HPV-7')

Answer: The proof pressure test of HPV-7 failed due to leakage at the main seal at 4200 psi [TR-001].
        The corrective action was changing the seal material to fluorocarbon (FKM) and updating
        the drawing to revision C [NCR-001].
```

The baseline answers the same question without the corrective action and cites only the retest.

## Project structure

```
src/rag_eval_agent/
  synthetic_docs.py      fictional parts and document templates
  ingest.py              reading, chunking, part mentions, embedding
  retrieval.py           Chroma search with filters
  entity_resolution.py   part-name matching and parts registry
  classifier.py          document-type classifier
  baseline_rag.py        one search, one answer (comparison point)
  agent.py               LangGraph graph, tools, harness
  evaluation.py          metrics, LangFuse experiments, LLM judge, agreement
scripts/                 entry points (generate, ingest, train, demo, run_eval, rate_answers)
data/eval/               eval set and saved runs
docs/results.md          all numbers
tests/                   pytest
```

## Limits and next steps

- **Small, synthetic data:** 40 template-based documents and 25 questions. The numbers show the direction, not a precise level, and real documents would be harder for the regex, the classifier and the entity resolution.
- **The judge isn't calibrated yet.** It uses the same model as the systems, and a blind expert rating to measure agreement (Cohen's kappa) is prepared in `scripts/rate_answers.py` but not done.
- **Known agent errors:**
  - It mixed up two retrieved NCRs, which the citation check can't catch.
  - It can't answer list questions across the whole collection ("which parts failed?").
  - It missed two documents.
- **Next steps:**
  - Run the expert rating to calibrate the judge.
  - Add a structured-query tool for list questions.
  - Add a check that a cited sentence matches its source.
  - Test on real (anonymised) documents.
