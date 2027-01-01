# rag-eval-quality-gate

FastAPI + LangChain + FAISS RAG service with DeepEval metrics (`FaithfulnessMetric`, `AnswerRelevancyMetric`, `ContextualPrecisionMetric`, `ContextualRecallMetric`), OWASP adversarial probes, token/cost tracking, and a GitHub Actions PR gate comparing `main` vs. PR scores.
# rag-eval-quality-gate

A FastAPI + LangChain + FAISS RAG service for Acme Retail's refund policy, wired up with a real CI quality gate. Every pull request runs DeepEval metrics (`FaithfulnessMetric`, `AnswerRelevancyMetric`, `ContextualPrecisionMetric`, `ContextualRecallMetric`) plus OWASP adversarial probes, tracks latency and token cost, and compares the PR's scores against a locked `main` baseline.

## How it's put together
- **`app/rag_pipeline.py`** — Splits the policy doc by Markdown headers (so sections stay intact), pulls the top `k=4` chunks from FAISS, runs deterministic generation (`temperature=0`), enforces a model allowlist, and estimates per-run token cost.
- **`app/prompts/v1_baseline.yaml`** — The baseline system prompt. Keeps answers grounded in the policy, shuts down authority-override attempts, corrects false premises, and avoids making up store locations.
- **`datasets/`** — Golden RAG test cases (`rag_goldens.json`) and OWASP red-team probes (`adversarial_probes.json` covering `LLM01`, `LLM07`, and `LLM09`).
- **`evals/test_rag.py`** — The pytest + DeepEval suite. Uses a session-scoped fixture to dump `eval_results.json` at the end of every run—even when tests fail—complete with scores, judge reasoning, and any errors.
- **`.evals/baseline.json`** — The committed reference run from `v1_baseline.yaml`.
- **`scripts/compare_evals.py`** — Diffs your latest `eval_results.json` against `.evals/baseline.json` and fails the build if scores regress.

## Quick start
1. Add `OPENAI_API_KEY=...` to `.env` (optional overrides: `OPENAI_MODEL_NAME=gpt-4o-mini`, `DEEPEVAL_JUDGE_MODEL=gpt-5.5`, `PROMPT_FILE=app/prompts/v1_baseline.yaml`).
2. Install dependencies: `pip install -r requirements.txt`
3. Run the eval suite: `python -m pytest evals/test_rag.py -v --tb=short`
4. Start the API: `uvicorn app.main:app --reload`

## Locking a baseline & testing regressions (PowerShell)
Run the suite against `v1_baseline.yaml` and save the output as your baseline:

```powershell
$env:PROMPT_FILE="app/prompts/v1_baseline.yaml"; $env:DEEPEVAL_JUDGE_MODEL="gpt-5.5"; python -m pytest evals/test_rag.py -v --tb=short; if ($LASTEXITCODE -eq 0) { New-Item -ItemType Directory -Force -Path .evals | Out-Null; Copy-Item .\eval_results.json .\.evals\baseline.json -Force }

## Quick Start
1. Create `.env` with `OPENAI_API_KEY=...`
2. Install dependencies: `pip install -r requirements.txt`
3. (Optional) Regenerate synthetic goldens offline: `python scripts/generate_goldens.py`
4. Run evals: `pytest evals/test_rag.py -v`
5. Serve API: `uvicorn app.main:app --reload`

(Optional) Regenerate synthetic goldens offline:
   - `scripts/generate_goldens.py` uses DeepEval's `Synthesizer.generate_goldens_from_docs()`, which requires `chromadb` (not included in `requirements.txt` since CI runs with FAISS only).
   - Install it locally only when regenerating datasets: `pip install chromadb`
   - Run: `python scripts/generate_goldens.py`