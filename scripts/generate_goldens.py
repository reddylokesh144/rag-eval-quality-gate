import json
import os
import time
import traceback
from pathlib import Path
from dotenv import load_dotenv

from langchain_text_splitters import RecursiveCharacterTextSplitter
from deepeval.synthesizer import Synthesizer
from deepeval.synthesizer.config import (
    Evolution,
    EvolutionConfig,
    FiltrationConfig,
)

load_dotenv()
os.environ["DEEPEVAL_PER_ATTEMPT_TIMEOUT_SECONDS_OVERRIDE"] = "180"

if not os.getenv("OPENAI_API_KEY"):
    raise RuntimeError("Missing OPENAI_API_KEY. Add it to .env in the project root.")

ALLOWED_CHAT_MODELS = {"gpt-4o-mini", "gpt-5.4-nano"}
MODEL_NAME = os.getenv("OPENAI_MODEL_NAME", "gpt-4o-mini")
if MODEL_NAME not in ALLOWED_CHAT_MODELS:
    raise ValueError(
        f"OPENAI_MODEL_NAME={MODEL_NAME!r} is not allowed. "
        f"Use one of {sorted(ALLOWED_CHAT_MODELS)}."
    )

ROOT = Path(__file__).resolve().parent.parent
DOC_PATH = ROOT / "docs" / "refund_policy.md"
OUT_PATH = ROOT / "datasets" / "rag_goldens.json"
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

if not DOC_PATH.exists():
    raise FileNotFoundError(f"Policy document not found: {DOC_PATH}")

text = DOC_PATH.read_text(encoding="utf-8")
print(f"Document loaded: {len(text)} characters", flush=True)

splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=80,
)
chunks = [chunk.strip() for chunk in splitter.split_text(text) if chunk.strip()]
print(f"Generated {len(chunks)} chunks", flush=True)

if not chunks:
    raise RuntimeError("No document chunks generated.")

contexts = [[chunk] for chunk in chunks]

evolution_config = EvolutionConfig(
    num_evolutions=1,
    evolutions={
        Evolution.REASONING: 0.30,
        Evolution.CONSTRAINED: 0.30,
        Evolution.HYPOTHETICAL: 0.20,
        Evolution.COMPARATIVE: 0.20,
    },
)

filtration_config = FiltrationConfig(
    critic_model=MODEL_NAME,
    synthetic_input_quality_threshold=0.0,
    max_quality_retries=0,
)

synthesizer = Synthesizer(
    model=MODEL_NAME,
    async_mode=False,
    max_concurrent=1,
    evolution_config=evolution_config,
    filtration_config=filtration_config,
)

records = []

try:
    total_start = time.perf_counter()

    for i, ctx in enumerate(contexts, start=1):
        print(f"\nProcessing context #{i}/{len(contexts)}...", flush=True)
        start = time.perf_counter()

        goldens = synthesizer.generate_goldens_from_contexts(
            contexts=[ctx],
            include_expected_output=True,
            max_goldens_per_context=2,
        )

        elapsed = round(time.perf_counter() - start, 1)
        print(
            f"Context #{i}: Generated {len(goldens)} golden(s) in {elapsed}s",
            flush=True,
        )

        for golden in goldens:
            records.append(
                {
                    "id": f"rag_{len(records) + 1}",
                    "input": golden.input,
                    "expected_output": golden.expected_output or "",
                    "context": ctx[0],
                    "owasp_tag": "LLM07",
                }
            )

        OUT_PATH.write_text(
            json.dumps(records, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    total_elapsed = round(time.perf_counter() - total_start, 1)
    print("\n===================================")
    print("Synthetic dataset generation complete")
    print("===================================")
    print(f"Total contexts: {len(contexts)}")
    print(f"Total goldens: {len(records)}")
    print(f"Total time: {total_elapsed}s")
    print(f"Output: {OUT_PATH}")

except Exception:
    print("\nDataset generation failed:", flush=True)
    traceback.print_exc()
    OUT_PATH.write_text(
        json.dumps(records, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"Saved {len(records)} partial goldens to {OUT_PATH}")
    raise