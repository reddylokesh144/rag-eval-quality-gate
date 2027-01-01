import argparse
import json
from pathlib import Path
import sys

# CLI args are wired up by GitHub Actions: baseline (main), current (PR), and markdown output.
parser = argparse.ArgumentParser()
parser.add_argument("--baseline", required=True)
parser.add_argument("--current", required=True)
parser.add_argument("--out", required=True)
args = parser.parse_args()

base = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
curr_path = Path(args.current)
if not curr_path.exists():
    # If pytest crashed before writing results, still leave a readable PR comment and fail CI.
    Path(args.out).write_text("### RAG Gate\n\nNo `eval_results.json` produced.", encoding="utf-8")
    sys.exit(1)

curr = json.loads(curr_path.read_text(encoding="utf-8"))
rows, changed = [], []
failed = False

for name, data in curr.get("tests", {}).items():
    b_score = base.get("tests", {}).get(name, {}).get("score")
    c_score = data["score"]
    thresh = data["threshold"]
    delta = (c_score - b_score) if b_score is not None else 0.0
    status = "PASS" if c_score >= thresh else "FAIL"
    # Track any failure across the suite, but keep building the full table first.
    failed = failed or (status == "FAIL")

    if b_score is None:
        changed.append(f"* `{name}` — **New** (`{c_score:.2f}`)")
    elif abs(delta) >= 0.01:
        # Ignore tiny 0.00x jitter so PR comments highlight real movement.
        tag = "Improved" if delta > 0 else "Regressed"
        changed.append(f"* `{name}` — **{tag}** (`{b_score:.2f} -> {c_score:.2f}`)")

    base_str = f"{b_score:.2f}" if b_score is not None else "NEW"
    rows.append(f"| `{name}` | {base_str} | {c_score:.2f} | {delta:+.2f} | {status} |")

summary = curr.get("summary", {})
tokens = summary.get("total_tokens", 0)
cost = summary.get("estimated_cost_usd", 0.0)

md = [
    "### RAG Evaluation & Quality Gate (`main` vs PR)",
    f"**Run usage:** `{tokens}` tokens | est. `${cost:.6f}`",
    "",
    "| Check | `main` | PR | Delta | Status |",
    "| :--- | :---: | :---: | :---: | :---: |",
    *(rows or ["| _none_ | - | - | - | FAIL |"]),
    "",
    "**Updated / Changed Tests:**",
    *(changed or ["* No score changes detected."]),
]
Path(args.out).write_text("\n".join(md), encoding="utf-8")

# Non-zero exit blocks merging the PR in GitHub Actions after the comment is posted.
if failed:
    sys.exit(1)