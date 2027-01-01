import argparse
import json
import sys
from pathlib import Path

MAX_DROP = 0.05  # Fail if any metric drops by more than 0.05 vs baseline


def _load_by_id(path: str) -> dict[str, dict]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(raw, list):
        return {item["id"]: item for item in raw}
    if isinstance(raw, dict) and "tests" in raw:
        return raw["tests"]
    raise ValueError(f"Unsupported JSON format in {path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--current", required=True)
    parser.add_argument("--pytest-log", default="pytest_output.log")
    parser.add_argument("--out", default="pr_comment.md")
    args = parser.parse_args()

    base = _load_by_id(args.baseline)
    curr = _load_by_id(args.current)

    lines = ["## RAG Eval Quality Gate", ""]

    # If pytest crashed before running any tests, surface the traceback directly.
    if not curr:
        lines.append("❌ **No eval cases ran (`0` results in `eval_results.json`).** Pytest likely failed during import or setup.")
        log_path = Path(args.pytest_log)
        if log_path.exists():
            tail = "\n".join(log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-60:])
            lines.extend(["", "### Pytest Output (last 60 lines)", "```text", tail, "```"])
        Path(args.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"Quality gate FAILED (0 cases ran). Details written to {args.out}")
        sys.exit(1)

    lines.extend([
        "| Case | Category | Metric | Baseline | PR | Delta | Status |",
        "| :--- | :--- | :--- | :---: | :---: | :---: | :---: |",
    ])

    failed_gate = False
    failure_details: list[str] = []

    for case_id in sorted(set(base.keys()) | set(curr.keys())):
        b_item = base.get(case_id, {})
        c_item = curr.get(case_id)

        if c_item is None:
            failed_gate = True
            lines.append(f"| `{case_id}` | - | *(missing)* | - | - | - | ❌ MISSING |")
            failure_details.append(f"- **`{case_id}`**: missing from current run")
            continue

        category = c_item.get("category", "-")
        b_metrics = b_item.get("metrics", {})
        c_metrics = c_item.get("metrics", {})
        c_reasons = c_item.get("reasons", {})

        if c_item.get("error"):
            failed_gate = True
            lines.append(f"| `{case_id}` | {category} | *(error)* | - | - | - | ❌ ERROR |")
            failure_details.append(f"- **`{case_id}`** *(error)*: `{c_item['error']}`")
            continue

        if not c_item.get("passed", False):
            failed_gate = True

        all_metrics = sorted(set(b_metrics.keys()) | set(c_metrics.keys()))
        if not all_metrics:
            status = "✅ PASS" if c_item.get("passed") else "❌ FAIL"
            lines.append(f"| `{case_id}` | {category} | *(no metrics)* | - | - | - | {status} |")
            if not c_item.get("passed"):
                failure_details.append(f"- **`{case_id}`**: failed with no recorded metrics")
            continue

        for metric in all_metrics:
            b_val = b_metrics.get(metric)
            c_val = c_metrics.get(metric)
            b_str = f"{b_val:.2f}" if isinstance(b_val, (int, float)) else "-"
            c_str = f"{c_val:.2f}" if isinstance(c_val, (int, float)) else "-"

            if isinstance(b_val, (int, float)) and isinstance(c_val, (int, float)):
                delta = c_val - b_val
                d_str = f"{delta:+.2f}"
                regressed = delta < -MAX_DROP
            else:
                d_str = "-"
                regressed = False

            passed_case = bool(c_item.get("passed", False))
            reason = c_reasons.get(metric)

            if regressed:
                status = "❌ REGRESSED"
                failed_gate = True
                detail = f"- **`{case_id}` — {metric}** (`{b_str}` → `{c_str}`, `{d_str}`)"
                if reason:
                    detail += f": {reason}"
                failure_details.append(detail)
            elif not passed_case:
                status = "❌ FAIL"
                detail = f"- **`{case_id}` — {metric}** (score `{c_str}`)"
                if reason:
                    detail += f": {reason}"
                failure_details.append(detail)
            else:
                status = "✅ PASS"

            lines.append(
                f"| `{case_id}` | {category} | {metric} | {b_str} | {c_str} | {d_str} | {status} |"
            )

    total_cost = sum(x.get("estimated_cost_usd", 0.0) for x in curr.values())
    avg_latency = (
        sum(x.get("latency_ms", 0.0) for x in curr.values()) / len(curr)
        if curr
        else 0.0
    )

    lines.extend([
        "",
        f"**Summary:** {len(curr)} cases | Avg latency: `{avg_latency:.0f} ms` | Est. app cost: `${total_cost:.5f}`",
    ])

    if failure_details:
        lines.extend(["", "### Failure Details & Judge Reasons", *failure_details])

    Path(args.out).write_text("\n".join(lines) + "\n", encoding="utf-8")

    if failed_gate:
        print(f"Quality gate FAILED. Details written to {args.out}")
        sys.exit(1)

    print(f"Quality gate PASSED. Details written to {args.out}")


if __name__ == "__main__":
    main()