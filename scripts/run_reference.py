"""Teacher-force served continuations against the pinned HF BF16 reference.

This is the gate the grader applies: every emitted token is scored against the
reference's arg-max on the prefix the server actually produced.  The reference
model and this engine cannot share one H100, so this runs as its own job on
records captured from a serving pass.
"""

from __future__ import annotations

import time


def run(checkpoint: str, revision: str, records: list[dict]) -> dict:
    from pathlib import Path

    from reference import HFReference

    started = time.time()
    reference = HFReference(Path(checkpoint), revision, "cuda:0")
    load_seconds = time.time() - started

    rows = []
    total_tokens = total_mismatches = 0
    worst = 0.0
    worst_id = None
    text_failures = []
    # Shortest prompts first so partial progress is informative if this is cut
    # short, and so the log shows where time goes.
    records = sorted(records, key=lambda r: len(r.get("prompt_token_ids") or []))
    for position, record in enumerate(records):
        tick = time.time()
        prompt = tuple(record["prompt_token_ids"])
        output = tuple(record["token_ids"])
        if not output:
            rows.append({"id": record["id"], "error": "empty output"})
            continue
        mismatches = reference.mismatches(prompt, output)
        rows.append({"id": record["id"], "category": record.get("category"),
                     "tokens": len(output), "mismatches": mismatches,
                     "rate": mismatches / len(output)})
        print(f"[{position + 1}/{len(records)}] {record['id']} prompt={len(prompt)} "
              f"out={len(output)} mismatches={mismatches} "
              f"{time.time() - tick:.1f}s", flush=True)
        total_tokens += len(output)
        total_mismatches += mismatches
        if len(output) >= 50 and mismatches / len(output) > worst:
            worst = mismatches / len(output)
            worst_id = record["id"]
        if "text" in record:
            visible = output[:-1] if record.get("finish_reason") == "stop" else output
            decoded = reference.decode(prompt, visible)
            if decoded != record["text"]:
                text_failures.append({"id": record["id"], "served": record["text"][:200],
                                      "decoded": decoded[:200]})
    return {
        "reference_runtime": reference.runtime,
        "reference_load_seconds": round(load_seconds, 1),
        "requests": rows,
        "total_tokens": total_tokens,
        "mismatch_rate": total_mismatches / total_tokens if total_tokens else None,
        "worst_eligible_request_rate": worst,
        "worst_eligible_request": worst_id,
        "eligible_requests": sum(1 for r in rows if r.get("tokens", 0) >= 50),
        "text_failures": text_failures,
        "limits": {"max_mismatch_rate": 0.005, "max_request_mismatch_rate": 0.10},
        "passes": (total_tokens > 0 and not text_failures
                   and total_mismatches / total_tokens <= 0.005 and worst <= 0.10),
    }
