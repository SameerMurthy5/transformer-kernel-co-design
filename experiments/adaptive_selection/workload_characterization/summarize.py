"""Summarize observed operator frequencies, workload shapes, and attention layouts."""

from reproduction import require_work_copy

import csv
import json
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parent
CONTEXT = ("model", "model_dtype", "phase", "batch", "prompt_length", "step")


def write_table(name, fields, counts):
    with (ROOT / name).open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow((*fields, "calls"))
        writer.writerows((*key, count) for key, count in sorted(counts.items()))


def main():
    require_work_copy()
    with (ROOT / "invocations.jsonl").open() as file:
        events = [json.loads(line) for line in file]
    frequencies, workloads, layout_pairs = Counter(), Counter(), Counter()
    steps = {(tuple(event[key] for key in CONTEXT)) for event in events}
    attention = {
        (*[event[key] for key in CONTEXT], event["module"]): event
        for event in events if event["operator"] == "sdpa"
    }
    for event in events:
        model, phase, operator = (event[key] for key in ("model", "phase", "operator"))
        frequencies[model, phase, operator] += 1
        if operator == "sdpa":
            continue
        if operator == "rope":
            batch, heads, length, width = event["q"]["shape"]
            signature = f"B={batch}, S={length}, HQ={heads}, HKV={event['kv_heads']}, D={width}"
            layout = f"Q={event['q']['layout']}, K={event['k']['layout']}"
            downstream = attention[(*[event[key] for key in CONTEXT], event["module"])]
            layout_pairs[
                model, phase, event.get("layer_type") or "full_attention",
                event["q"]["layout"], event["k"]["layout"], event["q_out"]["layout"], event["k_out"]["layout"],
                downstream["q"]["layout"], downstream["k"]["layout"], event["mutation_safety"],
            ] += 1
        elif operator == "rmsnorm":
            signature = f"N={event['token_count']}, H={event['hidden_dim']}, row={event['row_kind']}"
            layout = "contiguous" if event["input"]["contiguous"] else "strided"
        else:
            signature = f"N={event['token_count']}, I={event['intermediate_dim']}"
            layout = "contiguous" if event["gate"]["contiguous"] and event["up"]["contiguous"] else "strided"
        workloads[model, phase, operator, event["model_dtype"], signature, layout, event["synthetic_grid_match"]] += 1
    write_table("operator_calls.csv", ("model", "phase", "operator"), frequencies)
    write_table(
        "workload_signatures.csv",
        ("model", "phase", "operator", "dtype", "signature", "layout", "synthetic_grid_match"),
        workloads,
    )
    write_table(
        "rope_attention_layouts.csv",
        ("model", "phase", "attention_type", "rope_q", "rope_k", "rope_q_out", "rope_k_out",
         "sdpa_q", "sdpa_k", "mutation_safety"),
        layout_pairs,
    )
    print(f"Summarized {len(events)} observations from {len(steps)} forwards.")


if __name__ == "__main__":
    main()
