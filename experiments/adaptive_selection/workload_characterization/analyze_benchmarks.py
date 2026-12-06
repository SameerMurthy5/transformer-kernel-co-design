"""Evaluate new workloads and weight matched measurements by trace invocation counts."""

from reproduction import require_work_copy

import csv
import json
from collections import Counter, defaultdict

from .plan_benchmarks import DATASETS, ROOT, baseline_key, observed_key


FIXED = ("inductor", "liger", "ai_claude")
TIE_THRESHOLD = 0.03


def read_measurements(manifest):
    historical = {}
    for op, filename in DATASETS.items():
        with (ROOT.parent / "results" / filename).open(newline="") as file:
            historical[op] = defaultdict(dict)
            for row in csv.DictReader(file):
                historical[op][baseline_key(op, row)][row["backend"]] = row
    measurements = {}
    new_rows = []
    for op in DATASETS:
        with (ROOT / f"observed_{op}.jsonl").open() as file:
            for line in file:
                row = json.loads(line)
                measurements.setdefault(row["id"], {})[row["backend"]] = row
                new_rows.append(row)
    for spec in manifest:
        id_ = spec["id"]
        if spec["covered"]:
            measurements[id_] = historical[spec["operator"]][observed_key(spec)]
        elif not {"eager", *FIXED} <= measurements.get(id_, {}).keys():
            raise ValueError(f"Missing benchmark rows for {id_}")
    return measurements, new_rows


def eligible_times(rows, preserve):
    eligible = {}
    for name, row in rows.items():
        field = "eligible_preservation" if preserve else "eligible_mutation"
        flag = row.get(field, row.get("eligible"))
        if name != "eager" and flag in (True, "True") and row.get("latency_us"):
            eligible[name] = float(row["latency_us"])
    return eligible


def write_csv(filename, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (ROOT / filename).open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def weightings(spec, preserve):
    label = "preservation" if preserve else "observed_policy"
    for context, count in spec["frequencies"].items():
        model, phase = context.split("/")
        op = spec["operator"]
        yield (label, model, phase, op), count
        yield (label, "all_models", phase, op), count
        yield (label, "all_models", "all_phases", op), count
    if not preserve and not spec["covered"]:
        yield ("new_only_equal_weight", "all_models", "all_phases", spec["operator"]), 1


def main():
    require_work_copy()
    manifest = json.loads((ROOT / "benchmark_manifest.json").read_text())
    measurements, new_rows = read_measurements(manifest)
    write_csv("observed_backend_results.csv", new_rows)
    summaries = defaultdict(Counter)
    cases = []
    for spec in manifest:
        id_, op = spec["id"], spec["operator"]
        rows = measurements[id_]
        for preserve in ((False, True) if op == "rope" else (False,)):
            times = eligible_times(rows, preserve)
            oracle = min(times.values(), default=None)
            old = min((latency for name, latency in times.items() if name != "ai_claude"), default=None)
            ai = times.get("ai_claude")
            overlap = None
            if old is not None and ai is not None and ai < old:
                strongest = [rows[name] for name, latency in times.items() if name != "ai_claude" and latency == old]
                overlap = any(
                    float(rows["ai_claude"]["trial_max_us"]) >= float(row["trial_min_us"])
                    and float(row["trial_max_us"]) >= float(rows["ai_claude"]["trial_min_us"])
                    for row in strongest
                )
            cases.append({
                "id": id_, "operator": op, "source": "original" if spec["covered"] else "trace_expansion",
                "policy": "preservation" if preserve else "observed_policy",
                "oracle_without_claude_us": old, "oracle_with_claude_us": oracle,
                "ai_improves_oracle_by_over_3pct": bool(old is not None and ai is not None and old / ai - 1 > TIE_THRESHOLD),
                "ai_win_trial_range_overlap": overlap,
                "exact_winners": "/".join(name for name, latency in times.items() if latency == oracle),
                "within_3pct": "/".join(
                    name for name, latency in times.items() if latency / oracle - 1 <= TIE_THRESHOLD
                ),
                **{f"{name}_us": latency for name, latency in times.items()},
            })
            for key, count in weightings(spec, preserve):
                totals = summaries[key]
                totals["calls"] += count
                if old is not None:
                    totals["original_oracle_calls"] += count
                    totals["original_oracle_us"] += count * old
                    totals["expanded_oracle_paired_us"] += count * oracle
                if oracle is not None:
                    totals["expanded_oracle_calls"] += count
                    totals["expanded_oracle_us"] += count * oracle
                for name in FIXED:
                    choice = name
                    if name == "liger" and preserve and name not in times and "liger_preserve" in times:
                        choice = "liger_preserve"
                    if choice in times:
                        totals[f"{name}_calls"] += count
                        totals[f"{name}_us"] += count * times[choice]
                        totals[f"{name}_matched_oracle_us"] += count * oracle

    weighted = [
        dict(zip(("policy", "model", "phase", "operator"), key), **totals)
        for key, totals in sorted(summaries.items())
    ]
    write_csv("observed_workload_comparison.csv", cases)
    write_csv("trace_weighted_latency.csv", weighted)
    print(f"Summarized {len(manifest)} unique workloads and {len(new_rows)} newly measured backend rows")
    for row in weighted:
        if row["model"] == "all_models" and row["phase"] == "all_phases":
            print(row)


if __name__ == "__main__":
    main()
