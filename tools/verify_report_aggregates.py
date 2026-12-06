"""Recompute selected headline report aggregates from immutable archived tables."""

import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import median


ROOT = Path(__file__).resolve().parents[1] / "experiments/adaptive_selection"


def rows(name):
    with (ROOT / name).open(newline="") as file:
        return list(csv.DictReader(file))


def reduction(baseline, result):
    return 100 * (1 - result / baseline)


def verify(label, actual, reported, digits):
    print(f"{label}: {actual:.{digits}f}")
    if round(actual, digits) != reported:
        raise ValueError(f"{label}: expected {reported}, got {actual}")


def workloads(records, fields):
    groups = defaultdict(list)
    for record in records:
        groups[tuple(record[field] for field in fields)].append(record)
    return groups


def eligible_latency(group, flag):
    return {r["backend"]: float(r["latency_us"]) for r in group
            if r[flag] == "True" and r["latency_us"] and r["backend"] != "eager"}


def main():
    synthetic = (
        ("rmsnorm", "rmsnorm_ai_claude", ("N", "H", "dtype"), 32, 128,
         {"eligible": (0.091, 3)}),
        ("swiglu", "swiglu_ai_claude", ("N", "I", "dtype"), 32, 128,
         {"eligible": (0.015, 3)}),
        ("rope", "rope_layout_direct_ai_claude", ("B", "S", "H_Q", "H_KV", "D", "dtype", "layout"),
         192, 864, {"eligible_mutation": (19.0, 1), "eligible_preservation": (19.8, 1)}),
    )
    for op, file, fields, count, record_count, policies in synthetic:
        records = rows(f"results/{file}.csv")
        groups = workloads(records, fields)
        verify(f"{op} workload count", len(groups), count, 0)
        verify(f"{op} record count", len(records), record_count, 0)
        for policy, (expected, digits) in policies.items():
            eligible = [eligible_latency(group, policy) for group in groups.values()]
            before = sum(min(t for b, t in case.items() if b != "ai_claude") for case in eligible)
            after = sum(min(case.values()) for case in eligible)
            verify(f"{op} {policy} incremental Claude reduction (%)", reduction(before, after), expected, digits)
            if op == "rope" and policy == "eligible_mutation":
                for layout, expected_layout in (("bhsd", 50.94), ("bshd", 0.03)):
                    cases = [case for key, case in zip(groups, eligible) if key[-1] == layout]
                    verify(f"RoPE {layout} vs raw Liger (%)",
                           reduction(sum(case["liger"] for case in cases), sum(min(case.values()) for case in cases)),
                           expected_layout, 2)

    trace = [r for r in rows("workload_characterization/trace_weighted_latency.csv")
             if r["model"] == "all_models" and r["phase"] == "all_phases"
             and r["policy"] != "new_only_equal_weight"]
    expected_trace = {"rmsnorm": (648, .28, 1.67), "swiglu": (96, .80, .61),
                      "mutation": (144, 0.00, 0.00), "preservation": (144, 15.10, 0.00)}
    if len(trace) != 4:
        raise ValueError(f"Expected four trace comparisons, found {len(trace)}")
    for r in trace:
        key = ("mutation" if r["policy"] == "observed_policy" else "preservation") if r["operator"] == "rope" else r["operator"]
        calls, incremental, headroom = expected_trace[key]
        verify(f"{key} calls", int(r["calls"]), calls, 0)
        verify(f"{key} trace-weighted incremental Claude reduction (%)",
               reduction(float(r["original_oracle_us"]), float(r["expanded_oracle_paired_us"])), incremental, 2)
        fixed = min(float(r[f"{b}_us"]) for b in ("inductor", "liger", "ai_claude")
                    if int(r[f"{b}_calls"]) == calls)
        verify(f"{key} trace-weighted oracle headroom (%)",
               reduction(fixed, float(r["expanded_oracle_us"])), headroom, 2)

    manifest = json.loads((ROOT / "workload_characterization/benchmark_manifest.json").read_text())
    verify("unique trace contracts", len(manifest), 136, 0)
    verify("new trace contracts", sum(not case["covered"] for case in manifest), 124, 0)
    verify("new trace benchmark rows",
           len(rows("workload_characterization/observed_backend_results.csv")), 528, 0)
    shape = next(case for case in manifest if case["operator"] == "swiglu"
                 and (case["n"], case["width"], case["dtype"]) == (2, 14336, "fp16"))
    decode_case = {r["backend"]: float(r["latency_us"])
                   for r in rows("workload_characterization/observed_backend_results.csv")
                   if r["id"] == shape["id"] and r["backend"] != "eager"}
    verify("trace SwiGLU decode reduction vs Liger (%)",
           reduction(decode_case["liger"], decode_case["ai_claude"]), 37.6, 1)

    selector = rows("selector_results/offline_summary.csv")
    expected_transfer = {"rmsnorm": 17.42, "swiglu": 4.07, "rope": 7.83}
    for op, expected in expected_transfer.items():
        row = next(r for r in selector if r["dataset"] == "synthetic_to_trace"
                   and r["operator"] == op and r["strategy"] == "tree"
                   and r["policy"] != "preservation")
        verify(f"{op} transfer tree latency increase (%)",
               -float(row["weighted_reduction_vs_best_fully_eligible_pct"]), expected, 2)

    runtime = rows("selector_results/runtime_summary.csv")
    for op, expected in (("rmsnorm", 3.12), ("swiglu", 3.35), ("rope", 6.64)):
        verify(f"{op} cached heuristic overhead (µs)", median(
            float(r["same_backend_overhead_us"]) for r in runtime
            if r["operator"] == op and r["variant"] == "heuristic_cached"), expected, 2)
    adaptive = [r for r in runtime if not r["variant"].startswith("direct_")]
    verify("runtime cases", len({r["case"] for r in adaptive}), 10, 0)
    verify("adaptive runtime rows beating the best direct call",
           sum(float(r["net_reduction_pct"]) > 0 for r in adaptive), 0, 0)

    kernel = {r["backend"]: r for r in rows("results/profiling/rope_ncu/kernels.csv")
              if r["workload"] == "large" and r["layout"] == "bhsd"
              and r["backend"] in {"ai_claude", "inductor"}}
    ind, ai = kernel["inductor"], kernel["ai_claude"]
    def dram(r):
        return float(r["dram_read_bytes"]) + float(r["dram_write_bytes"])

    verify("large BHSD RoPE reduction in DRAM traffic (%)", reduction(dram(ind), dram(ai)), 32.2, 1)
    verify("large BHSD RoPE reduction in replay duration (%)",
           reduction(float(ind["duration_us"]), float(ai["duration_us"])), 33.1, 1)

    rms = next(r for r in rows("results/profiling/rmsnorm/ncu_kernels.csv")
               if r["workload"] == "large" and r["backend"] == "inductor")
    verify("large Inductor RMSNorm load-sector volume (MB)", float(rms["global_load_sectors"]) * 32e-6, 402.51, 2)

    decode = [r for r in rows("results/profiling/swiglu/nsys_comparison.csv") if r["workload"] == "decode"]
    latency = {r["backend"]: float(r["gpu_us"]) for r in decode}
    for backend in ("inductor", "ai_claude"):
        verify(f"SwiGLU decode Systems speedup vs Liger ({backend})",
               latency["liger"] / latency[backend], 2.42, 2)


if __name__ == "__main__":
    main()
