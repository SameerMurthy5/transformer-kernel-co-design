"""Analyze correctness, relative latency, and oracle gains for Claude RMSNorm."""

import argparse
import csv
import statistics
from collections import Counter, defaultdict
from pathlib import Path


TIE_THRESHOLD = 0.03
BASELINE = ("inductor", "liger")
CANDIDATE = "ai_claude"
BACKENDS = ("eager", *BASELINE, CANDIDATE)


def compare(candidate, baseline, band):
    if max(candidate, baseline) / min(candidate, baseline) - 1 <= band:
        return "tie"
    return "win" if candidate < baseline else "loss"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true", help="Analyze the three-workload pilot.")
    suffix = "_pilot" if parser.parse_args().pilot else ""
    path = Path(__file__).parent / "results" / f"rmsnorm_ai_claude{suffix}.csv"
    workloads = defaultdict(dict)
    with path.open(newline="") as file:
        for row in csv.DictReader(file):
            key = (row["dtype"], int(row["N"]), int(row["H"]))
            if row["backend"] in workloads[key]:
                raise ValueError(f"Duplicate backend row for {key}")
            workloads[key][row["backend"]] = row
    expected = 3 if suffix else 32
    if len(workloads) != expected or any(set(rows) != set(BACKENDS) for rows in workloads.values()):
        raise ValueError(f"Expected {expected} workloads with four backend rows each")

    exact_counts = defaultdict(Counter)
    band_counts = defaultdict(Counter)
    paired_ratios = defaultdict(list)
    accuracy = defaultdict(list)
    base_oracle = []
    extended_oracle = []
    missed_baselines = 0
    print("dtype       N      H  Inductor µs    Liger µs   Claude µs   Oracle savings")
    for key, rows in sorted(workloads.items()):
        dtype, n, h = key
        latencies = {}
        for name, row in rows.items():
            if row["eligible"] == "True":
                latencies[name] = float(row["latency_us"])
            if row["max_abs_error"]:
                accuracy[dtype, name].append((float(row["max_abs_error"]), float(row["mean_abs_error"]), n * h))
            if row["failure_stage"]:
                print(f"  {key} {name}: {row['failure_stage']} {row['failure_detail']}")
        previous = min((latencies[name] for name in BASELINE if name in latencies), default=None)
        ai = latencies.get(CANDIDATE)
        for name in (*BASELINE, "base_oracle"):
            baseline = previous if name == "base_oracle" else latencies.get(name)
            if baseline is not None and ai is not None:
                exact_counts[name][compare(ai, baseline, 0)] += 1
                band_counts[name][compare(ai, baseline, TIE_THRESHOLD)] += 1
                paired_ratios[name].append(baseline / ai)
        saving = "—"
        if previous is not None:
            current = min(latencies.values())
            base_oracle.append(previous)
            extended_oracle.append(current)
            saving = f"{100 * (1 - current / previous):.2f}%"
        else:
            missed_baselines += 1
        times = [f"{latencies[name]:.3f}" if name in latencies else "—" for name in (*BASELINE, CANDIDATE)]
        print(f"{dtype:<6} {n:>6} {h:>6} {times[0]:>12} {times[1]:>11} {times[2]:>11}   {saving}")

    for name, ratios in paired_ratios.items():
        print(f"Claude vs {name}, {len(ratios)} paired workloads, median speedup {statistics.median(ratios):.4f}×")
        print(f"  Exact {dict(exact_counts[name])}, 3% band {dict(band_counts[name])}")
    for (dtype, name), values in sorted(accuracy.items()):
        max_error = max(max_abs for max_abs, _, _ in values)
        mean_error = sum(mean * count for _, mean, count in values) / sum(count for _, _, count in values)
        print(f"{dtype} {name:<10} max abs error={max_error:.8f}, element-weighted mean abs error={mean_error:.8f}")
    if base_oracle:
        before, after = sum(base_oracle), sum(extended_oracle)
        print(f"Oracle total over {len(base_oracle)} workloads: {before:.3f} → {after:.3f} µs")
        print(f"Oracle latency reduction {100 * (1 - after / before):.4f}%, "
              f"sum savings {before - after:.3f} µs")
    if missed_baselines:
        print(f"No eligible original optimized backend on {missed_baselines} workloads.")


if __name__ == "__main__":
    main()
