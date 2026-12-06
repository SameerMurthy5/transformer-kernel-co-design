"""Read a completed SwiGLU pilot or sweep and compare eligible backends."""

import argparse
import csv
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from analyze_rmsnorm_ai import compare

TIE_THRESHOLD = 0.03
OPTIMIZED = ("inductor", "liger")


def analyze_claude(workloads):
    candidate = "ai_claude"
    exact = defaultdict(Counter)
    band = defaultdict(Counter)
    ratios = defaultdict(list)
    accuracy = defaultdict(list)
    bandwidth = defaultdict(list)
    coverage = Counter()
    overlapping_wins = Counter()
    previous_total = current_total = 0.0
    compared = 0
    for (dtype, n, width), rows in sorted(workloads.items()):
        eligible = {}
        for name, row in rows.items():
            if row["eligible"] == "True" and row["latency_us"]:
                eligible[name] = float(row["latency_us"])
                coverage[name] += 1
            if row["max_abs_error"]:
                accuracy[dtype, name].append((float(row["max_abs_error"]), float(row["mean_abs_error"]), n * width))
            if row["latency_us"]:
                bandwidth[name].append(6 * n * width / (1000 * float(row["latency_us"])))
            if row.get("failure_stage"):
                print(f"{dtype} {n}×{width} {name}: {row['failure_stage']} {row['failure_detail']}")

        baseline = {name: eligible[name] for name in OPTIMIZED if name in eligible}
        if not baseline:
            continue
        best = min(baseline, key=baseline.get)
        previous = baseline[best]
        ai = eligible.get(candidate)
        previous_total += previous
        current_total += min(previous, ai) if ai is not None else previous
        compared += 1
        if ai is None:
            continue
        ai_row = rows[candidate]
        ai_min, ai_max = float(ai_row["trial_min_us"]), float(ai_row["trial_max_us"])
        for name, latency in (*baseline.items(), ("base_oracle", previous)):
            exact[name][compare(ai, latency, 0)] += 1
            outcome = compare(ai, latency, TIE_THRESHOLD)
            band[name][outcome] += 1
            ratios[name].append(latency / ai)
            if outcome == "win":
                other = rows[best if name == "base_oracle" else name]
                if max(ai_min, float(other["trial_min_us"])) <= min(ai_max, float(other["trial_max_us"])):
                    overlapping_wins[name] += 1
        if ai < previous:
            best_row, ai_row = rows[best], rows[candidate]
            overlap = max(float(row["trial_min_us"]) for row in (best_row, ai_row)) <= min(
                float(row["trial_max_us"]) for row in (best_row, ai_row)
            )
            print(f"Oracle gain {dtype} {n}×{width}: {best} {previous:.3f} → Claude {ai:.3f} µs "
                  f"({100 * (1 - ai / previous):.2f}% lower), trial ranges overlap={overlap}")

    print(f"Eligibility coverage {dict(coverage)} across {len(workloads)} workloads")
    for name in ratios:
        print(f"Claude vs {name}: exact {dict(exact[name])}, 3% band {dict(band[name])}, "
              f"median speedup {statistics.median(ratios[name]):.4f}×")
        print(f"  Wins outside 3% band with overlapping trial ranges: {overlapping_wins[name]}/{band[name]['win']}")
    for (dtype, name), values in sorted(accuracy.items()):
        mean = sum(error * size for _, error, size in values) / sum(size for _, _, size in values)
        print(f"{dtype} {name:<10} max abs error={max(value[0] for value in values):.8f}, "
              f"element-weighted mean abs error={mean:.8f}")
    print("Effective bandwidth in decimal GB/s (two input reads and one output write)")
    for name, rates in bandwidth.items():
        print(f"  {name:<10} median={statistics.median(rates):.1f}, peak={max(rates):.1f}")
    if compared:
        print(f"Oracle total over {compared} workloads: {previous_total:.3f} → {current_total:.3f} µs "
              f"({100 * (1 - current_total / previous_total):.4f}% lower)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true", help="Analyze the three-workload pilot.")
    parser.add_argument("--ai-claude", action="store_true", help="Analyze the four-backend sweep.")
    args = parser.parse_args()
    label = "_ai_claude" if args.ai_claude else ""
    suffix = "_pilot" if args.pilot else ""
    filename = f"swiglu{label}{suffix}.csv"
    path = Path(__file__).parent / "results" / filename
    workloads = defaultdict(dict)
    with path.open(newline="") as file:
        for row in csv.DictReader(file):
            key = (row["dtype"], int(row["N"]), int(row["I"]))
            if row["backend"] in workloads[key]:
                raise ValueError(f"Duplicate row for {key}, {row['backend']}")
            workloads[key][row["backend"]] = row

    expected = 3 if args.pilot else 32
    backends = {"eager", *OPTIMIZED}
    if args.ai_claude:
        backends.add("ai_claude")
    if len(workloads) != expected or any(set(rows) != backends for rows in workloads.values()):
        raise ValueError(f"Expected {expected} workloads with {len(backends)} backend rows each")
    if args.ai_claude:
        analyze_claude(workloads)
        return

    exact_wins = defaultdict(Counter)
    band_wins = defaultdict(Counter)
    coverage = Counter()
    paired = []
    print("dtype     tokens     width    Inductor µs     Liger µs   winner (3% band)")
    for (dtype, n, width), rows in sorted(workloads.items()):
        eligible = {
            name: float(rows[name]["latency_us"])
            for name in OPTIMIZED
            if rows[name]["eligible"] == "True" and rows[name]["latency_us"]
        }
        coverage.update(eligible.keys())
        if len(eligible) == 2:
            ind, liger = (eligible[name] for name in OPTIMIZED)
            exact = "tie" if ind == liger else min(eligible, key=eligible.get)
            winner = "near-tie" if max(ind, liger) / min(ind, liger) - 1 <= TIE_THRESHOLD else exact
            exact_wins[dtype][exact] += 1
            band_wins[dtype][winner] += 1
            paired.append((ind, liger))
        else:
            winner = next(iter(eligible), "none")
            exact_wins[dtype][f"only {winner}" if eligible else winner] += 1
            band_wins[dtype][f"only {winner}" if eligible else winner] += 1
        display = [f"{eligible[name]:.3f}" if name in eligible else "—" for name in OPTIMIZED]
        print(f"{dtype:<6} {n:>9} {width:>9} {display[0]:>14} {display[1]:>12}   {winner}")

    for dtype in sorted(exact_wins):
        print(f"{dtype} exact wins {dict(exact_wins[dtype])}")
        print(f"{dtype} wins with near-ties {dict(band_wins[dtype])}")
    print(f"Eligibility coverage {dict(coverage)} across {len(workloads)} workloads")
    if not paired:
        print("Oracle comparison requires workloads where both optimized backends are eligible.")
        return

    oracle = [min(ind, liger) for ind, liger in paired]
    oracle_total = sum(oracle)
    print(f"Oracle total {oracle_total:.3f} µs over {len(paired)} workloads with both backends eligible")
    for name, latencies in zip(OPTIMIZED, zip(*paired)):
        total = sum(latencies)
        mean_regret = statistics.mean(latency / best for latency, best in zip(latencies, oracle))
        print(f"Always {name}: {total:.3f} µs, mean regret {mean_regret:.6f}, "
              f"oracle latency reduction {100 * (1 - oracle_total / total):.4f}%")


if __name__ == "__main__":
    main()
