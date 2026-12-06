"""Compare Claude RoPE against the original backends under both mutation policies."""

import argparse
import csv
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from analyze_rmsnorm_ai import compare


TIE_THRESHOLD = 0.03
CANDIDATE = "ai_claude"
WORKLOAD_FIELDS = ("B", "S", "H_Q", "H_KV", "D", "dtype", "layout")


def load_workloads(pilot):
    suffix = "_pilot" if pilot else ""
    path = Path(__file__).parent / "results" / f"rope_layout_direct_ai_claude{suffix}.csv"
    workloads = defaultdict(dict)
    with path.open(newline="") as file:
        for row in csv.DictReader(file):
            key = tuple(row[field] for field in WORKLOAD_FIELDS)
            if row["backend"] in workloads[key]:
                raise ValueError(f"Duplicate backend for {key}")
            workloads[key][row["backend"]] = row
    expected = 6 if pilot else 192
    if len(workloads) != expected or sum(map(len, workloads.values())) != expected * 9 // 2:
        raise ValueError(f"Expected a completed {expected}-workload sweep")
    return workloads


def report_validation(workloads):
    outcomes = Counter()
    errors = defaultdict(list)
    for key, backends in workloads.items():
        b, s, h_q, h_kv, d = map(int, key[:5])
        dtype, layout = key[-2:]
        for name, row in backends.items():
            outcomes[layout, name, row["correct"], row["eligible_mutation"], row["eligible_preservation"]] += 1
            if row["failure_stage"] and not (name == "eager" and row["failure_stage"] == "fp32_correctness"):
                print(f"{key} {name}: {row['failure_stage']} {row['failure_detail']}")
            for tensor, heads in (("q", h_q), ("k", h_kv)):
                if row[f"{tensor}_max_abs_error"]:
                    errors[dtype, name].append((
                        float(row[f"{tensor}_max_abs_error"]),
                        float(row[f"{tensor}_mean_abs_error"]),
                        b * s * heads * d,
                    ))
    print("Validation (layout, backend, FP32 correct, mutation eligible, preservation eligible):")
    for key, count in sorted(outcomes.items()):
        print(*key, count)
    print("FP32 error over Q/K combined:")
    for (dtype, name), values in sorted(errors.items()):
        mean = sum(error * size for _, error, size in values) / sum(size for _, _, size in values)
        print(f"  {dtype} {name:>14}: max={max(v[0] for v in values):.8f}, element-weighted MAE={mean:.8f}")


def ranges_overlap(first, second):
    return max(float(row["trial_min_us"]) for row in (first, second)) <= min(
        float(row["trial_max_us"]) for row in (first, second)
    )


def report_policy(workloads, policy):
    print(f"\nPolicy {policy}")
    overall = Counter()
    regrets = []
    for layout in ("bhsd", "bshd"):
        exact, band, overlaps = defaultdict(Counter), defaultdict(Counter), Counter()
        exact_winners, band_winners = Counter(), Counter()
        ratios = defaultdict(list)
        totals = Counter()
        heuristic_misses = 0
        for key, rows in workloads.items():
            if key[-1] != layout:
                continue
            eligible = {
                name: float(row["latency_us"])
                for name, row in rows.items() if row[policy] == "True" and row["latency_us"]
            }
            original = {name: latency for name, latency in eligible.items() if name != CANDIDATE}
            if not original:
                print(f"  No original eligible backend for {key}")
                continue
            best = min(original, key=original.get)
            old = original[best]
            new = min(eligible.values())
            preference = "liger" if layout == "bshd" and policy == "eligible_mutation" else "inductor"
            heuristic = original.get(preference, old)
            claude_preferred = layout == "bhsd" or policy == "eligible_preservation"
            updated = eligible.get(CANDIDATE, heuristic) if claude_preferred else heuristic
            totals.update({
                "old oracle": old, "new oracle": new, "heuristic": heuristic, "updated layout rule": updated,
            })
            regrets.append(heuristic / new)
            heuristic_misses += int(heuristic > new)
            exact_winners["/".join(sorted(name for name, latency in eligible.items() if latency == new))] += 1
            band_winners["/".join(sorted(
                name for name, latency in eligible.items() if latency / new - 1 <= TIE_THRESHOLD
            ))] += 1
            ai = eligible.get(CANDIDATE)
            if ai is None:
                continue
            for opponent, latency in (*original.items(), ("original oracle", old)):
                exact[opponent][compare(ai, latency, 0)] += 1
                outcome = compare(ai, latency, TIE_THRESHOLD)
                band[opponent][outcome] += 1
                ratios[opponent].append(latency / ai)
                if outcome == "win":
                    overlaps[opponent] += int(ranges_overlap(rows[CANDIDATE], rows[best if opponent == "original oracle" else opponent]))
            if compare(ai, old, TIE_THRESHOLD) == "win":
                print(f"  >3% oracle gain {key}: {best} {old:.3f} → Claude {ai:.3f} µs, "
                      f"overlap={ranges_overlap(rows[CANDIDATE], rows[best])}")
        print(f"  {layout} totals {dict(totals)}, heuristic misses {heuristic_misses}")
        print(f"    Exact fastest sets {dict(exact_winners)}")
        print(f"    Within 3% of fastest {dict(band_winners)}")
        for opponent, values in ratios.items():
            print(f"    Claude vs {opponent}: {statistics.median(values):.4f}× median speedup, "
                  f"exact {dict(exact[opponent])}, 3% {dict(band[opponent])}, "
                  f"overlapping wins {overlaps[opponent]}/{band[opponent]['win']}")
        overall.update(totals)
    old, new = overall["old oracle"], overall["new oracle"]
    if old:
        print(f"  Oracle total {old:.3f} → {new:.3f} µs ({100 * (1 - new / old):.4f}% lower)")
        print(f"  Heuristic total {overall['heuristic']:.3f} µs ({overall['heuristic'] / new:.6f}× oracle), "
              f"mean regret {statistics.mean(regrets):.6f}")
        print(f"  Updated layout rule {overall['updated layout rule']:.3f} µs "
              f"({overall['updated layout rule'] / new:.6f}× oracle)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true", help="Analyze the three-shape pilot.")
    workloads = load_workloads(parser.parse_args().pilot)
    report_validation(workloads)
    for policy in ("eligible_mutation", "eligible_preservation"):
        report_policy(workloads, policy)


if __name__ == "__main__":
    main()
