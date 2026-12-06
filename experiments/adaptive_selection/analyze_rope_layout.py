"""Summarize a completed RoPE layout sweep and plot backend latency ratios."""

from reproduction import require_work_copy

import argparse
import csv
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from sweep_rope_layout import TIE_THRESHOLD


RESULTS = Path(__file__).parent / "results"
WORKLOAD_FIELDS = ("B", "S", "H_Q", "H_KV", "D", "dtype")


def load_workloads(timer):
    workloads = defaultdict(dict)
    with (RESULTS / f"rope_layout_{timer}.csv").open(newline="") as file:
        for row in csv.DictReader(file):
            workload = tuple(int(row[key]) for key in WORKLOAD_FIELDS[:-1]) + (row["dtype"],)
            backends = workloads[workload + (row["layout"],)]
            if row["backend"] in backends:
                raise ValueError(f"Duplicate backend for {workload}, {row['layout']}")
            backends[row["backend"]] = row
    if len(workloads) != 192 or sum(map(len, workloads.values())) != 672:
        raise ValueError("Expected a completed 192-workload sweep with 672 rows")
    return workloads


def summarize(workloads, policy):
    ind_eligible = {}
    liger_eligible = {}
    speedups = {}
    winners = defaultdict(Counter)
    overlapping_ranges = Counter()
    totals = Counter()
    regrets = defaultdict(list)

    for workload, backends in workloads.items():
        layout = workload[-1]
        eligible = {
            name: float(row["latency_us"])
            for name, row in backends.items()
            if row[policy] == "True"
        }
        ind_eligible[workload] = "inductor" in eligible
        liger = min(
            (name for name in eligible if name.startswith("liger")),
            key=eligible.get,
            default=None,
        )
        liger_eligible[workload] = liger is not None
        if not eligible:
            raise ValueError(f"No eligible backends for {policy}, {workload}")
        oracle = min(eligible.values())
        inductor_latency = eligible.get("inductor")
        liger_latency = eligible.get(liger)
        if inductor_latency is not None and liger_latency is not None:
            ratio = inductor_latency / liger_latency
            speedups[workload] = ratio
            exact = "tie" if ratio == 1 else "liger" if ratio > 1 else "inductor"
            within_band = max(ratio, 1 / ratio) - 1 <= TIE_THRESHOLD
            winners[layout][exact, "exact"] += 1
            winners[layout]["near-tie" if within_band else exact, "with band"] += 1
            pair = (backends["inductor"], backends[liger])
            if max(float(row["trial_min_us"]) for row in pair) <= min(
                float(row["trial_max_us"]) for row in pair
            ):
                overlapping_ranges[layout] += 1

        # A fixed family uses the other family if its preferred candidate is ineligible.
        strategies = {
            "always_inductor": inductor_latency or liger_latency,
            "always_liger_family": liger_latency or inductor_latency,
            "layout_heuristic": (
                (liger_latency or inductor_latency)
                if policy == "eligible_mutation" and layout == "bshd"
                else (inductor_latency or liger_latency)
            ),
            "oracle": oracle,
        }
        totals.update(strategies)
        for name, latency in strategies.items():
            regrets[name].append(latency / oracle)

    print(f"\n{policy}")
    print(f"  Coverage: Inductor {sum(ind_eligible.values())}, Liger family {sum(liger_eligible.values())}")
    for layout in sorted(winners):
        for grouping in ("exact", "with band"):
            counts = {name: count for (name, group), count in winners[layout].items() if group == grouping}
            print(f"  {layout} {grouping}: {counts}")
        print(f"  {layout} overlapping trial ranges: {overlapping_ranges[layout]}")

    paired = [(ratio, speedups[key[:-1] + ("bshd",)]) for key, ratio in speedups.items()
              if key[-1] == "bhsd" and key[:-1] + ("bshd",) in speedups]
    print(f"  Inductor BHSD to Liger BSHD crossovers: {sum(a < 1 < b for a, b in paired)} exact")
    print(f"  Inductor BHSD to Liger BSHD crossovers: "
          f"{sum(a < 1 / (1 + TIE_THRESHOLD) and b > 1 + TIE_THRESHOLD for a, b in paired)} outside band")

    for name, total in totals.items():
        print(
            f"  {name:<22} total={total:>10.3f} us  "
            f"mean regret={statistics.mean(regrets[name]):.6f}  "
            f"aggregate regret={total / totals['oracle']:.6f}  "
            f"oracle savings={100 * (1 - totals['oracle'] / total):.4f}%"
        )
    return speedups


def plot_ratios(speedups, policy, timer):
    seq_lengths = sorted({workload[1] for workload in speedups})
    head_shapes = sorted({workload[2:5] for workload in speedups})
    panels = sorted({(workload[0], workload[5]) for workload in speedups})
    bound = max(abs(math.log2(ratio)) for ratio in speedups.values())
    titles = {"eligible_mutation": "Mutation permitted", "eligible_preservation": "Input preservation required"}
    figure, axes = plt.subplots(len(panels), 2, figsize=(10, 12), layout="constrained")
    for (batch, dtype), axis_row in zip(panels, axes):
        for layout, axis in zip(("bhsd", "bshd"), axis_row):
            ratios = np.array([
                [speedups.get((batch, seq, h_q, h_kv, d, dtype, layout), np.nan) for seq in seq_lengths]
                for h_q, h_kv, d in head_shapes
            ])
            image = axis.imshow(np.log2(ratios), cmap="RdBu", vmin=-bound, vmax=bound, aspect="auto")
            axis.set_title(f"{layout.upper()} storage, B={batch}, {dtype.upper()}")
            axis.set_xticks(range(len(seq_lengths)), seq_lengths)
            axis.set_yticks(range(len(head_shapes)), [f"{q}/{kv}, {d}" for q, kv, d in head_shapes])
            axis.set_xlabel("Sequence length")
            axis.set_ylabel("Q/KV heads, head dimension")
            for (i, j), ratio in np.ndenumerate(ratios):
                if np.isfinite(ratio):
                    color = "white" if abs(math.log2(ratio)) > bound * 0.65 else "black"
                    axis.text(j, i, f"{ratio:.2f}", ha="center", va="center", color=color, fontsize=8)
    bar = figure.colorbar(image, ax=axes, shrink=0.8)
    ticks = np.linspace(-bound, bound, 5)
    bar.set_ticks(ticks, labels=[f"{2**tick:.2f}×" for tick in ticks])
    bar.set_label("Inductor latency / fastest eligible Liger latency")
    method = "CUDA graphs" if timer == "graph" else "Triton do_bench"
    figure.suptitle(f"RoPE forward on RTX 3090 with {method}\n{titles[policy]}")
    output = RESULTS / "plots"
    output.mkdir(exist_ok=True)
    figure.savefig(output / f"rope_{timer}_{policy}_heatmap.png", dpi=180)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph", action="store_true", help="Analyze the graph timing ablation.")
    timer = "graph" if parser.parse_args().graph else "direct"
    require_work_copy()
    workloads = load_workloads(timer)
    rows = [row for backends in workloads.values() for row in backends.values()]
    print(f"{len(workloads)} layout workloads, {len(rows)} backend rows")
    print("Fresh-input FP32 validation (backend, correct):")
    print(Counter((row["backend"], row["correct"]) for row in rows))
    if timer == "graph":
        print("Replay validation (initial FP32, final FP32, semantics):")
        print(Counter(
            (row["backend"], row["graph_initial_correct"], row["graph_final_correct"], row["graph_semantics_match"])
            for row in rows
        ))
    spreads = defaultdict(list)
    for row in rows:
        if row["latency_us"]:
            spread = float(row["trial_max_us"]) - float(row["trial_min_us"])
            spreads[row["backend"]].append(100 * spread / float(row["latency_us"]))
    print("Relative trial range as percent of median:")
    for backend, values in sorted(spreads.items()):
        print(f"  {backend:<16} p50={np.median(values):.3f}% p95={np.percentile(values, 95):.3f}% "
              f"max={max(values):.3f}%")

    for policy in ("eligible_mutation", "eligible_preservation"):
        ratios = summarize(workloads, policy)
        plot_ratios(ratios, policy, timer)


if __name__ == "__main__":
    main()
