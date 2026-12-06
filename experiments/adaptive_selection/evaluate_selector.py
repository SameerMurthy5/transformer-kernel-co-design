"""Reproduce grouped, transfer and known-workload selector experiments."""

from reproduction import require_work_copy

import csv
import json
import random
import statistics
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from kernel_selector import FIXED, STRATEGIES, Workload, choose, eligibility, fit_tree, ranked
from workload_characterization.analyze_benchmarks import read_measurements as read_trace
from workload_characterization.plan_benchmarks import DATASETS, baseline_key


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "selector_results"
OPS = tuple(DATASETS)
FOLDS = 5


@dataclass(slots=True)
class Case:
    id: str
    workload: Workload
    times: dict
    layouts: dict
    weight: int
    phase: str = "synthetic"
    covered: bool = False


def build_case(id_, workload, rows, weight, phase, covered=False):
    times, layouts = {}, {}
    for name, row in rows.items():
        flag = (
            "eligible_mutation" if workload.may_mutate else "eligible_preservation"
        ) if workload.op == "rope" else "eligible"
        if name == "eager":
            flag = "correct"
        if row.get(flag, row.get("eligible")) not in (True, "True") or not row.get("latency_us"):
            continue
        if workload.op == "rope":
            q, k = row.get("q_output_layout"), row.get("k_output_layout")
            layout = q if q == k else "mixed"
            if workload.layout == "both_singleton" and q in ("bhsd", "bshd") and k in ("bhsd", "bshd"):
                layout = "both_singleton"
        elif row.get("output_contiguous") in (True, "True"):
            layout = "contiguous"
        else:
            layout = "strided"
        times[name], layouts[name] = float(row["latency_us"]), layout
    allowed = eligibility(workload, layouts)
    if not any(name != "eager" for name in allowed):
        raise ValueError(f"No validated optimized backend for {id_}")
    return Case(id_, workload, {name: times[name] for name in allowed}, layouts, weight, phase, covered)


def workload_from_spec(spec, may_mutate=None, output_layout=None):
    op, dtype = spec["operator"], spec["dtype"]
    if op == "rope":
        b, hq, s, d = spec["q_shape"]
        hk = spec["k_shape"][1]
        return Workload(
            op, dtype, rows=b * s * (hq + hk), width=d, layout=spec["layout"],
            strides=(tuple(spec["q_stride"]), tuple(spec["k_stride"])), batch=b, sequence=s,
            query_heads=hq, kv_heads=hk, may_mutate=spec["mutation_safe"] if may_mutate is None else may_mutate,
            output_layout=output_layout or "either",
        )
    strided = spec.get("strided")
    return Workload(
        op, dtype, rows=spec["n"], width=spec["width"], casting=spec.get("casting", ""),
        epsilon=spec.get("epsilon", 0), layout="strided" if strided else "contiguous",
        strides=(tuple(strided["shape"]), tuple(strided["stride"])) if strided else (),
        output_layout=output_layout or ("input" if strided else "contiguous"),
    )


def load_cases():
    synthetic = defaultdict(list)
    for op, filename in DATASETS.items():
        groups = defaultdict(dict)
        with (ROOT / "results" / filename).open(newline="") as file:
            for row in csv.DictReader(file):
                groups[baseline_key(op, row)][row["backend"]] = row
        for i, (key, rows) in enumerate(sorted(groups.items()), start=1):
            if op == "rope":
                b, s, hq, hk, d, dtype, layout, q_stride, k_stride = key
                spec = dict(
                    operator=op, dtype=dtype, q_shape=(b, hq, s, d), k_shape=(b, hk, s, d),
                    layout=layout, q_stride=q_stride, k_stride=k_stride, mutation_safe=True,
                )
            else:
                n, w, dtype = key
                spec = dict(operator=op, dtype=dtype, n=n, width=w)
                if op == "rmsnorm":
                    spec.update(casting="llama", epsilon=1e-6)
            for mutate in ((True, False) if op == "rope" else (False,)):
                workload = workload_from_spec(spec, mutate)
                synthetic[op].append(build_case(f"{op}-synthetic-{i:03d}/{mutate}", workload, rows, 1, "synthetic"))
    manifest = json.loads((ROOT / "workload_characterization" / "benchmark_manifest.json").read_text())
    measured, _ = read_trace(manifest)
    trace = defaultdict(list)
    for spec in manifest:
        phases = {key.split("/")[1] for key in spec["frequencies"]}
        phase = next(iter(phases)) if len(phases) == 1 else "mixed"
        for mutate in ((True, False) if spec["operator"] == "rope" else (False,)):
            workload = workload_from_spec(spec, mutate)
            weight = sum(spec["frequencies"].values())
            trace[workload.op].append(build_case(
                f"{spec['id']}/{mutate}", workload, measured[spec["id"]], weight, phase, spec["covered"],
            ))
    return synthetic, trace, manifest


def fit(cases):
    return {c.workload: ranked(c.times) for c in cases}, fit_tree((c.workload, c.times) for c in cases)


def grouped(cases):
    shapes = sorted({case.workload.group() for case in cases})
    random.Random(42).shuffle(shapes)
    fold_of = {key: i % FOLDS for i, key in enumerate(shapes)}
    for fold in range(FOLDS):
        yield (
            fold,
            [case for case in cases if fold_of[case.workload.group()] != fold],
            [case for case in cases if fold_of[case.workload.group()] == fold],
        )


def transfer(synthetic, trace):
    test = [c for c in trace if not c.covered]
    held_out = {c.workload.group() for c in test}
    return [c for c in synthetic if c.workload.group() not in held_out], test


def score(dataset, fold, training, test, strategies=STRATEGIES):
    lookup, tree = fit(training) if "tree" in strategies else ({c.workload: ranked(c.times) for c in training}, None)
    for case in test:
        allowed = tuple(case.times)
        best = min((latency for name, latency in case.times.items() if name != "eager"), default=case.times.get("eager"))
        for strategy in strategies:
            selected, fallback = choose(strategy, case.workload, allowed, lookup=lookup, tree=tree, truth=case.times)
            latency = case.times.get(selected)
            yield dict(
                dataset=dataset, fold=fold, operator=case.workload.op, policy=(
                    "mutation" if case.workload.may_mutate else "preservation"
                ) if case.workload.op == "rope" else "input_preserving",
                id=case.id, phase=case.phase, weight=case.weight, strategy=strategy, selected=selected,
                fallback=fallback, lookup_hit=case.workload in lookup if strategy == "lookup" else "",
                latency_us=latency, oracle_us=best, regret=latency / best if latency is not None else None,
            )


def percentile(values, fraction):
    ordered = sorted(values)
    location = fraction * (len(ordered) - 1)
    lower = int(location)
    return ordered[lower] + (location - lower) * (ordered[min(lower + 1, len(ordered) - 1)] - ordered[lower])


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in ("dataset", "operator", "policy", "strategy"))].append(row)
    totals = {}
    for key, group in sorted(groups.items()):
        scored = [r for r in group if r["regret"] is not None]
        if not scored:
            continue
        regrets = [r["regret"] for r in scored]
        total = sum(r["latency_us"] for r in scored)
        weighted = sum(r["latency_us"] * r["weight"] for r in scored)
        totals[key] = dict(
            dataset=key[0], operator=key[1], policy=key[2], strategy=key[3],
            n=len(group), scored=len(scored), fallback_pct=100 * sum(r["fallback"] for r in group) / len(group),
            weighted_fallback_pct=100 * sum(r["weight"] for r in group if r["fallback"]) / sum(r["weight"] for r in group),
            exact_pct=100 * sum(v == 1 for v in regrets) / len(regrets),
            near_pct=100 * sum(v <= 1.03 for v in regrets) / len(regrets),
            mean_regret=statistics.mean(regrets), median_regret=statistics.median(regrets),
            p95_regret=percentile(regrets, .95), max_regret=max(regrets), total_us=total,
            weighted_us=weighted,
            oracle_headroom_pct=100 * (1 - sum(r["oracle_us"] for r in scored) / total),
            weighted_oracle_headroom_pct=100 * (1 - sum(r["oracle_us"] * r["weight"] for r in scored) / weighted),
        )
    for key, row in totals.items():
        fully_eligible = []
        for name in FIXED:
            baseline = totals.get((*key[:3], name))
            row[f"reduction_vs_{name}_pct"] = (
                100 * (1 - row["total_us"] / baseline["total_us"])
                if baseline and baseline["scored"] == row["scored"] == row["n"] else None
            )
            row[f"weighted_reduction_vs_{name}_pct"] = (
                100 * (1 - row["weighted_us"] / baseline["weighted_us"])
                if baseline and baseline["scored"] == row["scored"] == row["n"] else None
            )
            if baseline and not baseline["fallback_pct"] and baseline["scored"] == baseline["n"]:
                fully_eligible.append(baseline)
        best = min(fully_eligible, key=lambda r: r["total_us"], default=None)
        weighted_best = min(fully_eligible, key=lambda r: r["weighted_us"], default=None)
        row["best_fully_eligible_fixed"] = None if best is None else best["strategy"]
        row["reduction_vs_best_fully_eligible_pct"] = (
            None if best is None else 100 * (1 - row["total_us"] / best["total_us"])
        )
        row["weighted_best_fully_eligible_fixed"] = None if weighted_best is None else weighted_best["strategy"]
        row["weighted_reduction_vs_best_fully_eligible_pct"] = (
            None if weighted_best is None else 100 * (1 - row["weighted_us"] / weighted_best["weighted_us"])
        )
    return list(totals.values())


def write(name, rows):
    OUT.mkdir(exist_ok=True)
    with (OUT / name).open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def main():
    require_work_copy()
    synthetic, trace, _ = load_cases()
    predictions, split_rows = [], []
    for op in OPS:
        for label, cases in (("synthetic", synthetic[op]), ("trace", trace[op])):
            for fold, training, test in grouped(cases):
                assert not {x.workload.group() for x in training} & {x.workload.group() for x in test}
                dataset = f"{label}_grouped"
                split_rows.extend(dict(dataset=dataset, operator=op, fold=fold, id=x.id) for x in test)
                predictions.extend(score(dataset, fold, training, test))
            predictions.extend(score(f"{label}_known", "-", cases, cases, (*FIXED, "lookup", "oracle")))
        training, test = transfer(synthetic[op], trace[op])
        split_rows.extend(dict(dataset="synthetic_to_trace", operator=op, fold="-", id=x.id) for x in test)
        predictions.extend(score("synthetic_to_trace", "-", training, test))
    write("offline_predictions.csv", predictions)
    write("offline_summary.csv", summarize(predictions))
    write("split_membership.csv", split_rows)
    print(f"Evaluated {len(predictions)} predictions over grouped, transfer and known-workload datasets")


if __name__ == "__main__":
    main()
