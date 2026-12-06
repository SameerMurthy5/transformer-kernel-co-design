"""Time real dispatch, selection stages and direct backend calls on the RTX 3090."""

from reproduction import require_work_copy

import argparse
import csv
import random
import statistics
from collections import defaultdict
from time import perf_counter_ns

import torch

from benchmark_rope_layout import rope_liger_preserve
from evaluate_selector import OUT, fit, load_cases, percentile, transfer, workload_from_spec, write
from kernel_selector import FIXED, Dispatcher, ranked, rope_layout
from workload_characterization.benchmark_observed import rmsnorm_cases, rope_cases, swiglu_cases


def runtime_specs(manifest, synthetic):
    # Representative prefill and decode, a strided norm, and a synthetic BHSD contrast.
    picks = (
        ("rmsnorm", "qwen3/decode", 16, 128, "fp16"),
        ("rmsnorm", "llama/prefill", 2048, 4096, "bf16"),
        ("rmsnorm", "gemma3_text/prefill", 1024, 256, "bf16"),
        ("swiglu", "llama/decode", 2, 14336, "fp16"),
        ("swiglu", "qwen3/prefill", 2048, 3072, "bf16"),
    )
    for op, context, rows, width, dtype in picks:
        spec = next(
            s for s in manifest if s["operator"] == op and context in s["frequencies"]
            and (s["n"], s["width"], s["dtype"]) == (rows, width, dtype)
        )
        yield f"{op}_{context.replace('/', '_')}_{rows}x{width}", spec, False
    for shape, label in (((4, 8, 1, 256), "decode"), ((4, 8, 512, 256), "prefill")):
        spec = next(s for s in manifest if s.get("q_shape") == list(shape) and s["dtype"] == "bf16")
        for mutate in (True, False):
            yield f"rope_gemma_{label}_{'mutation' if mutate else 'preservation'}", spec, mutate
    case = next(
        c for c in synthetic["rope"] if c.workload.group() == (4, 8192, 32, 32, 128)
        and c.workload.layout == "bhsd" and c.workload.dtype == "bf16" and c.workload.may_mutate
    )
    w = case.workload
    yield "rope_synthetic_bhsd_large", dict(
        id=case.id, operator="rope", dtype=w.dtype, q_shape=(w.batch, w.query_heads, w.sequence, w.width),
        k_shape=(w.batch, w.kv_heads, w.sequence, w.width), q_stride=w.strides[0], k_stride=w.strides[1],
        layout=w.layout, mutation_safe=True, representative_position=0,
        cos_shape=[1, w.sequence, w.width], cos_stride=[w.sequence * w.width, w.width, 1],
    ), True


def output_layout(op, output):
    if op != "rope":
        return "contiguous" if output.is_contiguous() else "strided"
    q, k = (rope_layout(t.shape, t.stride()) for t in output)
    return q if q == k else "mixed"


def fresh(inputs, op):
    return tuple(t.clone() if isinstance(t, torch.Tensor) else t for t in inputs[:2]) + inputs[2:]


@torch.no_grad()
def run_case(label, spec, may_mutate, lookup, tree, repetitions, rng):
    op = spec["operator"]
    torch.compiler.reset()
    inputs, eager, liger, claude, validate = {
        "rmsnorm": rmsnorm_cases, "swiglu": swiglu_cases, "rope": rope_cases,
    }[op](spec)
    backends = {
        "eager": eager, "inductor": torch.compile(eager, fullgraph=True, dynamic=False, backend="inductor"),
        "liger": liger, "ai_claude": claude,
    }
    if op == "rope" and spec["layout"] != "bhsd":
        backends["liger_preserve"] = rope_liger_preserve
    w = workload_from_spec(spec, may_mutate)
    contract = dict(casting=w.casting, may_mutate=may_mutate, output_layout=w.output_layout)
    validated, mutations, preflight = {}, {}, []
    for name, fn in backends.items():
        args = fresh(inputs, op) if op == "rope" and name == "liger" else inputs
        row = dict(case=label, backend=name, first_call_us="", correct=False, eligible=False, error="")
        try:
            torch.cuda.synchronize()
            start = perf_counter_ns()
            output = fn(*args)
            torch.cuda.synchronize()
            row["first_call_us"] = (perf_counter_ns() - start) / 1000
            layout = output_layout(op, output)
            del output
            result, acceptable = validate(fn)
            row["correct"] = result["correct"]
            mutates = result.get("mutated", False)
            if acceptable and result["correct"] and (may_mutate or not mutates):
                validated[name] = layout
                mutations[name] = mutates
        except Exception as exc:
            row["error"] = f"{type(exc).__name__}: {exc}"
        preflight.append(row)
        del args

    dispatcher = Dispatcher(op, backends, {w: validated}, lookup=lookup, tree=tree, **contract)
    assert dispatcher.extract(inputs) == w
    allowed = dispatcher.eligible(w)
    for row in preflight:
        row["eligible"] = row["backend"] in allowed
    if not any(name != "eager" for name in allowed):
        raise RuntimeError(f"No optimized backend validated for {label}: {preflight}")

    variants = {}
    for name in allowed:
        if name != "eager":
            variants[f"direct_{name}"] = (name, backends[name], "", False)
    for strategy in (*FIXED, "heuristic", "tree", "lookup"):
        name = dispatcher.select(strategy, w, allowed)
        for cached in (False, True):
            def invoke(*args, strategy=strategy, cached=cached):
                return dispatcher(strategy, args, cached=cached)
            variants[f"{strategy}_{'cached' if cached else 'uncached'}"] = (name, invoke, strategy, cached)
        checks, contract_ok = validate(variants[f"{strategy}_uncached"][1])
        if not checks["correct"] or not contract_ok:
            raise RuntimeError(f"Dispatcher validation failed for {label}, {strategy}: {checks}")

    # Every measurement reuses the same working storage. Reset outside timing when
    # any chosen implementation can mutate it, including for the direct controls.
    work = fresh(inputs, op) if any(mutations.values()) else inputs

    def prepare():
        if work is not inputs:
            work[0].copy_(inputs[0])
            work[1].copy_(inputs[1])
        torch.cuda.synchronize()

    for _, fn, _, _ in variants.values():
        for _ in range(5):
            prepare()
            fn(*work)
        torch.cuda.synchronize()

    timings, components = [], []
    order = list(variants)
    for trial in range(repetitions):
        rng.shuffle(order)
        for variant in order:
            backend, fn, _, _ = variants[variant]
            prepare()
            start = perf_counter_ns()
            output = fn(*work)
            torch.cuda.synchronize()
            duration = (perf_counter_ns() - start) / 1000
            timings.append(dict(case=label, operator=op, variant=variant, backend=backend,
                                trial=trial + 1, synchronized_us=duration))
            del output

    # Measure CPU components separately so instrumentation does not enter synchronized latency.
    for trial in range(500):
        for strategy in ("heuristic", "tree", "lookup"):
            start = perf_counter_ns()
            key = dispatcher.extract(work)
            extracted = perf_counter_ns()
            eligible = dispatcher.eligible(key)
            filtered = perf_counter_ns()
            dispatcher.select(strategy, key, eligible)
            selected = perf_counter_ns()
            dispatcher.cache.get((strategy, key))
            cached = perf_counter_ns()
            components.append(dict(
                case=label, operator=op, strategy=strategy, trial=trial + 1,
                extract_us=(extracted - start) / 1000, eligibility_us=(filtered - extracted) / 1000,
                selection_us=(selected - filtered) / 1000, cache_lookup_us=(cached - selected) / 1000,
            ))
    return timings, components, preflight


def summarize(timings, components):
    groups, overhead = defaultdict(list), defaultdict(list)
    for row in timings:
        groups[row["case"], row["operator"], row["variant"], row["backend"]].append(row["synchronized_us"])
    medians = {key: statistics.median(values) for key, values in groups.items()}
    control = {}
    for (case, _, variant, backend), median in medians.items():
        if variant.startswith("direct_") and (case not in control or median < control[case][0]):
            control[case] = median, backend
    summary = []
    for key, values in groups.items():
        case, op, variant, backend = key
        median = medians[key]
        row = dict(
            case=case, operator=op, variant=variant, backend=backend, median_us=median,
            p95_us=percentile(values, .95), best_direct_backend=control[case][1],
            best_direct_us=control[case][0], net_reduction_pct=100 * (1 - median / control[case][0]),
        )
        same_backend = medians.get((case, op, f"direct_{backend}", backend))
        row["same_backend_overhead_us"] = median - same_backend if same_backend is not None else None
        for name in FIXED:
            direct = medians.get((case, op, f"direct_{name}", name))
            if direct is None and name == "liger":
                direct = medians.get((case, op, "direct_liger_preserve", "liger_preserve"))
            row[f"reduction_vs_direct_{name}_pct"] = 100 * (1 - median / direct) if direct else None
        summary.append(row)
    for row in components:
        overhead[tuple(row[k] for k in ("case", "operator", "strategy"))].append(row)
    component_summary = [
        dict(case=key[0], operator=key[1], strategy=key[2], **{
            field: statistics.median(r[field] for r in rows)
            for field in ("extract_us", "eligibility_us", "selection_us", "cache_lookup_us")
        })
        for key, rows in overhead.items()
    ]
    return summary, component_summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repetitions", type=int, default=100)
    parser.add_argument("--summarize-only", action="store_true", help="Regenerate summaries from existing raw CSVs.")
    args = parser.parse_args()
    require_work_copy()
    if args.summarize_only:
        with (OUT / "runtime_calls.csv").open(newline="") as file:
            timings = [dict(row, synchronized_us=float(row["synchronized_us"])) for row in csv.DictReader(file)]
        with (OUT / "runtime_components.csv").open(newline="") as file:
            components = [
                dict(row, **{name: float(value) for name, value in row.items() if name.endswith("_us")})
                for row in csv.DictReader(file)
            ]
        summary, overhead = summarize(timings, components)
        write("runtime_summary.csv", summary)
        write("runtime_component_summary.csv", overhead)
        return
    if args.repetitions < 1:
        parser.error("--repetitions must be positive")
    gpu = torch.cuda.get_device_name(0)
    if not gpu.endswith("RTX 3090"):
        raise RuntimeError(f"Expected RTX 3090, got {gpu}")
    torch.manual_seed(42)
    rng = random.Random(42)
    synthetic, trace, manifest = load_cases()
    fitted = {
        op: (fit(synthetic[op] + trace[op])[0], fit(transfer(synthetic[op], trace[op])[0])[1])
        for op in synthetic
    }
    timings, components, preflight = [], [], []
    for label, spec, may_mutate in runtime_specs(manifest, synthetic):
        print(label, flush=True)
        calls, stages, setup = run_case(label, spec, may_mutate, *fitted[spec["operator"]], args.repetitions, rng)
        timings.extend(calls)
        components.extend(stages)
        preflight.extend(setup)
    summary, overhead = summarize(timings, components)
    write("runtime_calls.csv", timings)
    write("runtime_components.csv", components)
    write("runtime_summary.csv", summary)
    write("runtime_component_summary.csv", overhead)
    write("runtime_preflight.csv", preflight)
    print(f"Measured {len(timings)} synchronized calls and {len(components)} CPU stage samples")


if __name__ == "__main__":
    main()
