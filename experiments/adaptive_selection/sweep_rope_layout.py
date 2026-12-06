
from reproduction import require_work_copy

import argparse
import csv
import itertools
import random
import statistics
from pathlib import Path

import torch

from sweep_rope import (
    BATCH_SIZES,
    SEQ_LENGTHS,
    HEAD_CONFIGS,
    HEAD_DIMS,
    DTYPES,
    generate_inputs,
    rope_pytorch,
    rope_liger,
)

from benchmark_rope_layout import (
    benchmark_with_graph,
    direct_trial,
    validate,
    rope_liger_preserve,
)


LAYOUTS = ["bhsd", "bshd"]

TRIALS = 3
TIE_THRESHOLD = 0.03
GRAPH_CHECKS = ("graph_initial_correct", "graph_final_correct", "graph_semantics_match")
DIRECT_CHECKS = tuple(
    f"{tensor}_{metric}"
    for tensor in ("q", "k")
    for metric in ("finite", "rms_ratio_min", "rms_ratio_max", "max_abs")
)

torch.manual_seed(42)
rng = random.Random(42)



def generate_layouts(q, k):

    # Original contiguous BHSD layout
    q_a = q
    k_a = k

    # Physical BSHD, logical BHSD
    q_b = (
        q.transpose(1, 2)
        .contiguous()
        .transpose(1, 2)
    )

    k_b = (
        k.transpose(1, 2)
        .contiguous()
        .transpose(1, 2)
    )

    assert torch.equal(q_a, q_b)
    assert torch.equal(k_a, k_b)

    return {
        "bhsd": (q_a, k_a),
        "bshd": (q_b, k_b),
    }



def get_eligibility(backend, validation):

    if backend == "eager":
        return False, False

    correct = validation["correct"]

    embeddings_preserved = (
        not validation["cos_mutated"]
        and not validation["sin_mutated"]
    )

    eligible_mutation = (
        correct and embeddings_preserved
    )

    eligible_preservation = (
        eligible_mutation
        and not validation["mutated"]
    )

    return (
        eligible_mutation,
        eligible_preservation,
    )

def run_configuration(
    b, s, h_q, h_kv, d, dtype_name, dtype, *, graph=False, ai_claude=None
):

    # Generate identical numerical inputs
    q, k, cos, sin = generate_inputs(
        b, s, h_q, h_kv, d, dtype
    )

    layouts = generate_layouts(q, k)

    rows = []

    total_elements = (
        b * s * (h_q + h_kv) * d
    )

    # Randomize layout execution order
    layout_names = list(layouts)
    rng.shuffle(layout_names)

    for layout_name in layout_names:

        q_layout, k_layout = layouts[layout_name]

        torch.compiler.reset()

        compiled_fn = torch.compile(
            rope_pytorch,
            backend="inductor",
            fullgraph=True,
            dynamic=False,
        )

        backends = {
            "eager": rope_pytorch,
            "inductor": compiled_fn,
            "liger": rope_liger,
        }

        # Explicit preservation is only needed
        # for physical BSHD inputs
        if layout_name == "bshd":

            backends["liger_preserve"] = (
                rope_liger_preserve
            )
        if ai_claude is not None:
            backends["ai_claude"] = ai_claude

        print(f"\n  Layout: {layout_name}")
        print("  Q strides:", q_layout.stride())
        print("  K strides:", k_layout.stride())

        validation = {}
        valid_backends = {}

        # Numerical correctness and mutation checks
        for name, fn in backends.items():

            try:
                result = validate(fn, q_layout, k_layout, cos, sin, check_layout=ai_claude is not None)
            except Exception as exc:
                if ai_claude is None:
                    raise
                detail = f"{type(exc).__name__}: {exc}"
                validation[name] = {"failure_stage": "validation_call", "failure_detail": detail}
                print(f"    {name}: {detail}")
                continue

            validation[name] = result

            eligible_mutation, eligible_preservation = (
                get_eligibility(name, result)
            )

            validation[name]["eligible_mutation"] = (
                eligible_mutation
            )

            validation[name]["eligible_preservation"] = (
                eligible_preservation
            )

            embeddings_preserved = (
                not result["cos_mutated"]
                and not result["sin_mutated"]
            )
            contract_ok = embeddings_preserved
            if name == "ai_claude":
                contract_ok = (
                    contract_ok and not result["mutated"] and not result["aliases_input_storage"]
                    and result["output_layout_preserved"]
                    and "unsupported" not in (result["q_output_layout"], result["k_output_layout"])
                )
                if not contract_ok:
                    result["eligible_mutation"] = result["eligible_preservation"] = False
            if ai_claude is not None:
                if not contract_ok:
                    result["failure_stage"] = "input_or_output_contract"
                elif not result["correct"]:
                    result["failure_stage"] = "fp32_correctness"

            # Retain eager as a performance baseline
            if contract_ok and (
                result["correct"] or name == "eager"
            ):

                valid_backends[name] = fn

            print(
                f"    {name:<18} "
                f"correct={result['correct']}, "
                f"mutated={result['mutated']}, "
                f"eligible_mutation={result['eligible_mutation']}, "
                f"eligible_preservation={result['eligible_preservation']}"
            )

        # Benchmark eligible implementations
        trials = {name: [] for name in valid_backends}

        for trial in range(TRIALS):

            names = list(valid_backends)
            rng.shuffle(names)

            for name in names:

                fn = valid_backends[name]
                check = validation[name]
                if graph:
                    result = benchmark_with_graph(
                        name, fn, q_layout, k_layout, cos, sin, validation=check,
                    )
                else:
                    try:
                        latency, stability = direct_trial(
                            fn, q_layout, k_layout, cos, sin, check["mutated"],
                        )
                    except Exception as exc:
                        if ai_claude is None:
                            raise
                        check.update(failure_stage=f"trial_{trial + 1}", failure_detail=f"{type(exc).__name__}: {exc}")
                        print(f"    {name}: {check['failure_detail']}")
                        del valid_backends[name]
                        del trials[name]
                        continue
                    result = {"latency_us": latency, **stability}

                trials[name].append(result)

        # Construct CSV rows
        for name in backends:

            measurements = trials.get(name, [])
            checks = {}
            accepted = bool(measurements)
            if graph:
                checks = {
                    key: all(result[key] for result in measurements) if measurements else None
                    for key in GRAPH_CHECKS
                }
                accepted = checks["graph_semantics_match"] and (
                    name == "eager" or all(checks.values())
                )
            elif measurements and validation[name]["mutated"]:
                for tensor in ("q", "k"):
                    finite = all(result[f"{tensor}_finite"] for result in measurements)
                    ratios = [result[f"{tensor}_rms_ratio"] for result in measurements]
                    checks[f"{tensor}_finite"] = finite
                    checks[f"{tensor}_rms_ratio_min"] = min(ratios)
                    checks[f"{tensor}_rms_ratio_max"] = max(ratios)
                    checks[f"{tensor}_max_abs"] = max(result[f"{tensor}_max_abs"] for result in measurements)
                    accepted = accepted and finite
                if not accepted:
                    print(f"    {name} produced nonfinite Q/K during repeated rotation")
                    if ai_claude is not None:
                        validation[name]["failure_stage"] = "nonfinite_repeated_rotation"

            samples = [result["latency_us"] for result in measurements] if accepted else []
            if not accepted:
                validation[name]["eligible_mutation"] = False
                validation[name]["eligible_preservation"] = False

            latency = (
                statistics.median(samples)
                if samples else None
            )

            row = {
                "operator": "rope",
                "gpu": torch.cuda.get_device_name(0),
                "execution": "forward",
                "B": b,
                "S": s,
                "H_Q": h_q,
                "H_KV": h_kv,
                "D": d,
                "dtype": dtype_name,
                "layout": layout_name,
                "backend": name,
                "q_input_stride": q_layout.stride(),
                "k_input_stride": k_layout.stride(),
                "latency_us": latency,
                "elements_per_sec": (
                    total_elements / (latency * 1e-6)
                    if latency else None
                ),
                "trial_min_us": (
                    min(samples) if samples else None
                ),
                "trial_max_us": (
                    max(samples) if samples else None
                ),
                **validation[name],
                **checks,
            }

            rows.append(row)

            if latency is not None:

                print(
                    f"    {name:<18} "
                    f"{latency:>10.3f} us"
                )

            else:

                print(
                    f"    {name:<18} INELIGIBLE"
                )

    return rows

def select_winner(rows, eligibility_column):

    eligible = [
        row for row in rows
        if row[eligibility_column]
        and row["latency_us"] is not None
    ]

    if not eligible:
        return "no eligible backend"

    eligible.sort(
        key=lambda row: row["latency_us"]
    )

    fastest = eligible[0]

    if len(eligible) == 1:
        return fastest["backend"]

    second = eligible[1]

    relative_gap = (
        second["latency_us"]
        / fastest["latency_us"]
    ) - 1

    if relative_gap <= TIE_THRESHOLD:

        return (
            f"tie ({fastest['backend']}, "
            f"{second['backend']})"
        )

    return fastest["backend"]

def main():

    parser = argparse.ArgumentParser(description="Benchmark RoPE layouts on CUDA.")
    parser.add_argument("--full", action="store_true", help="Run the full grid instead of the pilot.")
    parser.add_argument("--graph", action="store_true", help="Use the graph timer for the methodology ablation.")
    parser.add_argument("--ai-claude", action="store_true", help="Include the archived Claude implementation.")
    args = parser.parse_args()
    require_work_copy()
    pilot = not args.full
    timer = "graph" if args.graph else "direct"
    ai_claude = None
    if args.ai_claude:
        if args.graph:
            parser.error("--ai-claude uses the primary direct timing method")
        from generated.rope_claude.implementation import rope_triton

        ai_claude = rope_triton

    suffix = "_pilot" if pilot else ""
    label = "_ai_claude" if ai_claude is not None else ""
    output_path = Path(__file__).parent / "results" / f"rope_layout_{timer}{label}{suffix}.csv"

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    if pilot:

        configurations = [
            # Small workload
            (1, 128, (16, 4), 64,
             ("fp16", torch.float16)),

            # Original crossover workload
            (1, 2048, (32, 8), 128,
             ("bf16", torch.bfloat16)),

            # Largest workload
            (4, 8192, (32, 32), 128,
             ("bf16", torch.bfloat16)),
        ]

    else:

        configurations = list(itertools.product(
            BATCH_SIZES,
            SEQ_LENGTHS,
            HEAD_CONFIGS,
            HEAD_DIMS,
            DTYPES.items(),
        ))

    fieldnames = [
        "operator",
        "gpu",
        "execution",
        "B",
        "S",
        "H_Q",
        "H_KV",
        "D",
        "dtype",
        "layout",
        "backend",
        "q_input_stride",
        "k_input_stride",
        "latency_us",
        "elements_per_sec",
        "trial_min_us",
        "trial_max_us",
        "correct",
        "q_correct",
        "k_correct",
        "mutated",
        "q_mutated",
        "k_mutated",
        "cos_mutated",
        "sin_mutated",
        "q_alias",
        "k_alias",
        "q_output_stride",
        "k_output_stride",
        "q_max_abs_error",
        "q_mean_abs_error",
        "k_max_abs_error",
        "k_mean_abs_error",
        "eligible_mutation",
        "eligible_preservation",
        *(GRAPH_CHECKS if args.graph else DIRECT_CHECKS),
    ]

    gpu = torch.cuda.get_device_name(0)
    if ai_claude is not None:
        if not gpu.endswith("RTX 3090"):
            raise RuntimeError(f"Expected RTX 3090, found {gpu}")
        fieldnames += [
            "q_output_layout", "k_output_layout", "output_layout_preserved", "aliases_input_storage",
            "failure_stage", "failure_detail",
        ]
    print("GPU:", gpu)
    print("Timer:", timer)
    print("Pilot mode:", pilot)
    print("Shape configurations:", len(configurations))
    print("Layout workloads:", len(configurations) * 2)
    print("Expected CSV rows:", len(configurations) * (9 if ai_claude is not None else 7))

    pilot_failures = []
    with output_path.open("x", newline="") as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames,
        )

        writer.writeheader()

        for i, config in enumerate(configurations):

            b, s, heads, d, dtype_config = config

            h_q, h_kv = heads
            dtype_name, dtype = dtype_config

            print(
                f"\n[{i + 1}/{len(configurations)}] "
                f"B={b}, S={s}, "
                f"H_Q={h_q}, H_KV={h_kv}, "
                f"D={d}, dtype={dtype_name}",
                flush=True,
            )

            torch.cuda.reset_peak_memory_stats()

            rows = run_configuration(
                b, s, h_q, h_kv, d,
                dtype_name, dtype, graph=args.graph, ai_claude=ai_claude,
            )

            # Save completed configuration immediately
            writer.writerows(rows)
            f.flush()

            if pilot:
                for row in rows:
                    backend, layout = row["backend"], row["layout"]
                    mutates = backend == "liger" and layout == "bshd"
                    if row["latency_us"] is None or (
                        not row["q_mutated"] == row["k_mutated"] == mutates
                        or not row["q_alias"] == row["k_alias"] == mutates
                    ):
                        pilot_failures.append((i + 1, layout, backend))

            # Report winners separately for each layout
            for layout in LAYOUTS:

                layout_rows = [
                    row for row in rows
                    if row["layout"] == layout
                ]

                mutation_winner = select_winner(
                    layout_rows,
                    "eligible_mutation",
                )

                preservation_winner = select_winner(
                    layout_rows,
                    "eligible_preservation",
                )

                print(f"\n  Summary: {layout}")

                print(
                    "    Mutation permitted: ",
                    mutation_winner,
                )

                print(
                    "    Preservation required:",
                    preservation_winner,
                )

            # Monitor peak GPU memory usage
            peak_allocated = (
                torch.cuda.max_memory_allocated()
                / 2**30
            )

            peak_reserved = (
                torch.cuda.max_memory_reserved()
                / 2**30
            )

            print(
                f"\n  Peak allocated memory: "
                f"{peak_allocated:.3f} GiB"
            )

            print(
                f"  Peak reserved memory:  "
                f"{peak_reserved:.3f} GiB"
            )

    print(f"\nResults saved to {output_path}")
    if pilot_failures:
        raise RuntimeError(f"Pilot validation failed for {pilot_failures}")


if __name__ == "__main__":
    main()
