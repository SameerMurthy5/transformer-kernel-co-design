"""Compare plain do_bench with mutation-aware graph timing on the RoPE pilot grid."""

from reproduction import require_work_copy

import csv
import random
import statistics
from pathlib import Path

import torch

from benchmark_rope_layout import benchmark_with_graph, direct_trial, rope_liger_preserve, validate
from sweep_rope import generate_inputs, rope_liger, rope_pytorch
from sweep_rope_layout import generate_layouts, get_eligibility


def main():
    require_work_copy()
    torch.manual_seed(42)
    rng = random.Random(42)
    shapes = (
        ("small", 1, 128, 16, 4, 64, torch.float16),
        ("medium", 1, 2048, 32, 8, 128, torch.bfloat16),
        ("large", 4, 8192, 32, 32, 128, torch.bfloat16),
    )
    fields = (
        "workload", "layout", "backend", "method", "trial", "latency_us",
        "correct", "eligible_mutation", "eligible_preservation",
        "q_finite", "q_rms_ratio", "q_max_abs", "k_finite", "k_rms_ratio", "k_max_abs",
    )
    path = Path(__file__).parent / "results" / "rope_timer_comparison.csv"
    print(f"GPU: {torch.cuda.get_device_name()}")
    with path.open("x", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for workload, b, s, h_q, h_kv, d, dtype in shapes:
            q, k, cos, sin = generate_inputs(b, s, h_q, h_kv, d, dtype)
            layouts = generate_layouts(q, k)
            for layout, (q_in, k_in) in layouts.items():
                print(f"\n{workload} {layout}")
                torch.compiler.reset()
                backends = {
                    "eager": rope_pytorch,
                    "inductor": torch.compile(rope_pytorch, fullgraph=True, dynamic=False),
                    "liger": rope_liger,
                }
                if layout == "bshd":
                    backends["liger_preserve"] = rope_liger_preserve
                validation = {
                    name: validate(fn, q_in, k_in, cos, sin) for name, fn in backends.items()
                }
                timings = {(name, method): [] for name in backends for method in ("direct", "graph")}
                for trial in range(1, 4):
                    order = list(timings)
                    rng.shuffle(order)
                    for name, method in order:
                        check = validation[name]
                        if check["cos_mutated"] or check["sin_mutated"] or (
                            name != "eager" and not check["correct"]
                        ):
                            raise RuntimeError(f"Fresh-input validation failed for {name}")
                        fn = backends[name]
                        stability = {}
                        if method == "direct":
                            latency, stability = direct_trial(fn, q_in, k_in, cos, sin, check["mutated"])
                        else:
                            result = benchmark_with_graph(name, fn, q_in, k_in, cos, sin, validation=check)
                            if not result["graph_semantics_match"] or (
                                name != "eager"
                                and not (result["graph_initial_correct"] and result["graph_final_correct"])
                            ):
                                raise RuntimeError(f"Graph validation failed for {name}")
                            latency = result["latency_us"]
                        eligible_mutation, eligible_preservation = get_eligibility(name, check)
                        writer.writerow(dict(
                            workload=workload, layout=layout, backend=name, method=method, trial=trial,
                            latency_us=latency, correct=check["correct"], eligible_mutation=eligible_mutation,
                            eligible_preservation=eligible_preservation, **stability,
                        ))
                        timings[name, method].append(latency)
                    file.flush()
                for (name, method), samples in timings.items():
                    print(f"  {name:<16} {method:<7} {statistics.median(samples):8.3f} µs "
                          f"[{min(samples):.3f}, {max(samples):.3f}]")


if __name__ == "__main__":
    main()
