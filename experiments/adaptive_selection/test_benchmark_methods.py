
import random
import statistics

import torch

from benchmark_utils import benchmark

from benchmark_rope_layout import (
    benchmark_with_reset,
    benchmark_with_graph,
    validate,
)

from sweep_rope import (
    generate_inputs,
    rope_pytorch,
    rope_liger,
)


WARMUP = 20
REPETITIONS = 200
TRIALS = 3

torch.manual_seed(42)
rng = random.Random(42)


@torch.no_grad()
def benchmark_without_reset(fn, q, k, cos, sin):

    # Warmup
    for _ in range(WARMUP):
        fn(q, k, cos, sin)

    torch.cuda.synchronize()

    starts = [
        torch.cuda.Event(enable_timing=True)
        for _ in range(REPETITIONS)
    ]

    ends = [
        torch.cuda.Event(enable_timing=True)
        for _ in range(REPETITIONS)
    ]

    for i in range(REPETITIONS):

        starts[i].record()

        output = fn(q, k, cos, sin)

        ends[i].record()

        del output

    torch.cuda.synchronize()

    samples = [
        start.elapsed_time(end) * 1000
        for start, end in zip(starts, ends)
    ]

    return statistics.median(samples)


def run_configuration(b, s, h_q, h_kv, d, dtype):

    torch.compiler.reset()

    q, k, cos, sin = generate_inputs(
        b, s, h_q, h_kv, d, dtype
    )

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

    print(
        f"\nConfiguration: B={b}, S={s}, "
        f"H_Q={h_q}, H_KV={h_kv}, "
        f"D={d}, dtype={dtype}"
    )

    methods = {
        "A: Triton": lambda name, fn: benchmark(
            lambda: fn(q, k, cos, sin),
            warmup=50,
            rep=100,
        )["median_us"],

        "B: Events + reset": lambda name, fn:
            benchmark_with_reset(
                fn, q, k, cos, sin
            ),

        "C: Events only": lambda name, fn:
            benchmark_without_reset(
                fn, q, k, cos, sin
            ),
        "D: CUDA graph": lambda name, fn:
            benchmark_with_graph(
                name, fn, q, k, cos, sin, validation=validation[name],
            ),
    }

    # Only benchmark non-mutating implementations
    valid_backends = {}
    validation = {}

    for name, fn in backends.items():

        result = validate(
            fn, q, k, cos, sin
        )
        validation[name] = result

        if (
            result["mutated"]
            or result["cos_mutated"]
            or result["sin_mutated"]
        ):
            raise RuntimeError(
                f"{name} mutates inputs"
            )

        if result["correct"] or name == "eager":
            valid_backends[name] = fn

    timings = {
        backend: {
            method: []
            for method in methods
        }
        for backend in valid_backends
    }

    # Randomize backend and method ordering
    combinations = [
        (backend, method)
        for backend in valid_backends
        for method in methods
    ]

    for trial in range(TRIALS):

        rng.shuffle(combinations)

        for backend, method in combinations:

            fn = valid_backends[backend]

            latency = methods[method](backend, fn)
            if method == "D: CUDA graph":
                result = latency
                if not result["graph_semantics_match"] or (
                    backend != "eager" and not (
                        result["graph_initial_correct"] and result["graph_final_correct"]
                    )
                ):
                    raise RuntimeError(f"{backend} failed graph replay validation")
                latency = result["latency_us"]

            timings[backend][method].append(
                latency
            )

    print(
        f"\n{'Backend':<12}"
        f"{'Triton':>14}"
        f"{'Events+reset':>16}"
        f"{'Events only':>16}"
        f"{'CUDA graph':>16}"
    )

    for backend in valid_backends:

        results = [
            statistics.median(
                timings[backend][method]
            )
            for method in methods
        ]

        print(
            f"{backend:<12}"
            f"{results[0]:>14.3f}"
            f"{results[1]:>16.3f}"
            f"{results[2]:>16.3f}"
            f"{results[3]:>16.3f}"
        )

    print("\nAll latencies in microseconds.")


def main():

    print("GPU:", torch.cuda.get_device_name(0))

    # Small workload
    run_configuration(
        1, 128, 16, 4, 64,
        torch.float16
    )

    # Medium workload
    run_configuration(
        1, 2048, 32, 8, 128,
        torch.bfloat16
    )


if __name__ == "__main__":
    main()

