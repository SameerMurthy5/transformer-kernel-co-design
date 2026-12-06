
import random
import statistics

import torch

from liger_kernel.ops.rope import LigerRopeFunction
from benchmark_utils import benchmark

from sweep_rope import (
    generate_inputs,
    rope_pytorch,
    rope_reference_fp32,
)


# Experiment configuration
B = 1
S = 2048
H_Q = 32
H_KV = 8
D = 128

DTYPE = torch.bfloat16

ATOL = 1e-2
RTOL = 1e-2

WARMUP = 20
REPETITIONS = 200
TRIALS = 3

torch.manual_seed(42)
rng = random.Random(42)


def rope_liger(q, k, cos, sin):
    return LigerRopeFunction.apply(
        q, k, cos, sin, None, 1
    )


# Input-preserving version of Liger
def rope_liger_preserve(q, k, cos, sin):

    q_copy = q.clone(
        memory_format=torch.preserve_format
    )

    k_copy = k.clone(
        memory_format=torch.preserve_format
    )

    return rope_liger(
        q_copy, k_copy, cos, sin
    )


# Mutation-aware benchmarking utility
@torch.no_grad()
def benchmark_with_reset(fn, q, k, cos, sin):

    # Allocate reusable working tensors
    q_work = q.clone(
        memory_format=torch.preserve_format
    )

    k_work = k.clone(
        memory_format=torch.preserve_format
    )

    # Warmup and initial compilation
    for _ in range(WARMUP):

        q_work.copy_(q)
        k_work.copy_(k)

        fn(q_work, k_work, cos, sin)

    torch.cuda.synchronize()

    starts = [
        torch.cuda.Event(enable_timing=True)
        for _ in range(REPETITIONS)
    ]

    ends = [
        torch.cuda.Event(enable_timing=True)
        for _ in range(REPETITIONS)
    ]

    # Timed iterations
    for i in range(REPETITIONS):

        # Restore original inputs outside timed region
        q_work.copy_(q)
        k_work.copy_(k)

        starts[i].record()

        output = fn(
            q_work, k_work, cos, sin
        )

        ends[i].record()

        del output

    torch.cuda.synchronize()

    samples = [
        start.elapsed_time(end) * 1000
        for start, end in zip(starts, ends)
    ]

    return statistics.median(samples)



@torch.no_grad()
def benchmark_with_graph(backend_name, fn, q, k, cos, sin, *, validation):

    # Allocate static working tensors
    q_work = q.clone(
        memory_format=torch.preserve_format
    )

    k_work = k.clone(
        memory_format=torch.preserve_format
    )
    cos_work = cos.clone()
    sin_work = sin.clone()

    # Warm up on a side stream
    warmup_stream = torch.cuda.Stream()

    warmup_stream.wait_stream(
        torch.cuda.current_stream()
    )

    with torch.cuda.stream(warmup_stream):

        for _ in range(WARMUP):

            q_work.copy_(q)
            k_work.copy_(k)

            fn(q_work, k_work, cos_work, sin_work)

    torch.cuda.current_stream().wait_stream(
        warmup_stream
    )

    torch.cuda.synchronize()

    # Create external timing events
    start = torch.cuda.Event(
        enable_timing=True,
        external=True,
    )

    end = torch.cuda.Event(
        enable_timing=True,
        external=True,
    )

    # Initialize events before capture
    start.record()
    end.record()

    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()

    # Capture reset and operator execution
    with torch.cuda.graph(graph):

        q_work.copy_(q)
        k_work.copy_(k)

        start.record()

        output = fn(
            q_work, k_work, cos_work, sin_work
        )

        end.record()

    # Mutating backends leave rotated values in the working tensors.
    # Replaying repeatedly and checking against pristine inputs tests the reset.
    for _ in range(10):
        graph.replay()

    torch.cuda.synchronize()

    # Verify that captured execution is correct
    q_ref, k_ref = rope_reference_fp32(
        q, k, cos, sin
    )

    def check_replay(phase):
        q_out, k_out = output
        q_correct = torch.allclose(q_out.float(), q_ref, atol=ATOL, rtol=RTOL)
        k_correct = torch.allclose(k_out.float(), k_ref, atol=ATOL, rtol=RTOL)
        embeddings_preserved = (
            torch.equal(cos_work, cos) and torch.equal(sin_work, sin)
        )
        semantics_match = embeddings_preserved
        for label, original, working, result in (
            ("q", q, q_work, q_out),
            ("k", k, k_work, k_out),
        ):
            mutated = not torch.equal(working, original)
            aliases = result.data_ptr() == working.data_ptr()
            semantics_match &= (
                result.shape == original.shape
                and result.dtype == original.dtype
                and result.stride() == validation[f"{label}_output_stride"]
                and mutated == validation[f"{label}_mutated"]
                and aliases == validation[f"{label}_alias"]
            )
        print(
            f"    {backend_name} graph {phase}: "
            f"q_correct={q_correct}, k_correct={k_correct}, "
            f"embeddings_preserved={embeddings_preserved}, "
            f"semantics_match={semantics_match}"
        )
        return q_correct and k_correct, semantics_match

    initial_correct, initial_semantics = check_replay("initial")

    # Measure graph execution
    samples = []

    for _ in range(REPETITIONS):

        graph.replay()

        end.synchronize()

        latency = (
            start.elapsed_time(end) * 1000
        )

        samples.append(latency)

    final_correct, final_semantics = check_replay("final")
    return {
        "latency_us": statistics.median(samples),
        "graph_initial_correct": initial_correct,
        "graph_final_correct": final_correct,
        "graph_semantics_match": initial_semantics and final_semantics,
    }


@torch.no_grad()
def direct_trial(fn, q, k, cos, sin, mutates):
    q_work = q.clone(memory_format=torch.preserve_format)
    k_work = k.clone(memory_format=torch.preserve_format)
    latency = benchmark(
        lambda: fn(q_work, k_work, cos, sin), warmup=50, rep=100
    )["median_us"]
    stability = {}
    if mutates:
        for label, source, work in (("q", q, q_work), ("k", k, k_work)):
            work_fp32 = work.float()
            stability[f"{label}_finite"] = torch.isfinite(work_fp32).all().item()
            stability[f"{label}_rms_ratio"] = (
                torch.linalg.vector_norm(work_fp32) / torch.linalg.vector_norm(source.float())
            ).item()
            stability[f"{label}_max_abs"] = work_fp32.abs().max().item()
    return latency, stability

@torch.no_grad()
def validate(fn, q, k, cos, sin, *, check_layout=False):

    q_input = q.clone(
        memory_format=torch.preserve_format
    )

    k_input = k.clone(
        memory_format=torch.preserve_format
    )

    cos_input = cos.clone()
    sin_input = sin.clone()

    q_ref, k_ref = rope_reference_fp32(
        q, k, cos, sin
    )

    q_out, k_out = fn(
        q_input, k_input, cos_input, sin_input
    )

    layout_checks = {}
    if check_layout:
        def physical_layout(tensor):
            if tensor.ndim == 4:
                if tensor.is_contiguous():
                    return "bhsd"
                if tensor.transpose(1, 2).is_contiguous():
                    return "bshd"
            return "unsupported"

        input_storage = {
            t.untyped_storage().data_ptr() for t in (q_input, k_input, cos_input, sin_input)
        }
        output_layouts = tuple(physical_layout(t) for t in (q_out, k_out))
        layout_checks = {
            "q_output_layout": output_layouts[0],
            "k_output_layout": output_layouts[1],
            "output_layout_preserved": output_layouts == tuple(physical_layout(t) for t in (q, k)),
            "aliases_input_storage": any(
                t.untyped_storage().data_ptr() in input_storage for t in (q_out, k_out)
            ),
        }

    assert q_out.shape == q.shape, f"Q shape {q_out.shape}, expected {q.shape}"
    assert k_out.shape == k.shape, f"K shape {k_out.shape}, expected {k.shape}"

    assert q_out.dtype == q.dtype, f"Q dtype {q_out.dtype}, expected {q.dtype}"
    assert k_out.dtype == k.dtype, f"K dtype {k_out.dtype}, expected {k.dtype}"

    q_error = (
        q_out.float() - q_ref
    ).abs()

    k_error = (
        k_out.float() - k_ref
    ).abs()

    q_correct = torch.allclose(
        q_out.float(),
        q_ref,
        atol=ATOL,
        rtol=RTOL,
    )

    k_correct = torch.allclose(
        k_out.float(),
        k_ref,
        atol=ATOL,
        rtol=RTOL,
    )

    correct = q_correct and k_correct

    q_mutated = not torch.equal(q_input, q)
    k_mutated = not torch.equal(k_input, k)

    cos_mutated = not torch.equal(cos_input, cos)
    sin_mutated = not torch.equal(sin_input, sin)

    mutated = q_mutated or k_mutated

    q_alias = (
        q_out.data_ptr() == q_input.data_ptr()
    )

    k_alias = (
        k_out.data_ptr() == k_input.data_ptr()
    )

    return {
        **layout_checks,
        "correct": correct,
        "q_correct": q_correct,
        "k_correct": k_correct,
        "mutated": mutated,
        "q_mutated": q_mutated,
        "k_mutated": k_mutated,
        "cos_mutated": cos_mutated,
        "sin_mutated": sin_mutated,
        "q_alias": q_alias,
        "k_alias": k_alias,
        "q_output_stride": q_out.stride(),
        "k_output_stride": k_out.stride(),
        "q_max_abs_error": q_error.max().item(),
        "q_mean_abs_error": q_error.mean().item(),
        "k_max_abs_error": k_error.max().item(),
        "k_mean_abs_error": k_error.mean().item(),
    }



def run_layout(name, q, k, cos, sin):

    torch.compiler.reset()

    compiled_fn = torch.compile(
        rope_pytorch,
        backend="inductor",
        fullgraph=True,
        dynamic=False,
    )

    # All implementations under investigation
    backends = {
        "eager": rope_pytorch,
        "inductor": compiled_fn,
        "liger": rope_liger,
        "liger_preserve": rope_liger_preserve,
    }

    print(f"\n=== {name} ===")
    print("Q strides:", q.stride())
    print("K strides:", k.stride())

    validation = {}
    valid_backends = {}

    # Correctness and mutation checks
    for backend, fn in backends.items():

        result = validate(
            fn, q, k, cos, sin
        )

        validation[backend] = result

        print(f"\nBackend: {backend}")

        for key, value in result.items():
            print(f"  {key}: {value}")

        if result["correct"] or backend == "eager":
            valid_backends[backend] = fn

    # Randomized benchmark trials
    timings = {
        name: [] for name in valid_backends
    }

    for trial in range(TRIALS):

        names = list(valid_backends)
        rng.shuffle(names)

        for backend in names:

            latency = benchmark_with_reset(
                valid_backends[backend],
                q, k, cos, sin,
            )

            timings[backend].append(latency)

    results = {
        backend: statistics.median(samples)
        for backend, samples in timings.items()
    }

    print("\nBenchmark results:")

    for backend, latency in results.items():

        print(
            f"  {backend:<18} "
            f"{latency:>10.3f} us"
        )

    # Mutation-permitted policy
    eligible_mutation = {
        backend: latency
        for backend, latency in results.items()
        if backend in ["inductor", "liger"]
        and validation[backend]["correct"]
    }

    # Input-preserving policy
    eligible_preserve = {
        backend: latency
        for backend, latency in results.items()
        if backend != "eager"
        and validation[backend]["correct"]
        and not validation[backend]["mutated"]
    }

    if eligible_mutation:

        winner = min(
            eligible_mutation,
            key=eligible_mutation.get,
        )

        print("\nMutation permitted winner:", winner)

    if eligible_preserve:

        winner = min(
            eligible_preserve,
            key=eligible_preserve.get,
        )

        print("Input preservation winner:", winner)

    return results


def main():

    q_a, k_a, cos, sin = generate_inputs(
        B, S, H_Q, H_KV, D, DTYPE
    )

    # Same numerical values, different memory layout
    q_b = (
        q_a.transpose(1, 2)
        .contiguous()
        .transpose(1, 2)
    )

    k_b = (
        k_a.transpose(1, 2)
        .contiguous()
        .transpose(1, 2)
    )

    assert torch.equal(q_a, q_b)
    assert torch.equal(k_a, k_b)

    print("GPU:", torch.cuda.get_device_name(0))
    print("Datatype:", DTYPE)

    results_a = run_layout(
        "Layout A: Contiguous BHSD",
        q_a, k_a, cos, sin,
    )

    results_b = run_layout(
        "Layout B: Physical BSHD",
        q_b, k_b, cos, sin,
    )

    print("\n=== Final Comparison ===")

    print(
        f"{'Backend':<18}"
        f"{'Layout A (us)':>16}"
        f"{'Layout B (us)':>16}"
        f"{'A / B':>12}"
    )

    for backend in results_a:

        if backend not in results_b:
            continue

        a = results_a[backend]
        b = results_b[backend]

        print(
            f"{backend:<18}"
            f"{a:>16.3f}"
            f"{b:>16.3f}"
            f"{a / b:>11.3f}x"
        )


if __name__ == "__main__":
    main()
