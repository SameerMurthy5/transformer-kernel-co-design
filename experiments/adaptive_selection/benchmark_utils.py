
import torch
import triton.testing


def benchmark(fn, warmup=100, rep=500):
    """
    Benchmark a GPU function.

    Args:
        fn: Callable containing the operation.
        warmup: Warmup duration in milliseconds.
        rep: Benchmark duration in milliseconds.

    Returns:
        Median, P20, and P80 latency in microseconds.
    """

    with torch.no_grad():

        # Trigger compilation before benchmarking
        for _ in range(5):
            fn()

        torch.cuda.synchronize()

        median_ms, p20_ms, p80_ms = triton.testing.do_bench(
            fn,
            warmup=warmup,
            rep=rep,
            quantiles=[0.5, 0.2, 0.8]
        )

    return {
        "median_us": median_ms * 1000,
        "p20_us": p20_ms * 1000,
        "p80_us": p80_ms * 1000
    }

