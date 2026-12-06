"""Archive RMSNorm source and selected Inductor launches without timing kernels."""

from reproduction import liger_provenance, require_work_copy, select_rtx3090

import argparse
import hashlib
import importlib
import inspect
import json
import os
import tempfile
from pathlib import Path
from unittest.mock import patch

import torch
import triton
from torch._inductor.runtime import triton_heuristics
from torch._inductor.utils import run_and_get_code

from sweep_rmsnorm import EPS, rmsnorm_pytorch


WORKSPACE = Path(__file__).resolve().parents[2]
CASES = (
    ("decode_n1_h4096_fp16", 1, 4096, "fp16", 1e-5, "LLaMA trace rmsnorm-053"),
    ("head_norm_n32_h128_fp16", 32, 128, "fp16", EPS, "Qwen3 trace rmsnorm-060"),
    ("medium_n2048_h4096_bf16", 2048, 4096, "bf16", EPS, "synthetic four-backend sweep"),
    ("large_n8192_h8192_bf16", 8192, 8192, "bf16", EPS, "synthetic four-backend sweep"),
)


def archive(path, content):
    with path.open("xb") as file:
        file.write(content)
    return hashlib.sha256(content).hexdigest()


def capture_case(directory, case):
    label, n, width, dtype_name, eps, benchmark = case
    dtype = torch.float16 if dtype_name == "fp16" else torch.bfloat16
    x = torch.randn(n, width, device="cuda", dtype=dtype)
    weight = torch.rand(width, device="cuda", dtype=dtype) + 0.5
    launches = []

    def capture(_args, _kwargs, launcher, name, grid):
        config = launcher.config
        launches.append({
            "kernel": name, "grid": grid, "tile_constants": config.kwargs,
            "warps": config.num_warps, "stages": config.num_stages,
            "registers_per_thread": launcher.n_regs,
            "reported_spills": launcher.n_spills,
            "shared_memory_bytes": launcher.shared,
        })

    torch.compiler.reset()
    compiled = torch.compile(rmsnorm_pytorch, backend="inductor", fullgraph=True, dynamic=False)
    with torch.no_grad(), patch.object(triton_heuristics, "_dump_launch_params", capture):
        output, sources = run_and_get_code(compiled, x, weight, eps)
        torch.cuda.synchronize()
    if not sources or not launches or output.shape != x.shape or output.dtype != dtype:
        raise RuntimeError(f"{label}: incomplete source or launch capture")
    files = {}
    for i, source in enumerate(sources):
        filename = f"{label}.py" if len(sources) == 1 else f"{label}_{i}.py"
        files[filename] = archive(directory / filename, source.encode())
    print(label, launches, flush=True)
    return dict(label=label, n=n, h=width, dtype=dtype_name, epsilon=eps,
                benchmark=benchmark, sources=files, launches=launches)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New destination for source snapshots.")
    args = parser.parse_args()
    require_work_copy(args.output)
    gpu = select_rtx3090()
    directory = args.output
    directory.mkdir(parents=True, exist_ok=False)
    liger = importlib.import_module("liger_kernel.ops.rms_norm")
    utils = importlib.import_module("liger_kernel.ops.utils")
    inputs = {
        "liger_rms_norm.py": Path(liger.__file__).read_bytes(),
        "liger_calculate_settings.txt": inspect.getsource(utils.calculate_settings).encode(),
        "claude_rmsnorm.py": (WORKSPACE / "generated/rmsnorm_claude/implementation.py").read_bytes(),
    }
    snapshots = {name: archive(directory / name, content) for name, content in inputs.items()}
    torch.manual_seed(42)
    with tempfile.TemporaryDirectory(prefix="rmsnorm-source-") as cache, patch.dict(os.environ, {
        "TORCHINDUCTOR_CACHE_DIR": str(Path(cache) / "inductor"),
        "TRITON_CACHE_DIR": str(Path(cache) / "triton"),
        "TORCHINDUCTOR_DUMP_LAUNCH_PARAMS": "1",
    }):
        cases = [capture_case(directory, case) for case in CASES]
    metadata = {
        "gpu": gpu.name, "sm_count": gpu.multi_processor_count, "torch": torch.__version__,
        "triton": triton.__version__, "cuda": torch.version.cuda,
        **liger_provenance(),
        "liger_settings_module": utils.__file__,
        "source_function": "sweep_rmsnorm.rmsnorm_pytorch", "no_grad": True,
        "compile": {"backend": "inductor", "fullgraph": True, "dynamic": False},
        "snapshots_sha256": snapshots, "cases": cases,
    }
    archive(directory / "launches.json", (json.dumps(metadata, indent=2) + "\n").encode())


if __name__ == "__main__":
    main()
