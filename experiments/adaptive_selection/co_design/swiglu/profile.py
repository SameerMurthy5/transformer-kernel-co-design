"""Capture the original SwiGLU benchmark backends and their native launches."""

from reproduction import liger_provenance, require_work_copy, select_rtx3090

import argparse
import hashlib
import inspect
import json
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F
import triton
from torch._inductor.runtime import triton_heuristics
from torch._inductor.utils import run_and_get_code

from generated.swiglu_claude.implementation import swiglu_triton
from liger_kernel.ops.utils import calculate_settings
from sweep_swiglu import LigerSiLUMulFunction, swiglu_liger, swiglu_pytorch, validate


WORKLOADS = {
    "decode": (2, 14336, "fp16"),
    "small": (128, 4096, "fp16"),
    "medium": (2048, 11008, "bf16"),
    "large": (8192, 14336, "bf16"),
}
BACKENDS = ("liger", "inductor", "ai_claude")


def archive(path, content):
    if path.is_file():
        if path.read_bytes() != content:
            raise ValueError(f"Existing source differs at {path}. Use a new capture directory.")
    else:
        with path.open("xb") as file:
            file.write(content)
    return hashlib.sha256(content).hexdigest()


def capture_inductor(fn, gate, up, labels, directory):
    launches = []

    def capture(_args, _kwargs, launcher, name, grid):
        config = launcher.config
        launches.append(dict(kernel=name, grid=grid, tile_constants=config.kwargs,
                             warps=config.num_warps, stages=config.num_stages,
                             registers_per_thread=launcher.n_regs, reported_spills=launcher.n_spills,
                             shared_memory_bytes=launcher.shared))

    with patch.dict("os.environ", {"TORCHINDUCTOR_DUMP_LAUNCH_PARAMS": "1"}), patch.object(
        triton_heuristics, "_dump_launch_params", capture
    ):
        output, sources = run_and_get_code(fn, gate, up)
    if len(sources) != 1 or len(launches) != 1 or output.shape != gate.shape or output.dtype != gate.dtype:
        raise RuntimeError(f"Unexpected emitted code or launch count for {labels}: {launches}")
    del output
    directory.mkdir(parents=True, exist_ok=True)
    code = f"{labels['workload']}_inductor.py"
    snapshots = {
        "liger_swiglu.py": Path(inspect.getfile(LigerSiLUMulFunction)).read_bytes(),
        "liger_calculate_settings.txt": inspect.getsource(calculate_settings).encode(),
        "claude_swiglu.py": Path(inspect.getfile(swiglu_triton)).read_bytes(),
        code: sources[0].encode(),
    }
    hashes = {name: archive(directory / name, contents) for name, contents in snapshots.items()}
    metadata = dict(
        **labels, torch=torch.__version__, triton=triton.__version__, cuda=torch.version.cuda,
        **liger_provenance(),
        expression="sweep_swiglu.swiglu_pytorch", no_grad=True,
        compile=dict(backend="inductor", fullgraph=True, dynamic=False),
        source_hashes=hashes, launches=launches,
    )
    archive(directory / f"{labels['workload']}_launch.json", (json.dumps(metadata, indent=2) + "\n").encode())


@torch.no_grad()
def profile(workload, backend, invocations, source_dir):
    gpu = select_rtx3090()
    torch.manual_seed(42)
    n, width, dtype_name = WORKLOADS[workload]
    dtype = torch.float16 if dtype_name == "fp16" else torch.bfloat16
    gate = torch.randn(n, width, device="cuda", dtype=dtype)
    up = torch.randn_like(gate)
    labels = dict(workload=workload, n=n, width=width, dtype=dtype_name, backend=backend, gpu=gpu.name)

    if backend == "inductor":
        fn = torch.compile(swiglu_pytorch, backend="inductor", fullgraph=True, dynamic=False)
        if source_dir:
            capture_inductor(fn, gate, up, labels, source_dir)
    else:
        fn = {"liger": swiglu_liger, "ai_claude": swiglu_triton}[backend]

    reference = F.silu(gate.float()) * up.float()
    checks, contract_ok = validate(fn, gate, up, reference)
    del reference
    print(json.dumps(dict(**labels, checks=checks, contract_ok=contract_ok)), flush=True)
    if not checks["correct"] or not contract_ok:
        raise RuntimeError(f"Preflight failed for {workload}/{backend}: {checks}")

    for _ in range(5):
        fn(gate, up)
    torch.cuda.synchronize()
    with torch.cuda.nvtx.range("swiglu_capture"):
        for i in range(1, invocations + 1):
            with torch.cuda.nvtx.range(f"swiglu/{workload}/{backend}/{i}"):
                output = fn(gate, up)
            torch.cuda.synchronize()
            del output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workload", choices=WORKLOADS, required=True)
    parser.add_argument("--backend", choices=BACKENDS, required=True)
    parser.add_argument("--invocations", type=int, default=5)
    parser.add_argument("--source-dir", type=Path)
    args = parser.parse_args()
    require_work_copy(args.source_dir)
    if args.invocations < 1:
        parser.error("--invocations must be positive")
    profile(args.workload, args.backend, args.invocations, args.source_dir)
