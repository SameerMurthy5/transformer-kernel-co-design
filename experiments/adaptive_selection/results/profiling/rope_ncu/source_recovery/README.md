# Recovery of profiled TorchInductor RoPE

The surviving large physical BHSD Triton source matches the original profiled executable PTX. The archive also contains the Inductor wrapper, the matching cache's launcher selection and Triton metadata, and text exports of the recorded PTX for all six profiled Inductor cases.

## Large BHSD provenance

The original Nsight Compute report names the surviving Inductor cache source file. The cached wrapper embeds that same Triton body and checks BF16 Q and K of logical shape `[4,32,8192,128]` and physical BHSD strides `[33554432,1048576,128,1]`. Its launch passes a shared linear domain of 134,217,728 elements, producing one Q and one K output at each logical index. The profiling harness compiled `sweep_rope.rope_pytorch` with `backend="inductor", fullgraph=True, dynamic=False` under `torch.no_grad()`. The reports identify the RTX 3090 and the kernel `triton_poi_fused_add_cat_mul_0`. [Triton source](large_bhsd_inductor_triton.py) · [Cached wrapper](large_bhsd_inductor_wrapper.py) · [Provenance and report hashes](launch_recovery.json)

The cache PTX and the PTX imported from the saved Nsight Compute report match token-for-token in the executable part, after excluding whitespace, comments, source-location directives and debug sections. Both Nsight tools independently record grid `(262144,1,1)`, block `(256,1,1)`, and 22 registers per thread. The surviving `.best_config` points to the matching Triton cache entry and records `XBLOCK=512`, eight warps and one stage. The surviving cache entries are dated after the profiles. Their path, wrapper, executable PTX and launch geometry establish the match. The autotuner timing field belongs to that surviving cache record. The original profile-time autotuner trial history is unavailable. [Profile PTX export](large_bhsd_inductor_profile_ptx.txt) · [Cached PTX](large_bhsd_inductor_cached.ptx) · [Cached selection](large_bhsd_inductor_best_config.json) · [Triton metadata](large_bhsd_inductor_triton_metadata.json)

## Other recorded launches

On small and medium the two launches correspond to Q and K, respectively, based on the indexed elements and launch geometry. On large each launch writes both tensors. Tile sizes below come from the PTX's CTA-ID shift and match the logical linear domain divided by the observed grid. Warps are the recorded block size divided by the 32-thread warp size. Every kernel's grid, block and registers per thread agree between Compute and all five corresponding Systems invocations. [Per-kernel evidence](launch_recovery.json)

| Workload and physical layout | Tile elements | Warps | 1D grid | Triton Python and autotuning evidence |
|---|---|---|---|---|
| Small BHSD | Q 512, K 256 | Q 8, K 4 | Q 256, K 128 | Profile PTX only |
| Small BSHD | Q 512, K 256 | Q 8, K 4 | Q 256, K 128 | Profile PTX only |
| Medium BHSD | Q 512, K 512 | Q 8, K 8 | Q 16,384, K 4,096 | Profile PTX only |
| Medium BSHD | Q 512, K 1,024 | Q 8, K 4 | Q 16,384, K 2,048 | Profile PTX only |
| Large BHSD | Q/K 512 | 8 | 262,144 | Matching Triton Python, wrapper, cached selection and PTX |
| Large BSHD | Q/K 512 | 8 | 262,144 | Profile PTX only |

The Python source paths referenced by the five other profiles are absent from the searched caches and artifacts. The reports retain PTX but contain no embedded Triton Python. Stages and autotuning selections for those five cases remain unverified beyond the tile and warps established above.

## Verification of the paper's data-reuse claim

In the recovered large BHSD Triton, `x3=xindex` indexes individual output elements. The unshifted Q and K loads are `tmp0` and `tmp20`. Separate masked loads at head offsets `+64` and `-64` supply the rotated partner for each output element (`tmp8`, `tmp15`, `tmp22`, and `tmp26`). The masks pick one partner per element. Claude's original `generated/rope_claude/implementation.py` at lines 48–69 loads `x1` and `x2` together and reuses both in `o1 = x1 * c1 - x2 * s1` and `o2 = x2 * c2 + x1 * s2` before storing the two halves. This confirms the source-level claim for profiled large BHSD. It does not assign physical DRAM traffic to an individual source load. [Recovered loads and stores](large_bhsd_inductor_triton.py#L23-L58)

The PTX files ending in `_profile_ptx.txt` are text exports from existing reports. For example, from the experiment directory:

```bash
/opt/nvidia/nsight-compute/2024.3.2/ncu \
  --import results/profiling/rope_ncu/large_bhsd_inductor.ncu-rep \
  --page source --print-source ptx
```
