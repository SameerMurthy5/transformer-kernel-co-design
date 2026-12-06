# Transformer workload characterization

The RTX 3090 run used Python 3.11 and PyTorch 2.8.0+cu128 from `liger-project`, with Transformers 5.0.0 loaded from a temporary dependency directory. The three native Hugging Face text decoder models were randomly initialized with two layers and a 256-token vocabulary. The runs used FP16 and BF16, prefill at (batch, prompt length) of (1,128), (4,512), and (2,257), followed by three single-token steps per prompt using the native DynamicCache. The attention implementation selected by Transformers was SDPA in all runs. Models ran in evaluation and inference mode. The instrumentation read tensor metadata and transient storage identities without adding tensor copies or reordering inputs.

| Model | Hidden width | Gated MLP width | Q/KV heads | Head dimension | Attention layers in sample |
|---|---:|---:|---|---:|---|
| LLaMA | 4096 | 14336 | 32/8 | 128 | Full, full |
| Qwen3 | 1024 | 3072 | 16/8 | 128 | Full, full |
| Gemma 3 text | 2560 | 10240 | 8/4 | 256 | Sliding, full |

### RoPE input layouts and downstream attention

- All **36 prefill RoPE calls** received physical BSHD Q and K as logically BHSD tensors. Zero prefill calls had physical BHSD storage. For example, the LLaMA BF16 `[1,32,128,128]` Q tensor arrived with stride `(524288,128,4096,1)`.
- All **108 decode RoPE calls** received single-token Q and K. With S=1 both BHSD and BSHD meet the contiguity definition. LLaMA Q at B=1 arrived with stride `(4096,128,4096,1)` and left RoPE with stride `(4096,128,128,1)`. This changes the singleton stride without introducing a distinct BHSD physical layout. Decode RoPE acts on the new token before cache update.
- RoPE outputs were BSHD in prefill. SDPA received the BSHD query and a BHSD key after cache update across all prefill runs. During decode it received the singleton-layout query and a BHSD key with the accumulated context length. Every observed SDPA call used native GQA and had no explicit mask. Thus BHSD-only output is unnecessary for the observed query path. Alternate RoPE output layouts and other fused attention implementations were outside the experiment. The Gemma 3 prompts stayed within its sliding window, so the study did not exercise window eviction.

### Input preservation audit

In the inspected Transformers 5.0.0 forwards, LLaMA projects Q and K separately and transposes their logical axes. Qwen3 additionally normalizes Q/K before the transpose. Gemma 3 normalizes the transposed tensors before RoPE. Each attention function immediately rebinds the Q/K locals to the RoPE results, passes the rotated K and separate V to the cache update, and uses the rotated Q for attention. The pre-RoPE Q/K values have no later consumer in these paths. The observations confirmed independent Q, K, and V storage in every call. Under these scoped inference paths, preservation of pre-RoPE Q/K is unnecessary. Cosine and sine still need preservation because the model reuses positional embeddings, including across layers. Safety is unknown for training, patched/fused projections, alternative model integrations, or alternate cache/attention implementations outside this run. No in-place backend was substituted into a model.

### Invocation frequencies and grid coverage

| Model | RMSNorm calls per two-layer forward | SwiGLU calls | GeGLU calls | RoPE calls |
|---|---:|---:|---:|---:|
| LLaMA | 5 | 2 | 0 | 2 |
| Qwen3 | 9 | 2 | 0 | 2 |
| Gemma 3 text | 13 | 0 | 2 | 2 |

Counts are the same in prefill and per decode step. Each model contributed 24 forwards, totaling 72 forwards and 1080 observations including SDPA. Qwen3 and Gemma 3 each included two Q/K head-normalization calls per layer. Gemma 3's prefill head norms took strided tensors, while Qwen3's took contiguous tensors. Gemma 3 uses GELU gating and has no SwiGLU calls in this sample. Its RMSNorm also uses a weight offset and different casting semantics from Llama-style RMSNorm.

- **RMSNorm:** 40 of 648 calls matched the grid dimensions, dtype, and contiguity. These were LLaMA and Qwen3 token norms at 128 or 2048 tokens. Q/K head norms at widths 128 and 256, Gemma 3 token norms at width 2560, and the 514-token and decode cases were outside.
- **SwiGLU:** 8 of 96 calls matched. All were LLaMA at 128 or 2048 tokens with width 14336. Qwen3's width 3072, the 514-token case, and all decode token counts were outside. The 48 Gemma 3 GeGLU calls are a separate operator.
- **RoPE:** 8 of 144 calls matched. All were LLaMA BSHD prefill at (B,S)=(1,128) or (4,512), 32/8 heads, D=128. Qwen3's 16/8 heads, Gemma 3's 8/4 heads and D=256, B=2/S=257, and every S=1 decode case were outside.

Overlap means the recorded shape, dtype, and relevant layout match a benchmark row. It carries no numerical-contract or latency equivalence guarantee. The observed counts describe this study design and do not estimate production traffic frequencies.

### Artifacts and reproduction

- [Per-invocation metadata](invocations.jsonl) and [model configurations](runs.json)
- [Operator call counts](operator_calls.csv), [workload signatures and grid coverage](workload_signatures.csv), and [RoPE and SDPA layouts](rope_attention_layouts.csv)
- [Observer](observe.py) and [summary script](summarize.py)

```bash
conda activate liger-project
python -m pip install --target /tmp/liger-rope-workload-transformers-5.0.0 transformers==5.0.0
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 \
  PYTHONPATH=/tmp/liger-rope-workload-transformers-5.0.0 \
  python workload_characterization/observe.py
python workload_characterization/summarize.py
```

The observer creates its two raw output files exclusively. Archive existing raw results before collecting another run from the same directory.

## Trace-derived benchmark expansion

The [benchmark manifest](benchmark_manifest.json) was derived from `invocations.jsonl`. It records exact signatures and invocation counts by model and phase. The [planner](plan_benchmarks.py) compares against the four-backend synthetic CSVs and reuses an existing row only when its workload contract matches. The proposed and executed set contains 124 new workloads, with 12 additional signatures covered by earlier runs.

| Operator | New prefill | New decode | New total | Previously covered |
|---|---:|---:|---:|---:|
| RMSNorm | 38 | 34 | 72 | 4 |
| SwiGLU | 8 | 12 | 20 | 4 |
| RoPE | 14 | 18 | 32 | 4 |

- RMSNorm flattens contiguous tensors into their observed number of rows. Strided Gemma 3 head norms retain their recorded ranks and strides, and eligibility requires retaining their physical output order because that output immediately determines RoPE layout. LLaMA uses the traced 1e-5 epsilon, Qwen3 and Gemma 3 use 1e-6. Gemma 3 uses FP32 arithmetic with a unit weight offset. Eager and Inductor use that expression, Liger uses its Gemma casting mode and offset, and the original Claude wrapper receives `weight.float() + 1` inside the timed call. The common tolerance checks the mathematical result. Claude's final-only cast still differs from exact Llama-style staged rounding.
- SwiGLU uses the traced contiguous rows and intermediate widths for LLaMA and Qwen3. Gemma 3 GeGLU is a different activation and stays outside this experiment.
- RoPE recreates the recorded Q/K strides with synthetic values. S=1 is one equivalent-layout case per distinct shape, dtype, and recorded stride, independent of the parent prompt length or decode step. A nonzero position from the trace is used for each decode signature to avoid timing and validating an identity rotation. The position coefficients use the existing synthetic formula. This is a test of the rotation with supplied coefficients rather than the models' RoPE table generation. Raw Liger is timed where the audited inference path permits mutation. Its existing preservation wrapper is also evaluated. Shape, dtype, supported output layout, embedding preservation, and finite post-trial values are checked.

The [runner](benchmark_observed.py) uses the existing FP32 references and validation helpers and keeps the standardized `do_bench` 50/100 ms timing, three randomized trials, and median of trial medians. The [analyzer](analyze_benchmarks.py) computes same-run oracles and joins the 12 covered cases to the earlier synthetic measurements. Trace-weighted estimates sum one measured operator latency for each observed call. They describe the mix of this trace, with the actual sample frequency of each phase, and exclude end-to-end attention, projections, KV cache work, and dispatcher overhead. Fixed-backend totals with incomplete eligibility report their call coverage and compare with the oracle on that same subset.

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
python -m workload_characterization.plan_benchmarks
for op in rmsnorm swiglu rope; do
    python -m workload_characterization.benchmark_observed --operator "$op"
done
python -m workload_characterization.analyze_benchmarks
```

### Expansion results

All 528 new backend rows passed the FP32 comparison and no compilation or timing failures occurred. Inductor was eligible on all 72 RMSNorm signatures. Liger and Claude were eligible on 60 each. Both returned contiguous outputs for 12 strided Gemma 3 head-normalization signatures, changing the physical order presented to RoPE, so these rows were excluded under the layout-preserving contract. All three optimized SwiGLU candidates were eligible on all 20 cases. Claude preserved all inputs and the recorded physical layouts on all 32 new RoPE cases. Raw Liger mutated Q and K on every one of these cases, including S=1. Liger Preserve passed the input-preserving contract on every case.

| Trace policy and operator | Calls | Best fully eligible fixed backend | Fixed total (µs) | Oracle without Claude (µs) | Oracle with Claude (µs) |
|---|---:|---|---:|---:|---:|
| RMSNorm | 648 | Inductor | 4027.328 | 3970.912 | 3959.920 |
| SwiGLU | 96 | Claude | 1657.792 | 1660.928 | 1647.616 |
| RoPE, observed mutation permission | 144 | Liger | 1083.264 | 1083.264 | 1083.264 |
| RoPE, preservation required | 144 | Claude | 1153.536 | 1358.720 | 1153.536 |

The trace-weighted oracle improvements over the best fully eligible fixed backend were 1.67% for RMSNorm and 0.61% for SwiGLU. The RoPE oracle matched the corresponding fixed backend under each policy. Adding Claude to the eligible set reduced the old oracle totals by 0.277% for RMSNorm, 0.801% for SwiGLU, and 15.10% for preservation-required RoPE. With the observed mutation permission, raw Liger matched the RoPE oracle before and after adding Claude.

- **RMSNorm:** Claude's two new oracle wins both occurred during decode. The FP16 Qwen3 head norm at 16 rows × 128 was 3.072 µs with Claude versus 3.424 µs for the previous oracle, with disjoint trial ranges. The other win beyond 3% had overlapping ranges. Gemma 3's FP32 offset adapter was included in Claude's timing. Inductor remained the only optimized backend covering all traced RMSNorm calls.
- **SwiGLU:** Claude improved the exact oracle on five new workloads. Four were wins beyond 3%, all in decoding. One had disjoint trial ranges: LLaMA FP16 at 2 rows × 14336, 3.776 µs versus 4.096 µs for the previous oracle. Prefill was almost entirely within the near-tie band.
- **RoPE:** Raw Liger was fastest or tied on every new prefill and decode case when mutation was permitted. Claude beat the original preservation oracle beyond 3% on all 32 new cases, with disjoint trial ranges. Under that policy the trace-weighted mean fell from 5.413 to 4.082 µs per decode call and from 21.502 to 19.797 µs per prefill call. The preservation policy is a separate scenario from the observed inference paths.

The margin band and trial ranges are descriptive. No end-to-end dispatch overhead was included. Unsupported cases outside this experiment include Gemma 3 GeGLU, alternative cache or attention contracts, and exact Llama staged-rounding equivalence for the final-cast Claude RMSNorm.

[New backend measurements](observed_backend_results.csv) · [Workload winners and oracle comparisons](observed_workload_comparison.csv) · [Trace-weighted estimates by model and phase](trace_weighted_latency.csv)
