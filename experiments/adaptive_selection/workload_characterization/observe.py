"""Record metadata from native Hugging Face decoder-only forward execution."""

from reproduction import require_work_copy

import csv
import functools
import importlib
import json
import math
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import torch
import transformers
from torch.nn import functional as F
from transformers import Gemma3TextConfig, Gemma3TextModel, LlamaConfig, LlamaModel, Qwen3Config, Qwen3Model


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT.parent / "results"
CASES = ((1, 128), (4, 512), (2, 257))
DECODE_STEPS = 3
DTYPES = (torch.float16, torch.bfloat16)
CONFIGS = {
    "llama": (LlamaConfig, LlamaModel, dict(
        hidden_size=4096, intermediate_size=14336, num_attention_heads=32,
        num_key_value_heads=8, head_dim=128, rms_norm_eps=1e-5,
    )),
    "qwen3": (Qwen3Config, Qwen3Model, dict(
        hidden_size=1024, intermediate_size=3072, num_attention_heads=16,
        num_key_value_heads=8, head_dim=128, rope_theta=1_000_000,
    )),
    "gemma3_text": (Gemma3TextConfig, Gemma3TextModel, dict(
        hidden_size=2560, intermediate_size=10240, num_attention_heads=8,
        num_key_value_heads=4, head_dim=256, layer_types=["sliding_attention", "full_attention"],
    )),
}
GRID_COLUMNS = {
    "rmsnorm": ("N", "H", "dtype"),
    "swiglu": ("N", "I", "dtype"),
    "rope": ("B", "S", "H_Q", "H_KV", "D", "dtype", "layout"),
}


def metadata(tensor):
    return {
        "shape": tuple(tensor.shape), "stride": tensor.stride(),
        "dtype": str(tensor.dtype).removeprefix("torch."), "contiguous": tensor.is_contiguous(),
    }


def dense_in_order(tensor, slow_to_fast):
    expected = 1
    for dim in reversed(slow_to_fast):
        size = tensor.shape[dim]
        if size != 1 and tensor.stride(dim) != expected:
            return False
        expected *= size
    return True


def rope_metadata(tensor):
    bhsd = dense_in_order(tensor, (0, 1, 2, 3))
    bshd = dense_in_order(tensor, (0, 2, 1, 3))
    layout = "both_singleton" if bhsd and bshd else "bhsd" if bhsd else "bshd" if bshd else "other_strided"
    return {**metadata(tensor), "layout": layout}


def load_grids():
    grids = {}
    for operator, columns in GRID_COLUMNS.items():
        filename = "rope_layout_direct.csv" if operator == "rope" else f"{operator}.csv"
        with (RESULTS / filename).open(newline="") as file:
            grids[operator] = {tuple(row[column] for column in columns) for row in csv.DictReader(file)}
    return grids


class Observer:
    def __init__(self, architecture, config, grids, events):
        self.architecture = architecture
        self.config = config
        self.grids = grids
        self.events = events
        self.context = {}
        self.attention = None
        self.value_storage = None
        self.mlp_gates = {}
        self.activation = config.hidden_activation if architecture == "gemma3_text" else config.hidden_act

    def record(self, operator, module, **details):
        self.events.append({
            "model": self.architecture, **self.context, "operator": operator, "module": module, **details,
        })

    def on_grid(self, operator, *dimensions):
        return tuple(map(str, dimensions)) in self.grids[operator]

    def rmsnorm(self, name, _module, args):
        x = args[0]
        rows, width = math.prod(x.shape[:-1]), x.shape[-1]
        dtype = "fp16" if x.dtype == torch.float16 else "bf16"
        self.record(
            "rmsnorm", name, input=metadata(x), token_count=rows, hidden_dim=width,
            row_kind="token_head" if name.endswith((".q_norm", ".k_norm")) else "token",
            synthetic_grid_match=x.is_contiguous() and self.on_grid("rmsnorm", rows, width, dtype),
        )

    def gate(self, layer, _module, args):
        self.mlp_gates[layer] = metadata(args[0])

    def up(self, layer, _module, _args, output):
        gate = self.mlp_gates.pop(layer)
        up = metadata(output)
        rows, width = math.prod(output.shape[:-1]), output.shape[-1]
        dtype = "fp16" if output.dtype == torch.float16 else "bf16"
        operator = "swiglu" if self.activation == "silu" else "geglu" if "gelu" in self.activation else "gated_mlp"
        self.record(
            operator, f"layers.{layer}.mlp", gate=gate, up=up, activation=self.activation,
            token_count=rows, intermediate_dim=width,
            synthetic_grid_match=(
                operator == "swiglu" and gate["contiguous"] and up["contiguous"]
                and self.on_grid("swiglu", rows, width, dtype)
            ),
        )

    def begin_attention(self, layer, module, _args):
        self.attention = (f"layers.{layer}.self_attn", getattr(module, "layer_type", None))
        self.value_storage = None

    def end_attention(self, _module, _args, _output):
        self.attention = None
        self.value_storage = None

    def value_projected(self, _module, _args, value):
        self.value_storage = value.untyped_storage().data_ptr()

    def rope(self, original, q, k, cos, sin, *args, **kwargs):
        if self.attention is None:
            raise RuntimeError("RoPE helper was called outside an instrumented attention module")
        name, layer_type = self.attention
        q_input, k_input = rope_metadata(q), rope_metadata(k)
        q_ptr, k_ptr = q.untyped_storage().data_ptr(), k.untyped_storage().data_ptr()
        independent_qkv = self.value_storage is not None and len({q_ptr, k_ptr, self.value_storage}) == 3
        b, hq, s, d = q.shape
        hkv = k.shape[1]
        dtype = "fp16" if q.dtype == torch.float16 else "bf16"
        q_out, k_out = original(q, k, cos, sin, *args, **kwargs)
        self.record(
            "rope", name, layer_type=layer_type, q=q_input, k=k_input,
            cos=metadata(cos), sin=metadata(sin), q_out=rope_metadata(q_out), k_out=rope_metadata(k_out),
            query_heads=hq, kv_heads=hkv, head_dim=d, sequence=s, independent_qkv_storage=independent_qkv,
            # This source audit applies to the pinned unpatched model paths in inference mode.
            mutation_safety=(
                "safe_in_observed_inference_path"
                if torch.is_inference_mode_enabled() and independent_qkv and transformers.__version__ == "5.0.0"
                else "unknown"
            ),
            synthetic_grid_match=(
                q_input["layout"] == k_input["layout"]
                and self.on_grid("rope", b, s, hq, hkv, d, dtype, q_input["layout"])
            ),
        )
        return q_out, k_out

    def sdpa(self, original, query, key, value, *args, **kwargs):
        if self.attention is not None:
            name, layer_type = self.attention
            self.record(
                "sdpa", name, layer_type=layer_type, q=rope_metadata(query), k=rope_metadata(key),
                v=rope_metadata(value), enable_gqa=bool(kwargs.get("enable_gqa", False)),
                has_mask=kwargs.get("attn_mask") is not None,
            )
        return original(query, key, value, *args, **kwargs)

    def instrument(self, model, stack):
        modeling = importlib.import_module(type(model).__module__)
        stack.enter_context(patch.object(modeling, "apply_rotary_pos_emb", functools.partial(self.rope, modeling.apply_rotary_pos_emb)))
        stack.enter_context(patch.object(F, "scaled_dot_product_attention", functools.partial(self.sdpa, F.scaled_dot_product_attention)))
        for name, module in model.named_modules():
            if type(module).__name__.endswith("RMSNorm"):
                stack.callback(module.register_forward_pre_hook(functools.partial(self.rmsnorm, name)).remove)
        for index, layer in enumerate(model.layers):
            stack.callback(layer.self_attn.register_forward_pre_hook(functools.partial(self.begin_attention, index)).remove)
            stack.callback(layer.self_attn.register_forward_hook(self.end_attention).remove)
            stack.callback(layer.self_attn.v_proj.register_forward_hook(self.value_projected).remove)
            stack.callback(layer.mlp.act_fn.register_forward_pre_hook(functools.partial(self.gate, index)).remove)
            stack.callback(layer.mlp.up_proj.register_forward_hook(functools.partial(self.up, index)).remove)


@torch.inference_mode()
def run(model_name, dtype, grids, events, runs):
    config_class, model_class, representative = CONFIGS[model_name]
    config = config_class(
        vocab_size=256, num_hidden_layers=2, max_position_embeddings=2048, **representative,
    )
    model = model_class(config).eval().to(device="cuda", dtype=dtype)
    observer = Observer(model_name, config, grids, events)
    runs.append({
        "model": model_name, "dtype": str(dtype).removeprefix("torch."),
        "attention_backend": config._attn_implementation, "config": config.to_dict(),
    })
    print(f"{model_name} {dtype} attention={config._attn_implementation}", flush=True)
    with ExitStack() as stack:
        observer.instrument(model, stack)
        for batch, prompt in CASES:
            cache = None
            for step in range(DECODE_STEPS + 1):
                sequence = 1 if step else prompt
                inputs = torch.randint(4, config.vocab_size, (batch, sequence), device="cuda")
                observer.context = {
                    "model_dtype": str(dtype).removeprefix("torch."),
                    "phase": "decode" if step else "prefill", "step": step,
                    "batch": batch, "prompt_length": prompt,
                    "input_sequence": sequence, "attention_backend": config._attn_implementation,
                }
                first = len(events)
                output = model(input_ids=inputs, past_key_values=cache, use_cache=True)
                cache = output.past_key_values
                torch.cuda.synchronize()
                if cache is None:
                    raise RuntimeError(f"No KV cache returned by {model_name}")
                if int(cache.get_seq_length()) != prompt + step:
                    raise RuntimeError(f"Unexpected KV length from {model_name} at step {step}")
                new_events = events[first:]
                for event in new_events:
                    event["cache_class"] = type(cache).__name__
                    event["cache_length_after_forward"] = int(cache.get_seq_length())
                counts = Counter(e["operator"] for e in new_events)
                if counts["rope"] != 2 or (config._attn_implementation == "sdpa" and counts["sdpa"] != 2):
                    raise RuntimeError(f"Missed attention calls in {model_name}: {counts}")
                if observer.mlp_gates:
                    raise RuntimeError(f"Unpaired MLP inputs in {model_name}: {observer.mlp_gates}")
                del output
    del model


def main():
    require_work_copy()
    if transformers.__version__ != "5.0.0":
        raise RuntimeError("This source audit targets Transformers 5.0.0")
    gpu = torch.cuda.get_device_name(0)
    if not gpu.endswith("RTX 3090"):
        raise RuntimeError(f"Expected RTX 3090, got {gpu}")
    torch.manual_seed(42)
    grids = load_grids()
    events, runs = [], []
    for model in CONFIGS:
        for dtype in DTYPES:
            run(model, dtype, grids, events, runs)
    with (ROOT / "invocations.jsonl").open("x") as file:
        for event in events:
            file.write(json.dumps(event) + "\n")
    with (ROOT / "runs.json").open("x") as file:
        json.dump({"gpu": gpu, "torch": torch.__version__, "transformers": transformers.__version__,
                   "cases": CASES, "decode_steps": DECODE_STEPS, "runs": runs}, file, indent=2)


if __name__ == "__main__":
    main()
