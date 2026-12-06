"""Build a deduplicated benchmark manifest from observed model invocations."""

from reproduction import require_work_copy

import ast
import csv
import json
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DATASETS = {
    "rmsnorm": "rmsnorm_ai_claude.csv",
    "swiglu": "swiglu_ai_claude.csv",
    "rope": "rope_layout_direct_ai_claude.csv",
}
DTYPES = {"float16": "fp16", "bfloat16": "bf16"}


def signature(event, configs):
    op, dtype = event["operator"], DTYPES[event["model_dtype"]]
    if op == "rmsnorm":
        x = event["input"]
        return dict(
            operator=op, dtype=dtype, n=event["token_count"], width=event["hidden_dim"],
            epsilon=configs[event["model"]]["rms_norm_eps"],
            casting="gemma" if event["model"] == "gemma3_text" else "llama",
            strided=None if x["contiguous"] else {k: x[k] for k in ("shape", "stride")},
        )
    if op == "swiglu":
        if not all(event[k]["contiguous"] for k in ("gate", "up")):
            raise ValueError("SwiGLU manifest requires separate contiguous inputs")
        return dict(operator=op, dtype=dtype, n=event["token_count"], width=event["intermediate_dim"])
    q, k = event["q"], event["k"]
    if q["layout"] != k["layout"]:
        raise ValueError("One layout label cannot describe distinct Q and K layouts")
    return dict(
        operator=op, dtype=dtype, q_shape=q["shape"], k_shape=k["shape"],
        q_stride=q["stride"], k_stride=k["stride"], layout=q["layout"],
        cos_shape=event["cos"]["shape"], cos_stride=event["cos"]["stride"],
        mutation_safe=event["mutation_safety"] == "safe_in_observed_inference_path",
    )


def baseline_key(op, row):
    if op in ("rmsnorm", "swiglu"):
        return (int(row["N"]), int(row["H" if op == "rmsnorm" else "I"]), row["dtype"])
    return (
        *(int(row[k]) for k in ("B", "S", "H_Q", "H_KV", "D")), row["dtype"], row["layout"],
        ast.literal_eval(row["q_input_stride"]), ast.literal_eval(row["k_input_stride"]),
    )


def observed_key(spec):
    op = spec["operator"]
    if op == "rmsnorm" and (
        spec["casting"] != "llama" or spec["epsilon"] != 1e-6 or spec["strided"]
    ):
        return None
    if op in ("rmsnorm", "swiglu"):
        return (spec["n"], spec["width"], spec["dtype"])
    b, hq, s, d = spec["q_shape"]
    return (
        b, s, hq, spec["k_shape"][1], d, spec["dtype"], spec["layout"],
        tuple(spec["q_stride"]), tuple(spec["k_stride"]),
    )


def main():
    require_work_copy()
    baselines = {}
    for op, name in DATASETS.items():
        with (ROOT.parent / "results" / name).open(newline="") as file:
            baselines[op] = {baseline_key(op, row) for row in csv.DictReader(file)}
    runs = json.loads((ROOT / "runs.json").read_text())["runs"]
    configs = {run["model"]: run["config"] for run in runs}
    workloads = {}
    excluded = Counter()
    with (ROOT / "invocations.jsonl").open() as file:
        for line in file:
            event = json.loads(line)
            op = event["operator"]
            if op not in DATASETS:
                excluded[op] += 1
                continue
            spec = signature(event, configs)
            key = json.dumps(spec, sort_keys=True)
            if key not in workloads:
                workloads[key] = {
                    **spec, "covered": observed_key(spec) in baselines[op],
                    "representative_position": (
                        event["cache_length_after_forward"] - 1 if event["phase"] == "decode" else 0
                    ) if op == "rope" else None,
                    "frequencies": Counter(),
                }
            workloads[key]["frequencies"][f"{event['model']}/{event['phase']}"] += 1
    counts = Counter()
    for row in sorted(workloads.values(), key=lambda row: (row["operator"], json.dumps(row, sort_keys=True))):
        counts[row["operator"]] += 1
        row["id"] = f"{row['operator']}-{counts[row['operator']]:03d}"
    ordered = sorted(workloads.values(), key=lambda row: row["id"])
    (ROOT / "benchmark_manifest.json").write_text(json.dumps(ordered, indent=2) + "\n")
    for op in DATASETS:
        rows = [row for row in ordered if row["operator"] == op]
        new = [row for row in rows if not row["covered"]]
        stages = Counter(
            phases[0] if len(phases) == 1 else "both"
            for row in new for phases in [sorted({k.split("/")[1] for k in row["frequencies"]})]
        )
        print(f"{op}: {len(new)} new of {len(rows)} unique, {dict(stages)}")
    print(f"Excluded calls: {dict(excluded)}")


if __name__ == "__main__":
    main()
