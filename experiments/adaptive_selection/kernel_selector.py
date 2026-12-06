"""Standalone experimental backend policies. This module never imports GPU libraries."""

import math
from dataclasses import dataclass


FIXED = ("inductor", "liger", "ai_claude")
BACKENDS = FIXED + ("liger_preserve", "eager")
STRATEGIES = (*FIXED, "lookup", "heuristic", "tree", "oracle")


@dataclass(frozen=True, slots=True)
class Workload:
    op: str
    dtype: str
    rows: int = 0
    width: int = 0
    casting: str = ""
    epsilon: float = 0
    layout: str = "contiguous"
    strides: tuple = ()
    batch: int = 0
    sequence: int = 0
    query_heads: int = 0
    kv_heads: int = 0
    may_mutate: bool = False
    output_layout: str = "either"
    exact_rounding: bool = False

    def group(self):
        """Keep dtype, layout, casting and policy variants of the same shape together."""
        if self.op == "rope":
            return self.batch, self.sequence, self.query_heads, self.kv_heads, self.width
        return self.rows, self.width

    def features(self):
        return {
            "rows": self.rows, "width": self.width, "is_bf16": self.dtype == "bf16",
            "gemma_casting": self.casting == "gemma", "epsilon": self.epsilon,
            "strided": self.layout == "strided", "bhsd": self.layout == "bhsd",
            "singleton": self.layout == "both_singleton", "batch": self.batch,
            "sequence": self.sequence, "query_heads": self.query_heads, "kv_heads": self.kv_heads,
            "mutation_allowed": self.may_mutate, "exact_rounding": self.exact_rounding,
            "output_bhsd": self.output_layout == "bhsd", "output_bshd": self.output_layout == "bshd",
            "output_matches_input": self.output_layout == "input",
            "elements": self.rows * self.width,
        }


def dense_in_order(shape, strides, axes):
    extent = 1
    for axis in reversed(axes):
        if shape[axis] > 1 and strides[axis] != extent:
            return False
        extent *= shape[axis]
    return True


def rope_layout(shape, strides):
    bhsd = dense_in_order(shape, strides, (0, 1, 2, 3))
    bshd = dense_in_order(shape, strides, (0, 2, 1, 3))
    return "both_singleton" if bhsd and bshd else "bhsd" if bhsd else "bshd" if bshd else "unsupported"


def extract(op, inputs, *, casting="llama", may_mutate=False, output_layout="either", exact_rounding=False):
    if op not in ("rmsnorm", "swiglu", "rope"):
        raise ValueError(f"Unknown operator {op}")
    x = inputs[0]
    dtype = {"torch.float16": "fp16", "torch.bfloat16": "bf16"}.get(str(x.dtype), "unsupported")
    if op == "rope":
        q, k, cos, sin = inputs
        b, hq, s, d = q.shape
        layout = rope_layout(q.shape, q.stride())
        if (
            layout != rope_layout(k.shape, k.stride()) or (k.shape[0], *k.shape[2:]) != (b, s, d)
            or cos.shape != sin.shape or tuple(cos.shape) != (1, s, d)
            or not cos.is_contiguous() or not sin.is_contiguous() or k.dtype != q.dtype
            or any(t.device != q.device or t.dtype != q.dtype for t in (k, cos, sin))
        ):
            layout = "unsupported"
        return Workload(
            op, dtype, rows=b * s * (hq + k.shape[1]), width=d, layout=layout,
            strides=(q.stride(), k.stride()), batch=b, sequence=s,
            query_heads=hq, kv_heads=k.shape[1], may_mutate=may_mutate, output_layout=output_layout,
        )
    common = dict(op=op, dtype=dtype, rows=math.prod(x.shape[:-1]), width=x.shape[-1])
    if op == "rmsnorm":
        weight = inputs[1]
        layout = "contiguous" if x.is_contiguous() else "strided"
        if tuple(weight.shape) != (x.shape[-1],) or weight.device != x.device or weight.dtype != x.dtype:
            layout = "unsupported"
        return Workload(
            **common, casting=casting, epsilon=float(inputs[2]), layout=layout,
            strides=() if layout == "contiguous" else (tuple(x.shape), x.stride()),
            output_layout=output_layout, exact_rounding=exact_rounding,
        )
    up = inputs[1]
    layout = "contiguous" if (
        x.is_contiguous() and up.is_contiguous() and x.shape == up.shape and x.dtype == up.dtype
        and x.device == up.device
    ) else "unsupported"
    return Workload(**common, layout=layout, output_layout=output_layout, exact_rounding=exact_rounding)


def eligibility(workload, validated):
    """Combine the supported contract with a caller's correctness/layout validation."""
    w = workload
    if w.dtype not in ("fp16", "bf16") or w.layout == "unsupported" or min(w.rows, w.width) < 1:
        return ()
    if w.op == "rmsnorm" and (
        w.casting not in ("llama", "gemma") or not math.isfinite(w.epsilon) or w.epsilon <= 0
    ):
        return ()
    allowed = []
    for backend in BACKENDS:
        if backend not in validated:
            continue
        output = validated[backend]
        if backend == "liger_preserve" and (w.op != "rope" or w.layout == "bhsd"):
            continue
        if w.op == "rope":
            if w.width % 2 or min(w.batch, w.sequence, w.query_heads, w.kv_heads) < 1:
                continue
            if backend == "liger" and w.layout != "bhsd" and not w.may_mutate:
                continue
        if w.op == "rmsnorm" and w.layout == "strided" and w.output_layout == "input":
            if backend in ("liger", "ai_claude"):
                continue
        if w.exact_rounding and backend in ("inductor", "ai_claude"):
            continue
        required = w.layout if w.output_layout == "input" else w.output_layout
        equivalent = output == "both_singleton" and required in ("bhsd", "bshd")
        if required not in ("either", output) and not equivalent:
            continue
        allowed.append(backend)
    return tuple(allowed)


def heuristic(w):
    # Frozen analytical rules. The RTX 3090 has 82 SMs. A one-CTA-per-row kernel
    # exposes fewer than one CTA per SM at very low row counts.
    if w.op == "rope":
        return ("liger", "ai_claude", "inductor") if w.layout != "bhsd" and w.may_mutate else (
            "ai_claude", "inductor", "liger", "liger_preserve",
        )
    if w.op == "rmsnorm":
        if w.rows < 82 or w.layout == "strided" or w.casting == "gemma":
            return ("inductor", "liger", "ai_claude")
        return ("liger", "inductor", "ai_claude")
    if w.rows < 82:  # Claude tiles the flat element range rather than a whole row.
        return ("ai_claude", "inductor", "liger")
    return ("liger", "inductor", "ai_claude")


def choose(strategy, workload, allowed, *, lookup=None, tree=None, truth=None):
    """Return the chosen backend and whether a fallback was required."""
    if not allowed:
        return None, True
    # Eager is a correctness fallback, outside the optimized candidates.
    if strategy in FIXED:
        ranking = ("liger", "liger_preserve") if strategy == "liger" else (strategy,)
    elif strategy == "lookup":
        ranking = lookup.get(workload, ()) if lookup is not None else ()
    elif strategy == "heuristic":
        ranking = heuristic(workload)
    elif strategy == "tree":
        ranking = tree.predict(workload) if tree is not None else ()
    elif strategy == "oracle":
        ranking = ranked(truth or {})
    else:
        raise ValueError(f"Unknown strategy {strategy}")
    preferred = ranking[0] if ranking else None
    for name in (*ranking, *BACKENDS):
        if name in allowed:
            return name, name != preferred
    raise AssertionError("Unknown eligible backend")


class Dispatcher:
    """Execute validated callables using a strategy and an optional metadata cache."""

    def __init__(self, op, backends, validated, *, lookup=None, tree=None, **contract):
        self.op = op
        self.backends = backends
        self.validated = validated
        self.lookup = lookup
        self.tree = tree
        self.contract = contract
        self.cache = {}

    def extract(self, inputs):
        return extract(self.op, inputs, **self.contract)

    def eligible(self, workload):
        return eligibility(workload, self.validated.get(workload, {}))

    def select(self, strategy, workload, allowed):
        if strategy == "oracle":
            raise ValueError("The oracle is an offline comparator")
        return choose(strategy, workload, allowed, lookup=self.lookup, tree=self.tree)[0]

    def __call__(self, strategy, inputs, *, cached=False):
        workload = self.extract(inputs)
        key = strategy, workload
        backend = self.cache.get(key) if cached else None
        if backend is None:
            backend = self.select(strategy, workload, self.eligible(workload))
            if backend is None:
                raise ValueError("No validated backend is eligible for this contract")
            if cached:
                self.cache[key] = backend
        return self.backends[backend](*inputs)


def ranked(times):
    return tuple(sorted((name for name in times if name != "eager"), key=times.get))


@dataclass(slots=True)
class Tree:
    ranking: tuple
    feature: str = ""
    threshold: float = 0
    left: "Tree | None" = None
    right: "Tree | None" = None

    def predict(self, workload):
        if self.left is None:
            return self.ranking
        features = workload.features()
        node = self
        while node.left is not None:
            node = node.left if features[node.feature] <= node.threshold else node.right
        return node.ranking


def fit_tree(examples, max_depth=3, min_leaf=4):
    """Fit a small cost-sensitive tree to training-only normalized kernel latencies."""
    samples = []
    for w, times in examples:
        ranks = ranked(times)
        if ranks:
            fastest = times[ranks[0]]
            samples.append((w.features(), tuple(times.get(name, math.inf) / fastest for name in BACKENDS[:-1])))

    def leaf(rows):
        losses = [
            sum(cost[index] if math.isfinite(cost[index]) else 4.0 for _, cost in rows)
            for index in range(len(BACKENDS) - 1)
        ]
        return min(losses), tuple(sorted(BACKENDS[:-1], key=lambda name: losses[BACKENDS.index(name)]))

    def grow(rows, depth):
        best, ranking = leaf(rows)
        node = Tree(ranking)
        if depth >= max_depth or len(rows) < 2 * min_leaf:
            return node
        split = None
        for feature in rows[0][0]:
            values = sorted({values[feature] for values, _ in rows})
            for threshold in values[:-1]:
                left, right = [], []
                for row in rows:
                    (left if row[0][feature] <= threshold else right).append(row)
                if min(len(left), len(right)) < min_leaf:
                    continue
                cost = leaf(left)[0] + leaf(right)[0]
                if cost < best - 1e-9:
                    best, split = cost, (feature, threshold, left, right)
        if split:
            feature, threshold, left, right = split
            node = Tree(ranking, feature, threshold, grow(left, depth + 1), grow(right, depth + 1))
        return node

    return grow(samples, 0) if samples else Tree(FIXED)
