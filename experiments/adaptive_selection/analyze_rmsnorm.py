from reproduction import require_work_copy

require_work_copy()

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path


# File paths
BASE_DIR = Path(__file__).parent
RESULTS_DIR = BASE_DIR / "results"
PLOTS_DIR = RESULTS_DIR / "plots"

PLOTS_DIR.mkdir(parents=True, exist_ok=True)

# Load benchmark results
df = pd.read_csv(RESULTS_DIR / "rmsnorm.csv")

print("Total benchmark entries:", len(df))
print("\nFirst five entries:")
print(df.head())

# Keep only correct implementations with valid timings
df = df[
    (df["correct"] == True)
    & df["latency_us"].notna()
].copy()

print("\nValid benchmark entries:", len(df))


# Convert backend measurements into separate columns
performance = df.pivot(
    index=["N", "H", "dtype"],
    columns="backend",
    values="latency_us"
).reset_index()

# Calculate relative performance
performance["liger_vs_inductor"] = (
    performance["inductor"] / performance["liger"]
)

performance["liger_vs_eager"] = (
    performance["eager"] / performance["liger"]
)

performance["inductor_vs_eager"] = (
    performance["eager"] / performance["inductor"]
)

print("\nPerformance table:")
print(performance.to_string(index=False))


TIE_THRESHOLD = 0.03


def classify_winner(row):
    liger = row["liger"]
    inductor = row["inductor"]

    relative_gap = (
        max(liger, inductor) / min(liger, inductor)
    ) - 1

    if relative_gap <= TIE_THRESHOLD:
        return "tie"

    if liger < inductor:
        return "liger"

    return "inductor"


performance["winner"] = performance.apply(
    classify_winner,
    axis=1
)

print("\nBackend winner counts:")
print(performance["winner"].value_counts())


# Generate speedup heatmaps for each datatype
for dtype in ["bf16", "fp16"]:

    subset = performance[
        performance["dtype"] == dtype
    ]

    heatmap_data = subset.pivot(
        index="N",
        columns="H",
        values="liger_vs_inductor"
    )

    plt.figure(figsize=(8, 6))

    sns.heatmap(
        heatmap_data,
        annot=True,
        fmt=".3f",
        cmap="RdBu",
        center=1.0,
        vmin=0.9,
        vmax=1.1,
        linewidths=0.5,
        cbar_kws={
            "label": "Inductor latency / Liger latency"
        }
    )

    plt.title(f"RMSNorm: Liger vs. Inductor ({dtype.upper()})")
    plt.xlabel("Hidden Dimension (H)")
    plt.ylabel("Token Count (N)")

    plt.tight_layout()

    plt.savefig(
        PLOTS_DIR / f"rmsnorm_{dtype}_heatmap.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

# Generate latency scaling plots
for dtype in ["bf16", "fp16"]:

    subset = df[df["dtype"] == dtype]

    fig, axes = plt.subplots(
        2, 2,
        figsize=(12, 9),
        sharex=True
    )

    for ax, h in zip(
        axes.flatten(),
        sorted(subset["H"].unique())
    ):

        shape_data = subset[subset["H"] == h]

        sns.lineplot(
            data=shape_data,
            x="N",
            y="latency_us",
            hue="backend",
            marker="o",
            ax=ax
        )

        ax.set_xscale("log", base=2)
        ax.set_yscale("log")

        ax.set_title(f"H = {h}")
        ax.set_xlabel("Token Count (N)")
        ax.set_ylabel("Latency (us)")
        ax.grid(True, alpha=0.3)

    fig.suptitle(
        f"RMSNorm Latency Scaling ({dtype.upper()})"
    )

    plt.tight_layout()

    plt.savefig(
        PLOTS_DIR / f"rmsnorm_{dtype}_latency.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

# Perfect backend selection
performance["oracle_latency"] = performance[
    ["inductor", "liger"]
].min(axis=1)

total_liger = performance["liger"].sum()
total_inductor = performance["inductor"].sum()
total_oracle = performance["oracle_latency"].sum()

print("\nAggregate performance:")
print(f"Always Liger:    {total_liger:.3f} us")
print(f"Always Inductor: {total_inductor:.3f} us")
print(f"Oracle:          {total_oracle:.3f} us")

print("\nOracle speedup:")
print(
    f"vs. Liger:    "
    f"{total_liger / total_oracle:.6f}x"
)

print(
    f"vs. Inductor: "
    f"{total_inductor / total_oracle:.6f}x"
)

print(
    f"\nOracle latency reduction vs. Liger: "
    f"{100 * (1 - total_oracle / total_liger):.4f}%"
)

print(f"\nPlots saved to: {PLOTS_DIR}")
