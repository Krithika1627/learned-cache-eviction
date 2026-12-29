import matplotlib
matplotlib.use("Agg")

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

INPUT = Path("experiments/summary_all_cells.csv")
OUTPUT = Path("docs/results.png")

df = pd.read_csv(INPUT)

required = {
    "cluster",
    "capacity_percent",
    "best_online",
    "best_online_hit_ratio",
    "learned_hit_ratio",
    "belady_hit_ratio",
    "points_over_best",
}

missing = required - set(df.columns)
if missing:
    raise ValueError(f"Missing CSV columns: {sorted(missing)}")

clusters = ["cluster052", "cluster029", "cluster017"]
capacities = [0.1, 1, 5, 10]

fig, axes = plt.subplots(
    1, 3,
    figsize=(15, 5.5),
    sharey=True
)

x = np.arange(len(capacities))
width = 0.23

colors = {
    "best": "#9aa5b1",
    "learned": "#2f6fdb",
    "belady": "#2e9d5b",
}

for ax, cluster in zip(axes, clusters):
    subset = (
        df[df["cluster"] == cluster]
        .set_index("capacity_percent")
        .reindex(capacities)
    )

    if subset.isna().any().any():
        raise ValueError(f"Incomplete results for {cluster}")

    best = subset["best_online_hit_ratio"].to_numpy() * 100
    learned = subset["learned_hit_ratio"].to_numpy() * 100
    belady = subset["belady_hit_ratio"].to_numpy() * 100
    gains = subset["points_over_best"].to_numpy()
    policies = subset["best_online"].to_numpy()

    ax.bar(
        x - width, best, width,
        label="Best online",
        color=colors["best"]
    )
    ax.bar(
        x, learned, width,
        label="Learned",
        color=colors["learned"]
    )
    ax.bar(
        x + width, belady, width,
        label="Belady OPT",
        color=colors["belady"]
    )

    # Name the best online policy above each gray bar.
    for i, policy in enumerate(policies):
        ax.text(
            x[i] - width,
            best[i] + 1,
            policy,
            ha="center",
            va="bottom",
            fontsize=8,
            rotation=45
        )

    # Show the learned policy's gain in percentage points.
    for i, gain in enumerate(gains):
        ax.text(
            x[i],
            learned[i] + 1,
            f"+{gain:.1f}",
            ha="center",
            va="bottom",
            fontsize=8,
            fontweight="bold"
        )

    ax.set_title(cluster.replace("cluster", "Cluster "), fontsize=12)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{c:g}%" for c in capacities])
    ax.set_xlabel("Cache capacity")
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

axes[0].set_ylabel("Hit ratio (%)")
axes[0].set_ylim(0, 100)

# Title and explanatory subtitle.
fig.text(
    0.5, 0.97,
    "Learned Cache Eviction: Results Across Clusters",
    ha="center",
    fontsize=15,
    fontweight="bold"
)

fig.text(
    0.5, 0.91,
    "Test window = last 50% of each trace, mean of 3 seeds, one model per cluster and cache size",
    ha="center",
    fontsize=9
)

# Legend below the subtitle.
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(
    handles,
    labels,
    loc="upper center",
    ncol=3,
    frameon=False,
    bbox_to_anchor=(0.5, 0.86)
)

fig.subplots_adjust(
    top=0.77,
    bottom=0.15,
    wspace=0.08
)

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(
    OUTPUT,
    dpi=200,
    bbox_inches="tight",
    facecolor="white"
)

print(f"Chart saved to {OUTPUT}")
