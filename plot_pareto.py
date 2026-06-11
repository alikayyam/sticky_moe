"""
Pareto plots: PPL vs Switch Rate  AND  PPL vs LRU Cache Hit Rate.

By default both plots are generated.  Use --metric to generate one only.

Usage:
    uv run python plot_pareto.py --out_dir out --model small
    uv run python plot_pareto.py --out_dir out --model medium
    uv run python plot_pareto.py --out_dir out --model small --metric switch_rate
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
import numpy as np

from utils import load_results


# --------------------------------------------------------------------------- #
# Variant styles — larger markers with white edges for crisp contrast
# --------------------------------------------------------------------------- #

VARIANT_STYLE = {
    "baseline": dict(
        color="#1a1a1a", marker="*",
        markersize=17, markeredgecolor="white", markeredgewidth=1.2,
        zorder=6,
    ),
    "soft": dict(
        color="#1976D2", marker="o",
        markersize=11, markeredgecolor="white", markeredgewidth=1.2,
        zorder=5,
    ),
    "hard": dict(
        color="#E64A19", marker="s",
        markersize=10, markeredgecolor="white", markeredgewidth=1.2,
        zorder=5,
    ),
    "soft_hard": dict(
        color="#00838F", marker="P",
        markersize=11, markeredgecolor="white", markeredgewidth=1.2,
        zorder=5,
    ),
    "remoe": dict(
        color="#7B1FA2", marker="D",
        markersize=10, markeredgecolor="white", markeredgewidth=1.2,
        zorder=6,
    ),
    "oracle": dict(
        color="#2E7D32", marker="^",
        markersize=12, markeredgecolor="white", markeredgewidth=1.2,
        zorder=6,
    ),
}

VARIANT_LABEL = {
    "baseline":  "Baseline",
    "soft":      "Soft consistency (ours)",
    "hard":      "Hard window",
    "soft_hard": "Soft-Hard (ours)",
    "remoe":     "ReMoE",
    "oracle":    "Oracle-MoE",
}

VARIANT_ORDER = ["baseline", "soft", "hard", "soft_hard", "remoe", "oracle"]


def point_label(d):
    v = d.get("variant", "")
    if v == "soft":
        return f"λ={d.get('lam', '')}"
    if v == "hard":
        return f"W={d.get('hard_window', '')}"
    if v == "soft_hard":
        return f"α={d.get('anchor_coef', '')}"
    return ""

def point_label_is_sweep(label):
    """True if label came from a swept variant (λ=, W=, α=)."""
    return label.startswith(("λ=", "W=", "α="))


def pareto_frontier(points, higher_is_better_x=False):
    """
    Return Pareto-optimal (x, y) pairs: minimum PPL for each x level.
    For switch_rate: lower x is better (higher_is_better_x=False).
    For cache_hit:   higher x is better (higher_is_better_x=True).
    """
    if higher_is_better_x:
        sorted_pts = sorted(points, key=lambda p: -p[0])
    else:
        sorted_pts = sorted(points, key=lambda p: p[0])
    frontier, min_ppl = [], float("inf")
    for x, y in sorted_pts:
        if y < min_ppl:
            min_ppl = y
            frontier.append((x, y))
    return frontier


# --------------------------------------------------------------------------- #
# Label placement with iterative repulsion
# --------------------------------------------------------------------------- #

def _place_labels(ax, items, fontsize=8.5):
    """
    Place labels for a list of (x, y, text, color) items.
    Works in normalised axes coordinates [0,1]^2 to avoid display-unit issues.
    Runs iterative repulsion, then converts back to offset points.
    Draws a thin leader line when a label has moved significantly.

    items: list of (x_data, y_data, label_text, color)
    """
    if not items:
        return

    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    fig = ax.get_figure()
    bbox = ax.get_position()
    aw_pts = bbox.width  * fig.get_size_inches()[0] * 72
    ah_pts = bbox.height * fig.get_size_inches()[1] * 72

    def to_norm(x, y):
        return (x - x0) / (x1 - x0), (y - y0) / (y1 - y0)

    def pts_to_norm(px, py):
        return px / aw_pts, py / ah_pts

    # Approximate label box size in normalised space
    # Each char ≈ 0.55 * fontsize pts wide; label ~5 chars; height ≈ 1.4 * fontsize
    W, H = pts_to_norm(fontsize * 5.5, fontsize * 1.8)

    def_ox, def_oy = pts_to_norm(8, 5)
    anchors   = [to_norm(x, y) for x, y, _, _ in items]
    positions = [[a[0] + def_ox, a[1] + def_oy] for a in anchors]

    for _ in range(400):
        for i in range(len(positions)):
            for j in range(i + 1, len(positions)):
                ddx = positions[i][0] - positions[j][0]
                ddy = positions[i][1] - positions[j][1]
                if abs(ddx) < W and abs(ddy) < H:
                    ox = W - abs(ddx)
                    oy = H - abs(ddy)
                    if ox < oy:
                        push = ox * 0.7
                        sx = 1 if ddx >= 0 else -1
                        positions[i][0] += sx * push
                        positions[j][0] -= sx * push
                    else:
                        push = oy * 0.7
                        sy = 1 if ddy >= 0 else -1
                        positions[i][1] += sy * push
                        positions[j][1] -= sy * push

    for (x, y, label, color), (nx, ny), (ax_n, ay_n) in zip(items, positions, anchors):
        ox = (nx - ax_n) * aw_pts
        oy = (ny - ay_n) * ah_pts
        far = (ox ** 2 + oy ** 2) ** 0.5 > 20
        ax.annotate(
            label, (x, y),
            textcoords="offset points", xytext=(ox, oy),
            fontsize=fontsize, color=color, fontweight="medium",
            linespacing=1.4,
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#dddddd",
                      alpha=0.88, linewidth=0.6),
            **(dict(arrowprops=dict(
                arrowstyle="-", color=color, lw=0.6, alpha=0.4,
                shrinkA=4, shrinkB=4,
            )) if far else {}),
        )


# --------------------------------------------------------------------------- #
# Core plotting function
# --------------------------------------------------------------------------- #

def make_plot(runs, model, x_key, save_path):
    higher_x = (x_key == "lru_cache_hit_rate")
    x_label = "LRU Cache Hit Rate →" if higher_x else "Switch Rate ←"
    title_metric = "Cache Hit Rate" if higher_x else "Switch Rate"

    fig, ax = plt.subplots(figsize=(8.5, 5.8))

    soft_points = []
    hard_points = []
    soft_hard_points = []
    label_items = []   # (x, y, text, color) for deferred placement

    for d in runs:
        variant = d.get("variant", "")
        x = d.get(x_key)
        y = d.get("train_ppl")
        chr_val = d.get("lru_cache_hit_rate")
        if x is None or y is None:
            continue

        style = VARIANT_STYLE.get(variant, dict(color="gray", marker="x", markersize=8))
        ax.plot(x, y, linestyle="none", **style)

        # Only label swept variants; on CHR x-axis the position already encodes CHR
        label = point_label(d)
        if not higher_x and chr_val is not None:
            label = f"{label}\nCHR={chr_val:.2f}" if label else f"CHR={chr_val:.2f}"

        if label:
            label_items.append((x, y, label, style["color"]))

        if variant == "soft":
            soft_points.append((d.get("lam", 0), x, y))
        if variant == "hard":
            hard_points.append((d.get("hard_window", 0), x, y))
        if variant == "soft_hard":
            soft_hard_points.append((d.get("anchor_coef", 0), x, y))

    # Line connecting soft λ points in ascending λ order
    if len(soft_points) > 1:
        soft_points.sort(key=lambda t: t[0])
        ax.plot([p[1] for p in soft_points], [p[2] for p in soft_points],
                color=VARIANT_STYLE["soft"]["color"],
                linewidth=1.3, linestyle="--", alpha=0.55, zorder=3)

    # Line connecting hard W points in ascending W order
    if len(hard_points) > 1:
        hard_points.sort(key=lambda t: t[0])
        ax.plot([p[1] for p in hard_points], [p[2] for p in hard_points],
                color=VARIANT_STYLE["hard"]["color"],
                linewidth=1.3, linestyle=":", alpha=0.6, zorder=3)

    # Line connecting soft_hard α points in ascending α order
    if len(soft_hard_points) > 1:
        soft_hard_points.sort(key=lambda t: t[0])
        ax.plot([p[1] for p in soft_hard_points], [p[2] for p in soft_hard_points],
                color=VARIANT_STYLE["soft_hard"]["color"],
                linewidth=1.3, linestyle="-.", alpha=0.6, zorder=3)

    _place_labels(ax, label_items)

    # Legend — only variants that appear in data
    seen = {d.get("variant") for d in runs}
    handles = []
    for v in VARIANT_ORDER:
        if v not in seen:
            continue
        s = VARIANT_STYLE[v]
        handles.append(
            mlines.Line2D(
                [], [], linestyle="none",
                color=s["color"], marker=s["marker"],
                markersize=s["markersize"] * 0.85,
                markeredgecolor=s["markeredgecolor"],
                markeredgewidth=s["markeredgewidth"],
                label=VARIANT_LABEL[v],
            )
        )
    ax.legend(handles=handles, fontsize=9, loc="best",
              framealpha=0.92, edgecolor="#cccccc")

    ax.set_xlabel(x_label, fontsize=11)
    ax.set_ylabel("Perplexity ←", fontsize=11)
    ax.set_title(
        f"PPL vs {title_metric} — {model.capitalize()} Model",
        fontsize=12, fontweight="bold",
    )
    ax.grid(True, alpha=0.25, linestyle="--")
    ax.spines[["top", "right"]].set_visible(False)

    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved  {save_path}")


# --------------------------------------------------------------------------- #
# Combined two-panel figure
# --------------------------------------------------------------------------- #

def make_combined(runs, model, save_path):
    metrics = [
        ("switch_rate",      "Switch Rate ←",        False),
        ("lru_cache_hit_rate", "LRU Cache Hit Rate →", True),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), sharey=False)
    fig.suptitle(f"PPL vs Routing Locality — {model.capitalize()} Model",
                 fontsize=13, fontweight="bold", y=1.01)

    legend_handles = None

    for ax, (x_key, x_label, higher_x) in zip(axes, metrics):
        soft_points = []
        hard_points = []
        soft_hard_points = []
        label_items = []

        for d in runs:
            variant = d.get("variant", "")
            x = d.get(x_key)
            y = d.get("train_ppl")
            chr_val = d.get("lru_cache_hit_rate")
            if x is None or y is None:
                continue

            style = VARIANT_STYLE.get(variant, dict(color="gray", marker="x", markersize=8))
            ax.plot(x, y, linestyle="none", **style)

            label = point_label(d)
            if not higher_x and chr_val is not None:
                label = f"{label}\nCHR={chr_val:.2f}" if label else f"CHR={chr_val:.2f}"

            if label:
                label_items.append((x, y, label, style["color"]))

            if variant == "soft":
                soft_points.append((d.get("lam", 0), x, y))
            if variant == "hard":
                hard_points.append((d.get("hard_window", 0), x, y))
            if variant == "soft_hard":
                soft_hard_points.append((d.get("anchor_coef", 0), x, y))

        # Line connecting soft λ points in ascending λ order
        if len(soft_points) > 1:
            soft_points.sort(key=lambda t: t[0])
            ax.plot([p[1] for p in soft_points], [p[2] for p in soft_points],
                    color=VARIANT_STYLE["soft"]["color"],
                    linewidth=1.3, linestyle="--", alpha=0.55, zorder=3)

        # Line connecting hard W points in ascending W order
        if len(hard_points) > 1:
            hard_points.sort(key=lambda t: t[0])
            ax.plot([p[1] for p in hard_points], [p[2] for p in hard_points],
                    color=VARIANT_STYLE["hard"]["color"],
                    linewidth=1.3, linestyle=":", alpha=0.6, zorder=3)

        # Line connecting soft_hard α points in ascending α order
        if len(soft_hard_points) > 1:
            soft_hard_points.sort(key=lambda t: t[0])
            ax.plot([p[1] for p in soft_hard_points], [p[2] for p in soft_hard_points],
                    color=VARIANT_STYLE["soft_hard"]["color"],
                    linewidth=1.3, linestyle="-.", alpha=0.6, zorder=3)

        _place_labels(ax, label_items, fontsize=8)

        ax.set_xlabel(x_label, fontsize=11)
        ax.set_ylabel("Perplexity ←", fontsize=11)
        ax.grid(True, alpha=0.25, linestyle="--")
        ax.spines[["top", "right"]].set_visible(False)

        # Build handles once (same for both panels)
        if legend_handles is None:
            seen = {d.get("variant") for d in runs}
            legend_handles = []
            for v in VARIANT_ORDER:
                if v not in seen:
                    continue
                s = VARIANT_STYLE[v]
                legend_handles.append(
                    mlines.Line2D(
                        [], [], linestyle="none",
                        color=s["color"], marker=s["marker"],
                        markersize=s["markersize"] * 0.85,
                        markeredgecolor=s["markeredgecolor"],
                        markeredgewidth=s["markeredgewidth"],
                        label=VARIANT_LABEL[v],
                    )
                )

    # Single legend below both panels
    fig.legend(handles=legend_handles, fontsize=9,
               loc="lower center", ncol=len(legend_handles),
               framealpha=0.92, edgecolor="#cccccc",
               bbox_to_anchor=(0.5, -0.06))

    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved  {save_path}")


# --------------------------------------------------------------------------- #
# Bubble chart: PPL vs Switch Rate, bubble radius ∝ cache hit rate
# --------------------------------------------------------------------------- #

def make_bubble(runs, model, save_path):
    """Single scatter where circle radius ∝ LRU cache hit rate."""
    # radius (in display pts) = BASE * chr  →  scatter s = π * radius²
    BASE = 22

    fig, ax = plt.subplots(figsize=(9, 6.5))

    soft_points = []
    hard_points = []
    soft_hard_points = []
    annotated = set()

    for d in runs:
        variant = d.get("variant", "")
        x = d.get("switch_rate")
        y = d.get("train_ppl")
        chr_val = d.get("lru_cache_hit_rate")
        if x is None or y is None or chr_val is None:
            continue

        color = VARIANT_STYLE.get(variant, {}).get("color", "gray")
        s = np.pi * (BASE * chr_val) ** 2

        ax.scatter(x, y, s=s, color=color, alpha=0.78,
                   edgecolors="white", linewidths=1.8, zorder=5)

        top_label = point_label(d)
        chr_label = f"CHR={chr_val:.2f}"
        full_label = f"{top_label}\n{chr_label}" if top_label else chr_label

        if (x, y) not in annotated:
            annotated.add((x, y))
            ax.annotate(
                full_label, (x, y),
                textcoords="offset points", xytext=(8, 6),
                fontsize=7.5, color=color, fontweight="medium",
                linespacing=1.4,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.65),
            )

        if variant == "soft":
            soft_points.append((d.get("lam", 0), x, y))
        if variant == "hard":
            hard_points.append((d.get("hard_window", 0), x, y))
        if variant == "soft_hard":
            soft_hard_points.append((d.get("anchor_coef", 0), x, y))

    # Line connecting soft λ points in ascending λ order
    if len(soft_points) > 1:
        soft_points.sort(key=lambda t: t[0])
        ax.plot([p[1] for p in soft_points], [p[2] for p in soft_points],
                color=VARIANT_STYLE["soft"]["color"],
                linewidth=1.3, linestyle="--", alpha=0.55, zorder=3)

    # Line connecting hard W points in ascending W order
    if len(hard_points) > 1:
        hard_points.sort(key=lambda t: t[0])
        ax.plot([p[1] for p in hard_points], [p[2] for p in hard_points],
                color=VARIANT_STYLE["hard"]["color"],
                linewidth=1.4, linestyle=":", alpha=0.6, zorder=3)

    # Line connecting soft_hard α points in ascending α order
    if len(soft_hard_points) > 1:
        soft_hard_points.sort(key=lambda t: t[0])
        ax.plot([p[1] for p in soft_hard_points], [p[2] for p in soft_hard_points],
                color=VARIANT_STYLE["soft_hard"]["color"],
                linewidth=1.3, linestyle="-.", alpha=0.6, zorder=3)

    # --- Colour legend (variants) ---
    seen = {d.get("variant") for d in runs}
    color_handles = []
    for v in VARIANT_ORDER:
        if v not in seen:
            continue
        color_handles.append(
            mlines.Line2D(
                [], [], linestyle="none",
                color=VARIANT_STYLE[v]["color"],
                marker="o", markersize=9,
                label=VARIANT_LABEL[v],
            )
        )
    leg1 = ax.legend(handles=color_handles, fontsize=9,
                     loc="upper left", framealpha=0.92,
                     edgecolor="#cccccc", title="Variant",
                     title_fontsize=9)

    # --- Size legend (cache hit rate reference) ---
    size_handles = [
        ax.scatter([], [], s=np.pi * (BASE * chr_ref) ** 2,
                   color="#888888", alpha=0.65,
                   edgecolors="white", linewidths=1.5,
                   label=f"CHR = {chr_ref:.2f}")
        for chr_ref in [0.55, 0.70, 0.85]
    ]
    ax.legend(handles=size_handles, fontsize=9,
              loc="upper right", framealpha=0.92, edgecolor="#cccccc",
              title="Bubble radius = Cache Hit Rate", title_fontsize=8.5)
    ax.add_artist(leg1)  # keep both legends

    ax.set_xlabel("Switch Rate ←", fontsize=11)
    ax.set_ylabel("Perplexity ←", fontsize=11)
    ax.set_title(
        f"PPL vs Switch Rate — {model.capitalize()} Model\n"
        r"(bubble radius $\propto$ LRU cache hit rate)",
        fontsize=12, fontweight="bold",
    )
    ax.grid(True, alpha=0.25, linestyle="--")
    ax.spines[["top", "right"]].set_visible(False)

    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved  {save_path}")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", default="out")
    parser.add_argument("--model", default="small", choices=["small", "medium"])
    parser.add_argument("--style", default="panels",
                        choices=["panels", "bubble"],
                        help="'panels' = single or side-by-side plot (default); "
                             "'bubble' = bubble chart with radius=CHR")
    parser.add_argument("--metric", default="both",
                        choices=["switch_rate", "lru_cache_hit_rate", "both"],
                        help="'both' (default) saves separate sr and chr plots; "
                             "or specify one metric for a single plot")
    parser.add_argument("--fig_dir", default="figures",
                        help="Output directory for figures")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    if not out_dir.exists():
        print(f"Directory '{out_dir}' not found.")
        return

    runs = load_results(out_dir, args.model)

    if not runs:
        print(f"No results found for model='{args.model}' in '{out_dir}'.")
        return

    print(f"Loaded {len(runs)} runs for model={args.model}")

    if args.style == "bubble":
        make_bubble(runs, args.model,
                    f"{args.fig_dir}/bubble_{args.model}.png")
    elif args.metric == "both":
        make_plot(runs, args.model, "switch_rate",
                  f"{args.fig_dir}/pareto_{args.model}_sr.png")
        make_plot(runs, args.model, "lru_cache_hit_rate",
                  f"{args.fig_dir}/pareto_{args.model}_chr.png")
    else:
        suffix = {"switch_rate": "sr", "lru_cache_hit_rate": "chr"}
        make_plot(runs, args.model, args.metric,
                  f"{args.fig_dir}/pareto_{args.model}_{suffix[args.metric]}.png")


if __name__ == "__main__":
    main()
