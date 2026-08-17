"""
Generate two explanatory diagrams for the BrainChip Pre-DOI disclosure:
  1. fig1_routing_comparison.png -- the expert-switching problem and how the
     consistency loss fixes it (before/after).
  2. fig2_training_mechanism.png -- how the consistency loss is computed and
     where its gradient flows during training (the core claimed method).
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from matplotlib.lines import Line2D

EXPERT_COLORS = {
    "E1": "#4C72B0",
    "E2": "#DD8452",
    "E3": "#55A868",
    "E4": "#C44E52",
}


def token_box(ax, x, y, label, w=0.8, h=0.5):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                                 boxstyle="round,pad=0.05,rounding_size=0.06",
                                 linewidth=1.2, edgecolor="black", facecolor="white"))
    ax.text(x, y, label, ha="center", va="center", fontsize=11)


def expert_box(ax, x, y, label, w=0.9, h=0.55, active=True):
    color = EXPERT_COLORS[label]
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                                 boxstyle="round,pad=0.05,rounding_size=0.06",
                                 linewidth=1.4, edgecolor="black",
                                 facecolor=color if active else "white",
                                 alpha=0.9 if active else 0.3))
    ax.text(x, y, label, ha="center", va="center", fontsize=11,
             color="white" if active else "black", fontweight="bold")


def routed_arrow(ax, x0, y0, x1, y1, color):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1),
                                  arrowstyle="-|>", mutation_scale=14,
                                  linewidth=1.6, color=color, shrinkA=6, shrinkB=6))


def draw_row(ax, y_token, y_expert, assignments, title, subtitle):
    n = len(assignments)
    xs = list(range(1, n + 1))
    for x, expert in zip(xs, assignments):
        token_box(ax, x, y_token, f"t{x}")
        routed_arrow(ax, x, y_token - 0.28, x, y_expert + 0.30, EXPERT_COLORS[expert])

    for e_idx, ename in enumerate(["E1", "E2", "E3", "E4"]):
        ex = e_idx + 1 + (n - 4) / 2
        used = ename in assignments
        expert_box(ax, ex, y_expert, ename, active=used)

    n_switches = sum(1 for i in range(1, n) if assignments[i] != assignments[i - 1])
    for i in range(1, n):
        mid_x = (xs[i - 1] + xs[i]) / 2
        switched = assignments[i] != assignments[i - 1]
        marker = "✕" if switched else "✓"
        mcolor = "#C44E52" if switched else "#55A868"
        ax.text(mid_x, y_token + 0.55, marker, ha="center", va="center",
                fontsize=13, color=mcolor, fontweight="bold")

    ax.text(0.3, y_token, title, ha="right", va="center", fontsize=12, fontweight="bold")
    ax.text((xs[0] + xs[-1]) / 2, y_expert - 0.62,
            f"{subtitle}  ({n_switches}/{n-1} transitions switch experts)",
            ha="center", va="center", fontsize=10, style="italic", color="#333333")


def fig1():
    fig, ax = plt.subplots(figsize=(9, 5.4))
    ax.set_xlim(-1.6, 6.6)
    ax.set_ylim(-0.9, 5.6)
    ax.axis("off")

    ax.text(2.5, 5.25, "Standard MoE router: every token routed independently",
            ha="center", fontsize=12, fontweight="bold")
    draw_row(ax, y_token=4.2, y_expert=3.1,
             assignments=["E2", "E4", "E1", "E3", "E2", "E4"],
             title="Baseline", subtitle="frequent expert-weight eviction + reload")

    ax.add_patch(Rectangle((-1.5, 2.4), 8.0, 0.03, color="#999999"))

    ax.text(2.5, 2.0, "StickyMoE: trained with routing consistency loss",
            ha="center", fontsize=12, fontweight="bold")
    draw_row(ax, y_token=1.0, y_expert=-0.1,
             assignments=["E2", "E2", "E2", "E4", "E4", "E4"],
             title="StickyMoE", subtitle="expert stays resident in fast memory")

    legend_elems = [
        Line2D([0], [0], marker=r"$\checkmark$", color="w", markerfacecolor="#55A868",
               markeredgecolor="#55A868", markersize=12, label="same expert as previous token (cache hit)"),
        Line2D([0], [0], marker=r"$\times$", color="w", markerfacecolor="#C44E52",
               markeredgecolor="#C44E52", markersize=12, label="expert switch (cache miss → memory load)"),
    ]
    ax.legend(handles=legend_elems, loc="lower center", bbox_to_anchor=(0.5, -0.16),
              ncol=1, frameon=False, fontsize=9.5)

    fig.suptitle("Figure 1 — Expert-switching problem and effect of the routing consistency loss",
                 fontsize=11, y=0.99)
    fig.tight_layout(rect=[0, 0.02, 1, 0.96])
    fig.savefig("fig1_routing_comparison.png", dpi=200, facecolor="white")
    plt.close(fig)


def box(ax, x, y, w, h, text, fc="white", ec="black", fontsize=10, lw=1.3, style="round,pad=0.06,rounding_size=0.08"):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle=style,
                                 linewidth=lw, edgecolor=ec, facecolor=fc))
    ax.text(x, y, text, ha="center", va="center", fontsize=fontsize, linespacing=1.4)


def arrow(ax, p0, p1, color="black", style="-|>", lw=1.5, ls="solid", mutation=13):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=mutation,
                                  linewidth=lw, color=color, linestyle=ls,
                                  shrinkA=4, shrinkB=4, connectionstyle="arc3,rad=0.0"))


def fig2():
    fig, ax = plt.subplots(figsize=(9.2, 6.0))
    ax.set_xlim(0, 10)
    ax.set_ylim(0.3, 9.3)
    ax.axis("off")

    # Upstream layers
    box(ax, 2.6, 8.6, 3.0, 0.85, "Upstream layers\n(attention / embeddings)", fc="#EAF2FB")
    box(ax, 7.4, 8.6, 3.0, 0.85, "Upstream layers\n(attention / embeddings)", fc="#EAF2FB")

    # Hidden states
    box(ax, 2.6, 7.2, 2.2, 0.65, "hidden state  h(t-1)")
    box(ax, 7.4, 7.2, 2.2, 0.65, "hidden state  h(t)")
    arrow(ax, (2.6, 8.18), (2.6, 7.53))
    arrow(ax, (7.4, 8.18), (7.4, 7.53))

    # Router (shared weights - one box spanning conceptually, drawn twice for clarity)
    box(ax, 2.6, 5.85, 2.0, 0.65, "Router\n(shared weights)", fc="#FDEBD3")
    box(ax, 7.4, 5.85, 2.0, 0.65, "Router\n(shared weights)", fc="#FDEBD3")
    arrow(ax, (2.6, 6.87), (2.6, 6.18))
    arrow(ax, (7.4, 6.87), (7.4, 6.18))

    # Gate distributions
    box(ax, 2.6, 4.5, 2.2, 0.65, "gate distribution\ng(t-1)  [softmax]")
    box(ax, 7.4, 4.5, 2.2, 0.65, "gate distribution\ng(t)  [softmax]")
    arrow(ax, (2.6, 5.52), (2.6, 4.83))
    arrow(ax, (7.4, 5.52), (7.4, 4.83))

    # Consistency penalty
    box(ax, 5.0, 3.15, 4.6, 0.75, "Consistency penalty:   || g(t) − g(t-1) ||²",
        fc="#FCE8E6", fontsize=10.5)
    arrow(ax, (2.9, 4.17), (4.3, 3.48))
    arrow(ax, (7.1, 4.17), (5.7, 3.48))

    # Combined loss
    box(ax, 5.0, 1.75, 6.4, 0.85,
        "L_total  =  L_LM  (task loss)   +   λ · L_consistency   +   μ · L_balance",
        fc="#EAF7EC", fontsize=10.5)
    arrow(ax, (5.0, 2.77), (5.0, 2.19))

    # Backprop arrows (dashed, red) -- the novel bit, offset from box centers to avoid text
    arrow(ax, (4.55, 2.05), (3.05, 5.68), color="#C0392B", ls="dashed", lw=1.6, mutation=12)
    arrow(ax, (5.45, 2.05), (6.95, 5.68), color="#C0392B", ls="dashed", lw=1.6, mutation=12)
    arrow(ax, (3.7, 2.15), (2.95, 8.18), color="#C0392B", ls="dashed", lw=1.6, mutation=12)
    arrow(ax, (6.3, 2.15), (7.05, 8.18), color="#C0392B", ls="dashed", lw=1.6, mutation=12)

    ax.text(0.75, 5.0, "gradient\nflows back\ninto BOTH\nrouter and\nupstream\nlayers",
            ha="center", va="center", fontsize=9, color="#C0392B", style="italic")

    fig.suptitle("Figure 2 — Training-time consistency loss: computation and gradient flow",
                 fontsize=11, y=0.985)
    fig.text(0.5, 0.01,
             "Key claimed mechanism: the penalty is backpropagated through the router AND the\n"
             "upstream representation layers (dashed red), so features and routing co-adapt toward locality.\n"
             "Post-hoc methods (e.g. ReMoE) update only the router, leaving upstream layers untouched.",
             ha="center", fontsize=9, color="#333333")
    fig.tight_layout(rect=[0.02, 0.09, 1, 0.95])
    fig.savefig("fig2_training_mechanism.png", dpi=200, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    fig1()
    fig2()
    print("Saved fig1_routing_comparison.png and fig2_training_mechanism.png")
