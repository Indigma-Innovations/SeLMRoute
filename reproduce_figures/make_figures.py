"""Reproduce the nine figures of the SeLMRoute manuscript.

Figures 2-9 use CSV tables in reproduce_figures/data.

Run from the repository root:

    python reproduce_figures/make_figures.py

In a notebook (with reproduce_figures on the import path):

    from make_figures import main
    main(out=None, show=True)

By default the figures are written as PNG files at 600 dpi.
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Rectangle
from matplotlib.ticker import MaxNLocator, MultipleLocator

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
SINGLE = 90 / 25.4
DOUBLE = 190 / 25.4

plt.style.use([
    "seaborn-v0_8-whitegrid",
    "seaborn-v0_8-deep",
    "seaborn-v0_8-paper",
])

# Keep the Seaborn look and adjust only for final publication size and export.
plt.rcParams.update({
    "font.size": 8,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 600,
})

# Seaborn's deep palette has six colours in the bundled Matplotlib style.
# Use colour for series.
PAL = plt.rcParams["axes.prop_cycle"].by_key()["color"]
BLUE = PAL[0]

PROBE_LABEL = {
    "math_reasoning": "Math reasoning",
    "code_reasoning": "Code reasoning",
    "formal_logic": "Formal logic",
    "factual_recall": "Factual recall",
    "social_affective": "Social-affective",
    "tool_interaction": "Tool interaction",
    "external_knowledge": "External knowledge",
    "current_information": "Current information",
    "domain_specialization": "Domain specialization",
    "reasoning_depth": "Reasoning depth",
    "constraint_density": "Constraint density",
    "context_integration": "Context integration",
    "decomposition_need": "Decomposition need",
    "ambiguity": "Ambiguity",
    "exactness": "Exactness",
    "answer_openness": "Answer openness",
}
NOUL_PROBES = {
    "math_reasoning", "code_reasoning", "formal_logic", "factual_recall",
    "social_affective", "tool_interaction", "external_knowledge",
    "current_information",
}


def _axes(height):
    return plt.subplots(figsize=(SINGLE, height), layout="constrained")


def _category_axis(ax, labels):
    ax.set_yticks(range(len(labels)), labels=labels)
    ax.set_ylim(len(labels) - 0.5, -0.5)
    ax.yaxis.grid(False)


def _legend_above(ax, **kwargs):
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.01),
              borderaxespad=0, frameon=False, **kwargs)


def _display(fig):
    try:
        from IPython import get_ipython
        from IPython.display import display
    except ImportError:
        plt.show()
        return
    if get_ipython() is None:
        plt.show()
    else:
        display(fig)


def _save(fig, name, out, formats, dpi, show):
    paths = []
    try:
        if out is not None:
            for fmt in formats:
                path = out / f"{name}.{fmt}"
                kwargs = ({"pil_kwargs": {"compression": "tiff_lzw"}}
                          if fmt in ("tif", "tiff") else {})
                # No tight bounding box: retain the physical figure width.
                fig.savefig(path, dpi=dpi, **kwargs)
                paths.append(path)
        if show:
            _display(fig)
    finally:
        plt.close(fig)
    return paths


# Figure 1
def _box(ax, x, y, w, h, title, symbol, body):
    ax.add_patch(Rectangle((x, y), w, h, facecolor="white",
                           edgecolor="0.25", linewidth=0.8))
    ax.text(x + w / 2, y + h - 0.045, title, ha="center", va="top",
            fontsize=8, fontweight="bold")
    ax.text(x + w / 2, y + h - 0.16, symbol, ha="center", va="top",
            fontsize=8)
    ax.text(x + w / 2, y + h - 0.30, body, ha="center", va="top",
            fontsize=7, linespacing=1.3)


def _arrow(ax, x0, x1, y):
    ax.add_patch(FancyArrowPatch((x0, y), (x1, y), arrowstyle="-|>",
                                 mutation_scale=8, linewidth=0.8,
                                 color="0.25", shrinkA=0, shrinkB=0))


def _brace(ax, x0, x1, y, text):
    ax.plot([x0, x0, x1, x1], [y + 0.025, y, y, y + 0.025],
            color="0.35", linewidth=0.7)
    ax.text((x0 + x1) / 2, y - 0.035, text, ha="center", va="top",
            fontsize=7)


def fig01_architecture(out, formats, dpi, show):
    """SeLMRoute pipeline in the notation of Section 3."""
    fig = plt.figure(figsize=(DOUBLE, 2.15))
    ax = fig.add_axes([0.015, 0.025, 0.97, 0.95])
    ax.set_xlim(0, 1)
    ax.set_ylim(0.02, 0.86)
    ax.axis("off")

    w, h, bottom = 0.18, 0.60, 0.22
    xs = [0.002, 0.206, 0.410, 0.614, 0.818]
    _box(ax, xs[0], bottom, w, h, "Query", r"$x$",
         '“Please write a Python\nscript that takes a .mp4\nfile and outputs\nscreenshots taken\n10 seconds apart.”')
    _box(ax, xs[1], bottom, w, h, "Decision model", r"$S$",
         "16 typed probes:\n"
         "8 Noul (binary),\n"
         "8 Score (4 levels)\n"
         "Probability distributions")

    _box(ax, xs[2], bottom, w, h, "Semantic state",
         r"$\mathbf{s}(x)\in[0,1]^{40}$",
         "Code reasoning: 0.97\n"
         "Tool interaction: 0.08\n"
         r"$\ldots$" "\n"
         "Exactness (levels 1-4):\n"
         "[0.01, 0.04, 0.27, 0.68]\n"
         r"$\ldots$")
    _box(ax, xs[3], bottom, w, h, "Performance learner",
         r"$F_\theta:\mathbf{s}(x)\mapsto\hat{\mathbf{y}}(x)\in\mathbb{R}^{K}$",
         "Multi-output CatBoost\n"
         r"$\hat{y}_A=0.82,\ \hat{y}_B=0.80,\ \ldots$" "\n"
         r"Optional cost model $\hat{\mathbf{c}}(x)$")
    _box(ax, xs[4], bottom, w, h, "Routing objective", r"$R_\omega$",
         r"$r(x)=\arg\max\ U_m(x;\lambda)$" "\n" r"over $m\in\mathcal{M}_\pi(x)$" "\n"
         r"$\lambda=0$: highest $\hat{y}_m$" "\n" r"$\lambda>0$: quality-cost trade-off")

    for i in range(4):
        _arrow(ax, xs[i] + w, xs[i + 1], bottom + h / 2)
    _brace(ax, xs[0], xs[2] + w, 0.15,
           "Computed once per query")
    _brace(ax, xs[3], xs[3] + w, 0.15,
           r"Learned from outcomes" "\n" r"$y_m(x)$")
    _brace(ax, xs[4], xs[4] + w, 0.15,
           r"Deployment preferences" "\n" r"$\omega$")
    return _save(fig, "f01_architecture", out, formats, dpi, show)


def fig02_entropy_stratified(out, formats, dpi, show):
    """Paired OOF difference ProbabilityMass - HardOneHot by entropy quintile (95% CI)."""
    t = pd.read_csv(DATA / "entropy_stratified.csv").sort_values("entropy_bin")
    fig, ax = _axes(2.5)
    x = t.entropy_bin.to_numpy()
    y = t.diff_pp.to_numpy()
    lo = t.ci_low_pp.to_numpy()
    hi = t.ci_high_pp.to_numpy()
    err = np.vstack([y - lo, hi - y])
    sig = (lo > 0) | (hi < 0)

    ax.axhline(0, color="0.45", linestyle="--", linewidth=0.8)
    ax.errorbar(x, y, yerr=err, fmt="none", color=BLUE, capsize=2, capthick=0.8, linewidth=1)
    ax.scatter(x[sig], y[sig], color=BLUE, s=22, zorder=3,
               label="95% CI excludes 0")
    ax.scatter(x[~sig], y[~sig], facecolors="white", edgecolors=BLUE,
               s=22, linewidths=1, zorder=3, label="95% CI includes 0")
    if {"entropy_min", "entropy_max"}.issubset(t.columns):
        labels = [f"Q{int(b)}\n{a:.2f}-{z:.2f}" for b, a, z in
                  zip(x, t.entropy_min, t.entropy_max, strict=True)]
    else:
        labels = [f"Q{int(b)}" for b in x]
    ax.set_xticks(x, labels=labels)
    ax.set_xlim(x.min() - 0.5, x.max() + 0.5)
    ax.set_xlabel("Semantic entropy quintile")
    ax.set_ylabel("Accuracy difference (pp)")
    ax.xaxis.grid(False)
    ax.yaxis.set_major_locator(MultipleLocator(1))
    _legend_above(ax)
    return _save(fig, "f02_entropy_stratified_onecol", out, formats, dpi, show)


def fig03_representation_ablation(out, formats, dpi, show):
    """Representation ablation: individual splits and mean ± SD."""
    names = {"probability_mass": "ProbabilityMass (40)",
             "primary": "Primary (16, soft)", "full": "Full (88)",
             "hard": "Hard (16)", "hard_onehot": "HardOneHot (40)"}
    d = pd.read_csv(DATA / "representation_ablation_seeds.csv")
    g = (d.groupby("representation").AvgAcc.agg(["mean", "std"])
         .loc[list(names)].sort_values("mean", ascending=False))
    fig, ax = _axes(2.25)
    for i, rep in enumerate(g.index):
        pts = d.loc[d.representation == rep, "AvgAcc"].to_numpy()
        offsets = np.linspace(-0.15, 0.15, len(pts)) if len(pts) > 1 else [0]
        ax.scatter(pts, i + np.asarray(offsets), s=12, facecolors="white",
                   edgecolors=BLUE, linewidths=0.8, zorder=2)
        ax.errorbar(g.loc[rep, "mean"], i, xerr=g.loc[rep, "std"],
                    fmt="s", color=BLUE, markersize=4, capsize=2, capthick=0.8,
                    linewidth=1, zorder=3)
    _category_axis(ax, [names[k] for k in g.index])
    ax.set_xlabel("AvgAcc (%)")
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    handles = [Line2D([], [], marker="o", linestyle="none", markerfacecolor="white",
                      markeredgecolor=BLUE, markeredgewidth=0.8, markersize=4, label="Individual split"),
               Line2D([], [], marker="s", color=BLUE, markersize=4, label="Mean ± SD")]
    _legend_above(ax, handles=handles, ncol=2)
    return _save(fig, "f03_ablation_onecol", out, formats, dpi, show)


def fig04_learner_ablation(out, formats, dpi, show):
    """Performance-learner ablation with ProbabilityMass fixed (mean ± SD)."""
    t = (pd.read_csv(DATA / "learner_ablation.csv")
         .sort_values("AvgAcc_mean", ascending=False).reset_index(drop=True))
    fig, ax = _axes(2.0)
    ax.errorbar(t.AvgAcc_mean, np.arange(len(t)), xerr=t.AvgAcc_std,
                fmt="o", color=BLUE, markersize=4, capsize=2, capthick=0.8, linewidth=1)
    _category_axis(ax, t.learner.tolist())
    ax.set_xlabel("AvgAcc (%)")
    ax.xaxis.set_major_locator(MultipleLocator(0.5))
    return _save(fig, "f04_router_ablation_onecol", out, formats, dpi, show)


def fig05_decision_models(out, formats, dpi, show):
    """Grouped five-fold OOF AvgAcc of decision models and baselines."""
    t = (pd.read_csv(DATA / "decision_models_oof.csv")
         .sort_values("AvgAcc", ascending=False).reset_index(drop=True))
    fig, ax = _axes(max(2.25, 0.28 * len(t) + 0.55))
    for i, row in t.iterrows():
        is_baseline = row.system == "Best single"
        ax.scatter(row.AvgAcc, i, color="0.45" if is_baseline else BLUE,
                   marker="s" if is_baseline else "o", s=23, zorder=3)
        ax.annotate(f"{row.AvgAcc:.2f}", (row.AvgAcc, i), xytext=(5, 0),
                    textcoords="offset points", va="center", fontsize=7)
    _category_axis(ax, t.system.tolist())
    span = max(t.AvgAcc.max() - t.AvgAcc.min(), 0.5)
    ax.set_xlim(t.AvgAcc.min() - 0.10 * span, t.AvgAcc.max() + 0.30 * span)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.set_xlabel("OOF AvgAcc (%)")
    return _save(fig, "f05_oof_architecture_comparison", out, formats, dpi, show)


def fig06_probe_stability(out, formats, dpi, show):
    """Number of outer folds in which each probe is retained by Lite-12."""
    t = pd.read_csv(DATA / "probe_selection_frequency.csv")
    # The original experiment uses five outer folds if not recorded in the CSV.
    if "n_outer_folds" not in t:
        t["n_outer_folds"] = 5
    if t.n_outer_folds.nunique() != 1:
        raise ValueError("Probe frequencies must share the same number of outer folds")
    n = int(t.n_outer_folds.iloc[0])
    counts = t.selection_frequency * n
    if n <= 0 or not t.selection_frequency.between(0, 1).all() or not np.allclose(counts, counts.round(), atol=0.025):
        raise ValueError("Probe frequencies are inconsistent with the outer-fold count")
    t["folds"] = counts.round().astype(int)
    t["kind"] = np.where(t.probe.isin(NOUL_PROBES), "Noul", "Score")
    t = t.sort_values(["folds", "kind", "probe"], ascending=[False, True, True]).reset_index(drop=True)
    fig, ax = _axes(max(2.8, 0.16 * len(t) + 0.65))
    for kind, color, hatch in [("Noul", PAL[0], ""), ("Score", PAL[2], "//")]:
        subset = t[t.kind == kind]
        ax.barh(subset.index, subset.folds, height=0.7, color=color,
                edgecolor="0.25", hatch=hatch, linewidth=0.6, label=f"{kind} probe")
    _category_axis(ax, [PROBE_LABEL.get(p, p) for p in t.probe])
    ax.set_xlim(0, n + 0.10)
    ax.set_xticks(range(n + 1))
    ax.set_xlabel(f"Outer folds selected (out of {n})")
    _legend_above(ax, ncol=2)
    return _save(fig, "f06_probe_stability_onecol", out, formats, dpi, show)


def fig07_ood(out, formats, dpi, show):
    """Dataset-OOD and Domain-OOD AvgAcc per representation."""
    s = pd.read_csv(DATA / "ood_summary.csv")
    labels = {"gte": "GTE-Qwen2", "full": "Full (88)",
              "probability_mass": "ProbabilityMass (40)",
              "tfidf_ridge": "TF-IDF + Ridge", "task_family": "TaskFamily"}
    p = s.pivot(index="system", columns="protocol", values="AvgAcc").loc[list(labels)]
    ds, dm = p["dataset-ood"].to_numpy(), p["domain-ood"].to_numpy()
    fig, ax = _axes(2.2)
    for i, (a, b) in enumerate(zip(ds, dm, strict=True)):
        ax.plot([a, b], [i, i], color="0.65", linewidth=0.8, zorder=2)
    ax.scatter(ds, np.arange(len(p)), marker="o", color=PAL[0], s=24,
               label="Dataset-OOD", zorder=3)
    ax.scatter(dm, np.arange(len(p)), marker="s", color=PAL[2], s=24,
               label="Domain-OOD", zorder=3)
    _category_axis(ax, [labels[k] for k in p.index])
    ax.set_xlabel("AvgAcc (%)")
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    _legend_above(ax, ncol=2)
    return _save(fig, "f07_ood_generalization_onecol", out, formats, dpi, show)


def fig08_cost_tradeoff(out, formats, dpi, show):
    """Quality-cost plane on the 13-model pool (five grouped test partitions).

    Router costs include extraction, as recorded in the source table."""
    t = pd.read_csv(DATA / "cost_tradeoff.csv")
    random = t.system.str.startswith("Random", na=False)
    r = t[(t.kind == "router") & ~random].sort_values("lambda")
    sm = t[(t.kind == "single_model") & ~random]
    gpt = t[(t.kind == "baseline_model") & ~random]
    rnd = t[random]
    if (t.total_cost <= 0).any():
        raise ValueError("All costs must be positive for the logarithmic axis")
    fig, ax = _axes(2.65)
    ax.plot(r.total_cost, r.AvgAcc, marker="o", markersize=3, linewidth=1.2,
            color=PAL[0], label=r"SeLMRoute (different $\lambda$ values)", zorder=3)
    ax.scatter(sm.total_cost, sm.AvgAcc, marker="^", s=22, color=PAL[1],
               label="Single models", zorder=2)
    ax.scatter(gpt.total_cost, gpt.AvgAcc, marker="D", s=24, color=PAL[2],
               label="GPT-5", zorder=3)
    ax.scatter(rnd.total_cost, rnd.AvgAcc, marker="x", s=24, color="0.35",
               label="Random routing", zorder=3)
    ax.set_xscale("log")
    ax.set_xlabel(r"Total cost on test partition (US dollars)")
    ax.set_ylabel("AvgAcc (%)")
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    _legend_above(ax, ncol=2, columnspacing=1.0)
    return _save(fig, "f08_cost_tradeoff_onecol", out, formats, dpi, show)


def fig09_accuracy_latency(out, formats, dpi, show):
    """OOF AvgAcc versus mean semantic extraction latency per query."""
    t = pd.read_csv(DATA / "decision_models_oof.csv").set_index("system")
    markers = {"JEV + SeLMRoute": "o", "Eos-0.8B + SeLMRoute": "^",
               "Laya + SeLMRoute": "D", "Julia-1 + SeLMRoute": "v",
               "JEV-Direct": "s"}
    fig, ax = _axes(2.75)
    for name, marker in markers.items():
        row = t.loc[name]
        if pd.isna(row.latency_ms_mean):
            continue
        ax.scatter(row.latency_ms_mean, row.AvgAcc, marker=marker, s=28,
                   label=name, zorder=3)
    ax.set_xlim(0, 700)
    ax.set_ylim(68.5, 73.0)
    ax.set_xlabel("Mean semantic extraction latency (ms/query)")
    ax.set_ylabel("OOF AvgAcc (%)")
    ax.xaxis.set_major_locator(MultipleLocator(100))
    ax.yaxis.set_major_locator(MultipleLocator(1))
    _legend_above(ax, ncol=2, columnspacing=0.8, handletextpad=0.4)
    return _save(fig, "f09_accuracy_latency_onecol", out, formats, dpi, show)


FIGURES = [fig01_architecture, fig02_entropy_stratified,
           fig03_representation_ablation, fig04_learner_ablation,
           fig05_decision_models, fig06_probe_stability, fig07_ood,
           fig08_cost_tradeoff, fig09_accuracy_latency]


def main(out: str | Path | None = "artifacts/paper_figures",
         formats=("png",), dpi: int = 600,
         show: bool = False) -> list[Path]:
    """Draw all manuscript figures and return the paths of written files."""
    if out is not None:
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
    if isinstance(formats, str):
        formats = (formats,)
    formats = tuple(f.lower().lstrip(".") for f in formats)
    if dpi <= 0:
        raise ValueError("dpi must be positive")
    written = []
    with plt.rc_context({"savefig.bbox": None}):
        for make in FIGURES:
            written.extend(make(out, formats, dpi, show))
    return written


if __name__ == "__main__":
    plt.switch_backend("Agg")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="artifacts/paper_figures", help="output directory")
    ap.add_argument("--formats", nargs="+", default=["png"], help="file formats to write")
    ap.add_argument("--dpi", type=int, default=600, help="resolution of raster formats")
    args = ap.parse_args()
    for path in main(args.out, args.formats, args.dpi):
        print("wrote", path)
