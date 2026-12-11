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
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Patch, Rectangle
from matplotlib.ticker import MultipleLocator

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
SINGLE = 90 / 25.4
DOUBLE = 190 / 25.4

plt.style.use("petroff10")
PAL = plt.rcParams["axes.prop_cycle"].by_key()["color"]
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Liberation Sans"],
    "mathtext.fontset": "stixsans",
    "font.size": 8,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 6.5,
    "axes.linewidth": 0.7,
    "axes.edgecolor": "0.2",
    "axes.grid": True,
    "grid.color": "0.88",
    "grid.linewidth": 0.5,
    "axes.axisbelow": True,
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "legend.frameon": True,
    "legend.framealpha": 0.95,
    "legend.edgecolor": "0.75",
    "legend.fancybox": False,
    "legend.borderpad": 0.4,
    "legend.handlelength": 1.6,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 600,
})

PROBE_LABEL = {
    "math_reasoning": "Math reasoning", "code_reasoning": "Code reasoning", "formal_logic": "Formal logic",
    "factual_recall": "Factual recall", "social_affective": "Social-affective",
    "tool_interaction": "Tool interaction", "external_knowledge": "External knowledge",
    "current_information": "Current information", "domain_specialization": "Domain specialization",
    "reasoning_depth": "Reasoning depth", "constraint_density": "Constraint density",
    "context_integration": "Context integration", "decomposition_need": "Decomposition need",
    "ambiguity": "Ambiguity", "exactness": "Exactness", "answer_openness": "Answer openness",
}
NOUL_PROBES = {"math_reasoning", "code_reasoning", "formal_logic", "factual_recall", "social_affective",
               "tool_interaction", "external_knowledge", "current_information"}


def _tint(color, amount):
    """Mix a colour with white (amount = share of white)."""
    r, g, b = to_rgb(color)
    return (r + (1 - r) * amount, g + (1 - g) * amount, b + (1 - b) * amount)


def _axes(height):
    return plt.subplots(figsize=(SINGLE, height), layout="constrained")


def _category_axis(ax, labels, legend_rows=0.0):
    """Categorical y axis (first label on top); legend_rows adds empty space below for the legend."""
    ax.set_yticks(range(len(labels)), labels=labels)
    ax.set_ylim(len(labels) - 0.5 + legend_rows, -0.5)
    ax.yaxis.grid(False)
    ax.tick_params(axis="y", length=0)


def _legend(ax, handles, loc, **kwargs):
    ax.legend(handles=handles, loc=loc, **kwargs)


def _hboxes(ax, samples, styles, means=None):
    """Horizontal box plots (one per row) with the individual runs and the mean overlaid.

    samples: list of 1-D arrays; styles: list of (colour, hatch); means: optional list of means.
    """
    bp = ax.boxplot(samples, positions=np.arange(len(samples)), orientation="horizontal", widths=0.55, whis=(0, 100),
                    patch_artist=True, showfliers=False, medianprops={"color": "0.1", "linewidth": 1.2},
                    whiskerprops={"color": "0.3", "linewidth": 0.8}, capprops={"color": "0.3", "linewidth": 0.8},
                    boxprops={"linewidth": 0.8})
    for box, (color, hatch) in zip(bp["boxes"], styles, strict=True):
        box.set_facecolor(_tint(color, 0.35))
        box.set_edgecolor(color)
        box.set_hatch(hatch)
    for i, vals in enumerate(samples):
        vals = np.asarray(vals, float)
        offs = np.linspace(-0.16, 0.16, len(vals)) if len(vals) > 1 else np.zeros(1)
        ax.scatter(vals, i + offs, s=10, facecolor="white", edgecolor="0.15", linewidth=0.6, zorder=4)
        if means is not None:
            ax.scatter(means[i], i, marker="D", s=16, facecolor="0.1", edgecolor="white", linewidth=0.5, zorder=5)


def _box_handle(color, hatch, label):
    return Patch(facecolor=_tint(color, 0.35), edgecolor=color, hatch=hatch, linewidth=0.8, label=label)


RUN_HANDLE = Line2D([], [], marker="o", ls="none", markerfacecolor="white", markeredgecolor="0.15",
                    markersize=3.5, label="Individual run")
MEAN_HANDLE = Line2D([], [], marker="D", ls="none", markerfacecolor="0.1", markeredgecolor="white",
                     markersize=4, label="Mean")
MEDIAN_HANDLE = Line2D([], [], color="0.1", linewidth=1.2, label="Median")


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


def _box(ax, x, y, w, h, title, symbol, body):
    ax.add_patch(Rectangle((x, y), w, h, facecolor="white", edgecolor="0.25", linewidth=0.8))
    ax.text(x + w / 2, y + h - 0.045, title, ha="center", va="top", fontsize=8, fontweight="bold")
    ax.text(x + w / 2, y + h - 0.16, symbol, ha="center", va="top", fontsize=8)
    ax.text(x + w / 2, y + h - 0.30, body, ha="center", va="top", fontsize=7, linespacing=1.3)


def _arrow(ax, x0, x1, y):
    ax.add_patch(FancyArrowPatch((x0, y), (x1, y), arrowstyle="-|>", mutation_scale=8, linewidth=0.8,
                                 color="0.25", shrinkA=0, shrinkB=0))


def _brace(ax, x0, x1, y, text):
    ax.plot([x0, x0, x1, x1], [y + 0.025, y, y, y + 0.025], color="0.35", linewidth=0.7)
    ax.text((x0 + x1) / 2, y - 0.035, text, ha="center", va="top", fontsize=7)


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
    x = t.entropy_bin.to_numpy()
    y = t.diff_pp.to_numpy()
    lo, hi = t.ci_low_pp.to_numpy(), t.ci_high_pp.to_numpy()
    sig = (lo > 0) | (hi < 0)
    c = PAL[0]
    fig, ax = _axes(2.45)
    ax.axhline(0, color="0.35", linestyle="--", linewidth=0.8, zorder=1)
    ax.errorbar(x, y, yerr=np.vstack([y - lo, hi - y]), fmt="none", ecolor=c, elinewidth=1.0, capsize=2.5,
                capthick=0.8, zorder=2)
    ax.scatter(x[sig], y[sig], marker="o", s=26, color=c, edgecolor="0.1", linewidth=0.5, zorder=3)
    ax.scatter(x[~sig], y[~sig], marker="o", s=26, facecolor="white", edgecolor=c, linewidth=1.0, zorder=3)
    ax.set_xticks(x, labels=[f"Q{int(b)}\n{a:.2f}-{z:.2f}" for b, a, z in
                             zip(x, t.entropy_min, t.entropy_max, strict=True)])
    ax.set_xlim(x.min() - 0.5, x.max() + 0.5)
    ax.set_ylim(min(-1.0, lo.min() - 0.3), hi.max() + 1.6)
    ax.xaxis.grid(False)
    ax.yaxis.set_major_locator(MultipleLocator(1))
    ax.set_xlabel("Quintile of mean semantic entropy (range of entropy values)")
    ax.set_ylabel("Accuracy difference, ProbabilityMass\nminus HardOneHot (pp)")
    handles = [Line2D([], [], marker="o", ls="none", color=c, markeredgecolor="0.1", markersize=5,
                      label="Difference, 95% CI excludes 0"),
               Line2D([], [], marker="o", ls="none", markerfacecolor="white", markeredgecolor=c, markersize=5,
                      label="Difference, 95% CI includes 0"),
               Line2D([], [], color=c, linewidth=1.0, label="95% bootstrap CI"),
               Line2D([], [], color="0.35", linestyle="--", linewidth=0.8, label="No difference")]
    _legend(ax, handles, "upper left")
    return _save(fig, "f02_entropy_stratified_onecol", out, formats, dpi, show)


def fig03_representation_ablation(out, formats, dpi, show):
    """Representation ablation: distribution over the five grouped 70/30 splits."""
    names = {"probability_mass": "ProbabilityMass (40)", "primary": "Primary (16)", "full": "Full (88)",
             "hard": "Hard (16)", "hard_onehot": "HardOneHot (40)"}
    soft = {"probability_mass", "primary", "full"}
    d = pd.read_csv(DATA / "representation_ablation_seeds.csv")
    order = d.groupby("representation").AvgAcc.mean().loc[list(names)].sort_values(ascending=False).index
    samples = [d.loc[d.representation == k, "AvgAcc"].to_numpy() for k in order]
    styles = [(PAL[0], "") if k in soft else (PAL[1], "////") for k in order]
    fig, ax = _axes(3.0)
    _hboxes(ax, samples, styles, means=[s.mean() for s in samples])
    _category_axis(ax, [names[k] for k in order], legend_rows=2.3)
    lo = min(s.min() for s in samples)
    hi = max(s.max() for s in samples)
    ax.set_xlim(lo - 0.25, hi + 0.25)
    ax.xaxis.set_major_locator(MultipleLocator(0.5))
    ax.set_xlabel("AvgAcc over five grouped 70/30 splits (%)")
    handles = [_box_handle(PAL[0], "", "Graded (probabilistic) state"),
               _box_handle(PAL[1], "////", "Hard (discrete) state"),
               MEDIAN_HANDLE, MEAN_HANDLE, RUN_HANDLE]
    _legend(ax, handles, "lower center", ncol=2, columnspacing=1.0)
    return _save(fig, "f03_ablation_onecol", out, formats, dpi, show)


def fig04_learner_ablation(out, formats, dpi, show):
    """Performance-learner ablation with ProbabilityMass fixed: distribution over the five splits."""
    groups = {"CatBoost": ("Gradient boosting", PAL[0], ""), "Random Forest": ("Tree ensemble", PAL[4], "...."),
              "MLP": ("Neural network", PAL[2], "xxxx"), "Ridge": ("Linear model", PAL[1], "////"),
              "OLS": ("Linear model", PAL[1], "////")}
    d = pd.read_csv(DATA / "learner_ablation_splits.csv")
    order = d.groupby("learner").AvgAcc.mean().loc[list(groups)].sort_values(ascending=False).index
    samples = [d.loc[d.learner == k, "AvgAcc"].to_numpy() for k in order]
    styles = [groups[k][1:] for k in order]
    fig, ax = _axes(3.1)
    _hboxes(ax, samples, styles, means=[s.mean() for s in samples])
    _category_axis(ax, list(order), legend_rows=2.8)
    lo = min(s.min() for s in samples)
    hi = max(s.max() for s in samples)
    ax.set_xlim(lo - 0.3, hi + 0.3)
    ax.xaxis.set_major_locator(MultipleLocator(1))
    ax.set_xlabel("AvgAcc over five grouped 70/30 splits (%)")
    seen, handles = set(), []
    for k in groups:
        label, color, hatch = groups[k]
        if label not in seen:
            seen.add(label)
            handles.append(_box_handle(color, hatch, label))
    handles += [MEDIAN_HANDLE, MEAN_HANDLE, RUN_HANDLE]
    _legend(ax, handles, "lower center", ncol=2, columnspacing=1.0)
    return _save(fig, "f04_router_ablation_onecol", out, formats, dpi, show)


def fig05_decision_models(out, formats, dpi, show):
    """Decision models: distribution of AvgAcc over the five OOF folds, with the pooled OOF value."""
    kinds = {
        "SeLMRoute, prob. mass": (PAL[0], ""),
        "SeLMRoute, hard": (PAL[1], "////"),
        "Direct routing": (PAL[2], "xxxx"),
        "Best fixed candidate": (PAL[8], "...."),
    }
    kind_of = {"JEV + SeLMRoute": "SeLMRoute, prob. mass", "Eos-0.8B + SeLMRoute": "SeLMRoute, prob. mass",
               "Laya + SeLMRoute": "SeLMRoute, prob. mass", "Julia-1 + SeLMRoute": "SeLMRoute, prob. mass",
               "JEV Hard semantics": "SeLMRoute, hard", "JEV-Direct": "Direct routing",
               "Best single": "Best fixed candidate"}
    label_of = {"JEV + SeLMRoute": "JEV", "Eos-0.8B + SeLMRoute": "Eos-0.8B", "Laya + SeLMRoute": "Laya",
                "Julia-1 + SeLMRoute": "Julia-1", "JEV Hard semantics": "JEV, hard", "JEV-Direct": "JEV-Direct",
                "Best single": "Best single (Qwen3-8B)"}
    folds = pd.read_csv(DATA / "decision_models_folds.csv")
    pooled = pd.read_csv(DATA / "decision_models_oof.csv").set_index("system").AvgAcc
    order = [s for s in pooled.sort_values(ascending=False).index if s in set(folds.system)]
    samples = [folds.loc[folds.system == s, "AvgAcc"].to_numpy() for s in order]
    styles = [kinds[kind_of[s]] for s in order]
    fig, ax = _axes(3.6)
    _hboxes(ax, samples, styles, means=None)
    ax.scatter([pooled[s] for s in order], range(len(order)), marker="D", s=18, facecolor="0.1",
               edgecolor="white", linewidth=0.5, zorder=5)
    if "Best single" not in order:
        ax.axvline(pooled["Best single"], color=PAL[8], linestyle="--", linewidth=1.0, zorder=1)
    _category_axis(ax, [label_of[s] for s in order], legend_rows=3.6)
    lo = min(s.min() for s in samples)
    hi = max(s.max() for s in samples)
    ax.set_xlim(lo - 0.4, hi + 0.4)
    ax.xaxis.set_major_locator(MultipleLocator(1))
    ax.set_xlabel("AvgAcc per outer fold, grouped five-fold OOF (%)")
    present = {kind_of[s] for s in order}
    handles = [_box_handle(c, h, k) for k, (c, h) in kinds.items() if k in present]
    if "Best single" not in order:
        handles.append(Line2D([], [], color=PAL[8], linestyle="--", label="Best fixed candidate"))
    handles += [MEDIAN_HANDLE,
                Line2D([], [], marker="D", ls="none", markerfacecolor="0.1", markeredgecolor="white",
                       markersize=4, label="Pooled OOF"),
                Line2D([], [], marker="o", ls="none", markerfacecolor="white", markeredgecolor="0.15",
                       markersize=3.5, label="Individual fold")]
    _legend(ax, handles, "lower center", ncol=2, columnspacing=1.0)
    return _save(fig, "f05_oof_architecture_comparison", out, formats, dpi, show)


def fig06_probe_stability(out, formats, dpi, show):
    """Nested Lite-12 selection: which probes each outer fold keeps."""
    sel = pd.read_csv(DATA / "probe_selection_by_fold.csv")
    sel["selected"] = sel.selected.astype(str).str.lower().isin(["true", "1"])
    folds = sorted(sel.outer_fold.unique())
    stats = (sel.groupby("probe").agg(count=("selected", "sum"), rank=("rank", "mean"))
             .sort_values(["count", "rank"], ascending=[False, True]))
    probes = list(stats.index)
    style = {"Noul": (PAL[0], "o"), "Score": (PAL[1], "s")}
    fig, ax = _axes(3.35)
    for i, p in enumerate(probes):
        kind = "Noul" if p in NOUL_PROBES else "Score"
        color, marker = style[kind]
        for j, f in enumerate(folds):
            chosen = bool(sel.loc[(sel.probe == p) & (sel.outer_fold == f), "selected"].iloc[0])
            if chosen:
                ax.scatter(j, i, marker=marker, s=42, color=color, edgecolor="0.1", linewidth=0.5, zorder=3)
            else:
                ax.scatter(j, i, marker=marker, s=42, facecolor="white", edgecolor="0.7", linewidth=0.7, zorder=3)
        ax.text(len(folds) - 0.35, i, f"{int(stats.loc[p, 'count'])}/{len(folds)}", va="center", ha="left",
                fontsize=7)
    _category_axis(ax, [PROBE_LABEL.get(p, p) for p in probes])
    ax.set_xticks(range(len(folds)), labels=[str(int(f) + 1) for f in folds])
    ax.set_xlim(-0.6, len(folds) + 0.3)
    ax.set_ylim(len(probes) + 2.3, -1.6)
    ax.xaxis.grid(False)
    ax.yaxis.grid(True, color="0.93")
    ax.text(len(folds) - 0.35, -1.0, "Total", va="center", ha="left", fontsize=7, fontweight="bold")
    ax.set_xlabel("Outer fold of the nested selection")
    handles = [Line2D([], [], marker="o", ls="none", color=PAL[0], markeredgecolor="0.1", markersize=5.5,
                      label="Noul probe, selected"),
               Line2D([], [], marker="s", ls="none", color=PAL[1], markeredgecolor="0.1", markersize=5.5,
                      label="Score probe, selected"),
               Line2D([], [], marker="o", ls="none", markerfacecolor="white", markeredgecolor="0.7",
                      markersize=5.5, label="Not selected")]
    _legend(ax, handles, "lower center", ncol=2, columnspacing=1.0)
    return _save(fig, "f06_probe_stability_onecol", out, formats, dpi, show)


def fig07_ood(out, formats, dpi, show):
    """Dataset-OOD and Domain-OOD AvgAcc per representation."""
    s = pd.read_csv(DATA / "ood_summary.csv")
    labels = {"gte": "GTE-Qwen2", "full": "Full (88)", "probability_mass": "ProbabilityMass (40)",
              "tfidf_ridge": "TF-IDF + Ridge", "task_family": "TaskFamily"}
    p = s.pivot(index="system", columns="protocol", values="AvgAcc").loc[list(labels)]
    ds, dm = p["dataset-ood"].to_numpy(), p["domain-ood"].to_numpy()
    fig, ax = _axes(2.3)
    for i, (a, b) in enumerate(zip(ds, dm, strict=True)):
        ax.plot([a, b], [i, i], color="0.6", linewidth=0.9, linestyle=":", zorder=2)
    ax.scatter(ds, range(len(p)), marker="o", s=30, color=PAL[0], edgecolor="0.1", linewidth=0.5, zorder=3)
    ax.scatter(dm, range(len(p)), marker="s", s=28, color=PAL[2], edgecolor="0.1", linewidth=0.5, zorder=3)
    _category_axis(ax, [labels[k] for k in p.index])
    ax.set_xlim(min(ds.min(), dm.min()) - 0.3, max(ds.max(), dm.max()) + 1.3)
    ax.xaxis.set_major_locator(MultipleLocator(0.5))
    ax.set_xlabel("AvgAcc on held-out data (%)")
    handles = [Line2D([], [], marker="o", ls="none", color=PAL[0], markeredgecolor="0.1", markersize=5.5,
                      label="Dataset-OOD (one dataset held out)"),
               Line2D([], [], marker="s", ls="none", color=PAL[2], markeredgecolor="0.1", markersize=5.5,
                      label="Domain-OOD (one domain held out)"),
               Line2D([], [], color="0.6", linestyle=":", linewidth=0.9, label="Change between protocols")]
    _legend(ax, handles, "lower right")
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
    fig, ax = _axes(2.75)
    ax.plot(r.total_cost, r.AvgAcc, color=PAL[0], linewidth=1.3, marker="o", markersize=3, zorder=3)
    ax.scatter(sm.total_cost, sm.AvgAcc, marker="^", s=24, color=PAL[1], edgecolor="0.1", linewidth=0.4, zorder=2)
    ax.scatter(gpt.total_cost, gpt.AvgAcc, marker="D", s=26, color=PAL[2], edgecolor="0.1", linewidth=0.4, zorder=4)
    ax.scatter(rnd.total_cost, rnd.AvgAcc, marker="X", s=30, color="0.25", linewidth=0.4, zorder=4)
    for lam, dx, dy in ((0.0, 4, 5), (0.2, -5, 5), (1.0, -5, 0)):
        row = r[np.isclose(r["lambda"], lam)]
        if not row.empty:
            ax.annotate(rf"$\lambda$={lam:g}", (row.total_cost.iloc[0], row.AvgAcc.iloc[0]), xytext=(dx, dy),
                        textcoords="offset points", fontsize=6.5, ha="left" if dx > 0 else "right")
    ax.set_xscale("log")
    ax.set_ylim(min(t.AvgAcc.min(), 44) - 2, r.AvgAcc.max() + 11)
    ax.set_xlabel("Total cost of the test partition in US dollars (log scale)")
    ax.set_ylabel("AvgAcc (%)")
    handles = [Line2D([], [], color=PAL[0], marker="o", markersize=3, linewidth=1.3,
                      label=r"SeLMRoute, $\lambda$ from 0 to 1"),
               Line2D([], [], marker="^", ls="none", color=PAL[1], markeredgecolor="0.1", markersize=5,
                      label="Single candidate models"),
               Line2D([], [], marker="D", ls="none", color=PAL[2], markeredgecolor="0.1", markersize=5,
                      label="GPT-5 (reference)"),
               Line2D([], [], marker="X", ls="none", color="0.25", markersize=5.5, label="Random routing")]
    _legend(ax, handles, "upper left", ncol=2, columnspacing=0.8)
    return _save(fig, "f08_cost_tradeoff_onecol", out, formats, dpi, show)


def fig09_accuracy_latency(out, formats, dpi, show):
    """OOF AvgAcc versus mean semantic extraction latency per query."""
    t = pd.read_csv(DATA / "decision_models_oof.csv").set_index("system")
    marks = {"JEV + SeLMRoute": ("JEV (remote API)", "o", PAL[0]),
             "Eos-0.8B + SeLMRoute": ("Eos-0.8B (local)", "^", PAL[4]),
             "Laya + SeLMRoute": ("Laya (local)", "s", PAL[1]),
             "Julia-1 + SeLMRoute": ("Julia-1 (local)", "v", PAL[5]),
             "JEV-Direct": ("JEV-Direct (remote API)", "X", PAL[2])}
    fig, ax = _axes(2.6)
    handles = []
    for name, (label, marker, color) in marks.items():
        row = t.loc[name]
        if pd.isna(row.latency_ms_mean):
            continue
        ax.scatter(row.latency_ms_mean, row.AvgAcc, marker=marker, s=40, color=color, edgecolor="0.1",
                   linewidth=0.5, zorder=3)
        handles.append(Line2D([], [], marker=marker, ls="none", color=color, markeredgecolor="0.1",
                              markersize=6, label=label))
    ax.axhline(t.loc["Best single", "AvgAcc"], color=PAL[8], linestyle="--", linewidth=1.0, zorder=1)
    handles.append(Line2D([], [], color=PAL[8], linestyle="--", label="Best fixed candidate"))
    ax.set_xlim(0, 700)
    ax.set_ylim(68.5, 73.2)
    ax.xaxis.set_major_locator(MultipleLocator(100))
    ax.yaxis.set_major_locator(MultipleLocator(1))
    ax.set_xlabel("Mean semantic extraction latency (ms per query)")
    ax.set_ylabel("OOF AvgAcc (%)")
    # _legend(ax, handles, "lower right")
    y0, y1 = ax.get_ylim()
    above_line = (t.loc["Best single", "AvgAcc"] + 0.15 - y0) / (y1 - y0)
    _legend(ax, handles, "lower right", bbox_to_anchor=(1.0, above_line))
    return _save(fig, "f09_accuracy_latency_onecol", out, formats, dpi, show)


FIGURES = [fig01_architecture, fig02_entropy_stratified, fig03_representation_ablation, fig04_learner_ablation,
           fig05_decision_models, fig06_probe_stability, fig07_ood, fig08_cost_tradeoff, fig09_accuracy_latency]


def main(out: str | Path | None = "artifacts/paper_figures", formats=("png",), dpi: int = 600,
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
