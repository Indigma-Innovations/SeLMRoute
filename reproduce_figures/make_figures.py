"""Reproduce the figures of the SeLMRoute manuscript.

Every figure is drawn from the small tables in ``reproduce_figures/data``. Run from the repository root:

    python reproduce_figures/make_figures.py                 # writes to artifacts/paper_figures
    python reproduce_figures/make_figures.py --out figs --png

or, in a notebook, display the figures without writing any file:

    from make_figures import main
    main(out=None, show=True)

The output file names match the ones used in the manuscript source.
"""
import argparse
from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib import rcParams
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"

NAVY, LIGHT, ORANGE, GREY = "#1F4E79", "#7F9DBF", "#D98B3A", "#A6A6A6"

rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman"],
    "font.size": 8,
    "axes.labelsize": 8,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 8,
    "legend.fontsize": 7.5,
    "axes.linewidth": 0.6,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def _style(ax, grid_axis: str = "x") -> None:
    getattr(ax, f"{grid_axis}axis").grid(True, linestyle="--", linewidth=0.4, alpha=0.5, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=2.5, width=0.6)


def _display(fig) -> None:
    """Show a figure inline in Jupyter, or in a window when run elsewhere."""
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


def _save(fig, out: Path | None, name: str, png: bool, show: bool) -> list[Path]:
    fig.tight_layout(pad=0.3)
    paths: list[Path] = []
    if out is not None:
        paths.append(out / f"{name}.pdf")
        fig.savefig(paths[0], bbox_inches="tight")
        if png:
            paths.append(out / f"{name}.png")
            fig.savefig(paths[-1], bbox_inches="tight", dpi=220)
    if show:
        _display(fig)
    plt.close(fig)
    return paths


def _dot_rows(ax, labels, means, errs, highlight):
    for i, (m, e) in enumerate(zip(means, errs, strict=True)):
        c = NAVY if i == highlight else LIGHT
        ax.errorbar(m, i, xerr=e, fmt="o", color=c, ecolor=c, markersize=5, elinewidth=1.3, capsize=3,
                    capthick=1.1, markeredgecolor="white", markeredgewidth=0.6, zorder=3)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels)


def fig02_entropy_stratified(out: Path | None, png: bool, show: bool) -> list[Path]:
    """Fig. 2: paired OOF difference ProbabilityMass - HardOneHot by semantic-entropy quintile."""
    t = pd.read_csv(DATA / "entropy_stratified.csv")
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    ax.axhline(0, color=GREY, lw=0.8, zorder=1)
    for x, y, lo, hi in zip(t.entropy_bin, t.diff_pp, t.ci_low_pp, t.ci_high_pp, strict=True):
        c = NAVY if lo > 0 else LIGHT
        ax.errorbar(x, y, yerr=[[y - lo], [hi - y]], fmt="o", color=c, ecolor=c, markersize=5, elinewidth=1.3,
                    capsize=3, markeredgecolor="white", markeredgewidth=0.6, zorder=3)
    ax.set_xticks(t.entropy_bin)
    ax.set_xticklabels([f"Q{int(v)}" for v in t.entropy_bin])
    ax.set_xlabel("Semantic-entropy quintile (Q1 = most certain)", labelpad=3)
    ax.set_ylabel("ProbabilityMass $-$ HardOneHot (pp)", labelpad=4)
    _style(ax, "y")
    return _save(fig, out, "f02_entropy_stratified_onecol", png, show)


def fig03_representation_ablation(out: Path | None, png: bool, show: bool) -> list[Path]:
    """Fig. 3: semantic-state ablation over the five grouped 70/30 splits (mean +- sd)."""
    names = {"probability_mass": "ProbabilityMass (40)", "primary": "Primary (16, soft)", "full": "Full (88)",
             "hard": "Hard (16)", "hard_onehot": "HardOneHot (40)"}
    d = pd.read_csv(DATA / "representation_ablation_seeds.csv")
    g = d.groupby("representation").AvgAcc.agg(["mean", "std"]).loc[list(names)].sort_values("mean")
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    _dot_rows(ax, [names[k] for k in g.index], g["mean"], g["std"], highlight=len(g) - 1)
    ax.set_xlabel("Dataset-Avg accuracy (%)", labelpad=4)
    _style(ax)
    ax.tick_params(axis="y", length=0)
    return _save(fig, out, "f03_ablation_onecol", png, show)


def fig04_learner_ablation(out: Path | None, png: bool, show: bool) -> list[Path]:
    """Fig. 4: performance-learner ablation with the ProbabilityMass state held fixed."""
    t = pd.read_csv(DATA / "learner_ablation.csv").sort_values("AvgAcc_mean", ascending=False).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    _dot_rows(ax, t.learner, t.AvgAcc_mean, t.AvgAcc_std, highlight=0)
    ax.set_ylim(len(t) - 0.5, -0.5)
    ax.set_xlim(68.9, 73.0)
    ax.xaxis.set_major_locator(MultipleLocator(0.5))
    ax.set_xlabel("Dataset-Avg accuracy (%)", labelpad=4)
    _style(ax)
    ax.tick_params(axis="y", length=0)
    return _save(fig, out, "f04_router_ablation_onecol", png, show)


def fig05_decision_models(out: Path | None, png: bool, show: bool) -> list[Path]:
    """Fig. 5: grouped five-fold OOF accuracy of the decision models, JEV-Direct and Best Single."""
    t = pd.read_csv(DATA / "decision_models_oof.csv").sort_values("AvgAcc").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    for i, (name, v) in enumerate(zip(t.system, t.AvgAcc, strict=True)):
        c = NAVY if name == "JEV + SeLMRoute" else (GREY if name in ("Best single", "JEV-Direct") else LIGHT)
        ax.barh(i, v - 66, left=66, height=0.62, color=c, edgecolor="white", zorder=3)
        ax.text(v + 0.05, i, f"{v:.2f}", va="center", fontsize=7.5,
                fontweight="bold" if name == "JEV + SeLMRoute" else "normal")
    ax.set_yticks(range(len(t)))
    ax.set_yticklabels(t.system)
    ax.set_xlim(66, 73.6)
    ax.set_xlabel("OOF Dataset-Avg accuracy (%)", labelpad=4)
    _style(ax)
    ax.tick_params(axis="y", length=0)
    return _save(fig, out, "f05_oof_architecture_comparison", png, show)


def fig06_probe_stability(out: Path | None, png: bool, show: bool) -> list[Path]:
    """Fig. 6: how often each probe is kept by the nested Lite-12 selection over the five outer folds."""
    t = pd.read_csv(DATA / "probe_selection_frequency.csv").sort_values(
        "selection_frequency", ascending=False, kind="stable")
    vals = t.selection_frequency.tolist()
    cmap = mcolors.LinearSegmentedColormap.from_list("stability", ["#C7D2DD", NAVY])
    norm = mcolors.Normalize(vmin=min(vals) - 0.15, vmax=max(vals))
    fig, ax = plt.subplots(figsize=(3.4, 3.6))
    ax.barh(range(len(t)), vals, height=0.68, color=[cmap(norm(v)) for v in vals], edgecolor="white",
            linewidth=0.5, zorder=3)
    ax.set_yticks(range(len(t)))
    ax.set_yticklabels(t.probe, fontsize=7.5)
    ax.set_ylim(len(t) - 0.5, -0.5)
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("Selection frequency across outer folds", labelpad=4)
    _style(ax)
    ax.tick_params(axis="y", length=0)
    return _save(fig, out, "f06_probe_stability_onecol", png, show)


def fig07_ood(out: Path | None, png: bool, show: bool) -> list[Path]:
    """Fig. 7: Dataset-OOD versus Domain-OOD AvgAcc per representation."""
    s = pd.read_csv(DATA / "ood_summary.csv")
    label = {"task_family": "TaskFamily", "tfidf_ridge": "TF-IDF + Ridge", "probability_mass": "ProbabilityMass",
             "full": "Full semantics", "gte": "GTE-Qwen2"}
    order = ["task_family", "tfidf_ridge", "probability_mass", "full", "gte"]
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    for i, name in enumerate(order):
        a = s[(s.system == name) & (s.protocol == "dataset-ood")].AvgAcc.iloc[0]
        b = s[(s.system == name) & (s.protocol == "domain-ood")].AvgAcc.iloc[0]
        ax.plot([a, b], [i, i], color=GREY, lw=0.8, zorder=2)
        ax.scatter(a, i, color=NAVY, s=22, zorder=3)
        ax.scatter(b, i, color=ORANGE, marker="s", s=22, zorder=3)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([label[o] for o in order])
    ax.set_xlabel("Dataset-Avg accuracy (%)", labelpad=4)
    handles = [Line2D([], [], marker="o", ls="", color=NAVY, markersize=5, label="Dataset-OOD"),
               Line2D([], [], marker="s", ls="", color=ORANGE, markersize=5, label="Domain-OOD")]
    ax.legend(handles=handles, fontsize=7, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    _style(ax)
    ax.tick_params(axis="y", length=0)
    return _save(fig, out, "f07_ood_generalization_onecol", png, show)


def fig08_cost_tradeoff(out: Path | None, png: bool, show: bool) -> list[Path]:
    """Fig. 8: quality-cost plane on the 13-model pool (means over five grouped test partitions)."""
    t = pd.read_csv(DATA / "cost_tradeoff.csv")
    fig, ax = plt.subplots(figsize=(3.4, 2.7))
    r = t[t.kind == "router"].sort_values("lambda")
    ax.plot(r.total_cost, r.AvgAcc, color=NAVY, lw=1.4, marker=".", ms=4, zorder=3,
            label=r"SeLMRoute ($\lambda$ sweep, incl. extraction)")
    sm = t[t.kind == "single_model"]
    ax.scatter(sm.total_cost, sm.AvgAcc, color=GREY, s=14, zorder=2, label="Single models")
    bl = t[t.kind == "baseline_model"]
    ax.scatter(bl.total_cost, bl.AvgAcc, color="#C00000", marker="D", s=24, zorder=4, label="GPT-5")
    rnd = t[t.system.str.startswith("Random")]
    ax.scatter(rnd.total_cost, rnd.AvgAcc, color="black", marker="x", s=18, zorder=4, label="Random")
    ax.set_xscale("log")
    ax.set_xlabel("Total candidate cost on test split (\\$, log scale)", labelpad=3)
    ax.set_ylabel("Dataset-Avg accuracy (%)", labelpad=4)
    ax.legend(fontsize=6.5, frameon=False, loc="upper left")
    _style(ax, "y")
    ax.xaxis.grid(True, which="major", linestyle="--", linewidth=0.4, alpha=0.5)
    return _save(fig, out, "f08_cost_tradeoff_onecol", png, show)


def fig09_accuracy_latency(out: Path | None, png: bool, show: bool) -> list[Path]:
    """Fig. 9: OOF accuracy versus mean semantic-extraction latency."""
    t = pd.read_csv(DATA / "decision_models_oof.csv").dropna(subset=["latency_ms_mean"]).set_index("system")
    style = {
        "JEV + SeLMRoute": (NAVY, "o", (-7, 4), "right"),
        "Eos-0.8B + SeLMRoute": ("#548235", "^", (-7, -6), "right"),
        "Laya + SeLMRoute": (ORANGE, "D", (8, 0), "left"),
        "Julia-1 + SeLMRoute": ("#7030A0", "v", (8, 0), "left"),
        "JEV-Direct": (LIGHT, "s", (8, -2), "left"),
    }
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    for name, (c, m, off, ha) in style.items():
        lat, acc = t.loc[name, "latency_ms_mean"], t.loc[name, "AvgAcc"]
        ax.scatter(lat, acc, s=46, color=c, marker=m, edgecolor="white", linewidth=0.7, zorder=3)
        ax.annotate(name, (lat, acc), xytext=off, textcoords="offset points", ha=ha, va="center", fontsize=7,
                    color=c, fontweight="bold" if name.startswith("JEV +") else "normal")
    ax.set_xlim(0, 700)
    ax.yaxis.set_major_locator(MultipleLocator(1))
    ax.set_xlabel("Semantic extraction latency (ms/query, mean)", labelpad=4)
    ax.set_ylabel("OOF Dataset-Avg accuracy (%)", labelpad=4)
    _style(ax, "x")
    ax.yaxis.grid(True, linestyle="--", linewidth=0.4, alpha=0.5, zorder=0)
    return _save(fig, out, "f09_accuracy_latency_onecol", png, show)


FIGURES = [fig02_entropy_stratified, fig03_representation_ablation, fig04_learner_ablation,
           fig05_decision_models, fig06_probe_stability, fig07_ood, fig08_cost_tradeoff, fig09_accuracy_latency]


def main(out: str | Path | None = "artifacts/paper_figures", png: bool = False, show: bool = False) -> list[Path]:
    """Draw every manuscript figure.

    out:  directory for the PDF files, or None to write nothing.
    png:  also write PNG previews (only when ``out`` is given).
    show: display each figure (inline in Jupyter).
    Returns the paths of the written files.
    """
    if out is not None:
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for make in FIGURES:
        written += make(out, png, show)
    return written


if __name__ == "__main__":
    plt.switch_backend("Agg")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="artifacts/paper_figures", help="output directory")
    ap.add_argument("--png", action="store_true", help="also write PNG previews")
    args = ap.parse_args()
    for p in main(args.out, args.png):
        print("wrote", p)
