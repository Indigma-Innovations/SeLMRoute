# Reproducing the paper figures

This folder generates every figure of the SeLMRoute manuscript from
small result tables. Nothing is re-trained and no model or API is called, so it runs in a few seconds.

```bash
python reproduce_figures/make_figures.py                  # PDFs in artifacts/paper_figures/
python reproduce_figures/make_figures.py --out figs --png # custom folder, plus PNG previews
```

or open `notebooks/04_reproduce_figures.ipynb`. The only requirements are `pandas` and `matplotlib`, which are already dependencies of this repository.

## Figures and their inputs

| File | Figure | Input in `data/` |
|---|---|---|
| `f01_architecture.pdf` | 1. Framework overview | schematic, copied from `assets/` |
| `f02_entropy_stratified_onecol.pdf` | 2. ProbabilityMass $-$ HardOneHot by semantic-entropy quintile | `data/entropy_stratified.csv` |
| `f03_ablation_onecol.pdf` | 3. Representation ablation, five grouped 70/30 splits | `data/representation_ablation_seeds.csv` |
| `f04_router_ablation_onecol.pdf` | 4. Performance-learner ablation | `data/learner_ablation.csv` |
| `f05_oof_architecture_comparison.pdf` | 5. Decision model comparison (grouped five-fold OOF) | `data/decision_models_oof.csv` |
| `f06_probe_stability_onecol.pdf` | 6. Probe-selection stability, nested Lite-12 | `data/probe_selection_frequency.csv` |
| `f07_ood_generalization_onecol.pdf` | 7. Dataset-OOD and Domain-OOD | `data/ood_summary.csv` |
| `f08_cost_tradeoff_onecol.pdf` | 8. Quality-cost trade-off, 13-model pool | `data/cost_tradeoff.csv` |
| `f09_accuracy_latency_onecol.pdf` | 9. Accuracy versus semantic-extraction latency | `data/decision_models_oof.csv` |
