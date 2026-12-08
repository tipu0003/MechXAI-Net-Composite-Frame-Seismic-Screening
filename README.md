# MechXAI-Net: Composite Building Frame Seismic Response Screening

Reproducible STAAD.Pro CONNECT Edition V22 Update 9 inputs, actual FE response
tables, and model/evaluation scripts for regular RC, CES, CFST building frames.

## Dataset
5,016 case records represent 2,520 physically distinct elastic configurations.
The E250/E350 variants share the structural elastic response but have different
steel cost factors. Every paired steel-grade response is assigned to the same
fit/calibration/test split, preventing leakage.

The dataset contains 24 RC, 2,496 CES and 2,496 CFST cases across four heights
(6, 8, 10, 12 storeys). An independently simulated 250-case 14-storey
challenge supports domain detection. The plan is 20 by 30 m, with 30 column
positions, 3 m storey height and fixed supports.

Modal periods are extracted from twelve eigenmodes. Equivalent-static forces
use separate IS 1893 empirical periods (RC: 0.075 H^0.75; composites:
0.080 H^0.75), not eigenperiod labels.

## Directory layout
02_models: FE generator, input manifests, STAAD CLI runner, compressed model decks.
03_results: FE response tables, run status, physical-group-safe split IDs.
04_ml: CNN-Transformer code, baseline training, ablation, grouped holdouts,
calibration, OOD diagnostics, five seed checkpoints, and result CSV files.
05_manuscript: reproducible paper-figure scripts and vector graphics only,
not manuscript drafts or private reviewer communications.
06_audit: package and computational environment audit and numerical checks.

## Run procedure
1. Extract all five 02_models/STAAD_Inputs_*.zip archives into the repository root.
2. Check the installed STAAD executable path in 02_models/run_full_fe_solver.py.
3. Run python 02_models/run_full_fe_solver.py --workers 10
4. Run python 03_results/extract_fe_results.py
5. Run python 03_results/assemble_verified_database.py
6. Run python 04_ml/run_mechxai.py --stage random
7. Run additional stages: baselines, ablations, grouped, curves.
8. Run run_rc_sensitivity.py, run_conditional_coverage.py,
   run_ood_diagnostics.py, and run_attributions.py for supporting analyses.
9. Run python 05_manuscript/export_results_tables_figures.py to export figures.

## Interpretation and limits
The numerical model assumes elastic transformed sections, uncracked gross
stiffness, perfect composite interaction, rigid diaphragms and fixed supports.
Results concern idealized code-based response screening, not nonlinear seismic
resilience, experimentally established earthquake safety or final code approval.
Group-held-out accuracy and conformal coverage limitations must be considered.
A domain flag is descriptive, not a risk or safety metric.

Full raw solver ANL reports can be regenerated from the supplied STAAD input
decks; only parsed ground-truth response records and source SHA values are
committed. The separate Zenodo evidence ZIP contains selected example reports.

Public code and data location:
https://github.com/tipu0003/MechXAI-Net-Composite-Frame-Seismic-Screening


## Conceptual figures
The methodology and network diagrams use original editable vector artwork.
Their drawing scripts are in 05_manuscript/conceptual_figures/source.
Run python 05_manuscript/make_method_figures.py from the repository root to regenerate the methodology, geometry, placement masks and architecture figures.
Feature-grid fills and sampled neuron symbols are schematic. The diagrams show the implemented tensor mapping, pooling, positional embedding, masked Transformer, tabular branch and regression head.
