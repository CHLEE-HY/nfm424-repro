# Figures and tables

This page lists the module that computes each figure panel and table and the files it writes to `OUT`. Every panel has a CSV with its data and a PNG and a PDF plotted from that CSV. The plots show the content of the published panels, not their layout. Values in CSV files are not rounded. Files with a `note_` prefix hold the values given in the Supplementary Notes.

## Literature

| Item | Module under `nfm424.literature` | Files under the output directory |
|---|---|---|
| Fig. 1b–e | `groups`, `descriptors`, `panels` | `figures/fig_1b.csv` through `figures/fig_1e.csv` |
| Fig. 2a,b | `extraction`, `tables`, `panels` | `figures/fig_2a.csv`, `figures/fig_2b.csv` |
| Fig. 3a–c | `graph`, `vocabulary`, `panels` | `figures/fig_3a.csv` through `figures/fig_3c.csv` |
| Fig. S1a,b and S2a,b | `groups`, `descriptors`, `panels` | `figures/fig_S1a.csv`, `figures/fig_S1b.csv`, `figures/fig_S2a.csv`, `figures/fig_S2b.csv` |
| Fig. S4a–e | `learning`, `panels` and shared `nfm424.model` functions | `figures/fig_S4a.csv` through `figures/fig_S4e.csv` |
| Tables 1, S1 and S2 | `descriptors`, `citation`, `tables` | `tables/table_1.csv`, `tables/table_S1.csv`, `tables/table_S2.csv` |
| Descriptor table and training rows | `extraction`, `descriptors`, `analysis` | `intermediate/descriptors.csv`, `intermediate/training.csv` |
| Papers behind Table S1 | `citation` | `intermediate/citing_papers.csv`, `intermediate/citation_summary.json` |
| Papers behind Fig. 3c and bootstrap of the ranking | `graph` | `intermediate/paper_factors.csv`, `intermediate/factor_stability.json` |

Figure 1a is a qualitative schematic without quantitative source scores. Each quantitative panel has a PNG and a PDF beside its CSV.

## Model

The modules below are in `nfm424.model`. Each figure stem under `figures/` has a CSV, a PNG and a PDF. Figures 4c and S7 use SHAP values averaged over models. Figures S8b and S9 use the reference model. SHAP values are in log odds.

| Figure or table | Computation | Output under OUT |
|---|---|---|
| Fig. 4a | `outcomes.frequencies` | `figures/fig_4a` |
| Fig. 4b and concentration comparison | `screening.score_grid` | `figures/fig_4b`, `intermediate/model_scores.csv` |
| Fig. 4c | `effects.candidate_effects` | `figures/fig_4c`, `intermediate/candidate_shap.csv` |
| Fig. 5a, b | `hosts.composition_points`, `hosts.host_scores` | `figures/fig_5a`, `figures/fig_5b` |
| Fig. 5c | Qualitative schematic | No numerical panel |
| Fig. S3 and Table S3 | `classifiers.compare` | `figures/fig_S3a`, `figures/fig_S3b`, `tables/table_S3.csv`, `tables/table_S3_inputs.csv` |
| Table S4 | `validation.transfer` | `tables/table_S4.csv`, `tables/table_S4_holdout.csv`, `tables/table_S4_learning.csv` |
| Fig. S5 | `design.candidates`, `screening.screen` | `figures/fig_S5a`, `figures/fig_S5b`, `intermediate/candidates.csv` |
| Fig. S6 | `outcomes.single_dopants` | `figures/fig_S6a`, `figures/fig_S6b` |
| Fig. S7 | `effects.candidate_effects` | `figures/fig_S7a` |
| Fig. S8 | `outcomes.no_gain`, `effects.dependence` | `figures/fig_S8a`, `figures/fig_S8b` |
| Fig. S9 | `effects.feature_swarm` | `figures/fig_S9a` |

## Electrochemistry and X-ray diffraction

| Item | Module under `nfm424.experiment` | Files under the output directory |
|---|---|---|
| Fig. 6a–d | `figure_6` | `figures/fig_6a.csv` through `figures/fig_6d.csv` |
| Fig. S10a | `figures_xrd`, `diffraction` | `figures/fig_S10a.csv` |
| Fig. S10b | `figures_xrd`, `extra_peaks` | `figures/fig_S10b.csv` |
| Fig. S10c | `figures_xrd`, `reflections` | `figures/fig_S10c.csv` |
| Fig. S11a–c | `figures_cells` | `figures/fig_S11a.csv` through `figures/fig_S11c.csv` |
| Fig. S12a | `figures_xrd` | `figures/fig_S12a.csv` |
| Fig. S12b, c | `figures_cells`, `electrochemistry` | `figures/fig_S12b.csv`, `figures/fig_S12c.csv` |
| Fig. S13a–c | `figures_cells` | `figures/fig_S13a.csv` through `figures/fig_S13c.csv` |
| Table S5 | `tables`, `samples` | `tables/table_S5.csv` |
| Table S6 | `tables`, `electrochemistry` | `tables/table_S6.csv`, `tables/table_S6_change.csv` |
| Note S1, numerical screen and intercepts | `diffraction`, `extra_peaks` | `tables/note_S1_extra_peaks.csv`, `tables/note_S1_intercepts.csv` |
| Note S1, lattice parameter | `diffraction`, `reflections` | `tables/note_S1_reflections.csv`, `tables/note_S1_lattice.csv`, `tables/note_S1_lattice_slopes.csv`, `tables/note_S1_lattice_treatments.csv` |
| Note S2, tolerance | `electrochemistry`, `tables` | `tables/note_S2_tolerance.csv`, `tables/note_S2_capacity_change.csv` |

`table_S6_change.csv` gives the capacity changes against the undoped sample that the text quotes. Tables and panel data are not rounded. Labels in the drawings are rounded half up.
