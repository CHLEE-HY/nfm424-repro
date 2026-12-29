# Input files

`nfm424 ... --data DIR --out OUT` reads everything from one folder, `DIR`, and writes only to `OUT`. The input data are not part of the repository. The program stops with the name of the file if one is missing. `examples/demo/make_demo_data.py` writes a complete synthetic folder of this form.

```
DIR/
├── literature/
│   ├── corpus.parquet, abstracts.csv.gz
│   ├── responses/     answers of the language model
│   ├── properties/    element tables and reference structures
│   ├── graphs/        knowledge graphs and their term labels
│   └── citations/     reference lists of the Na papers
├── electrochem/       charge–discharge data of cells A and B
└── xrd/               diffraction patterns
```

## Literature

All paths in this section are relative to `literature/` in the input directory. The analysis reads local records. It makes no requests to bibliographic services or language models. Use UTF-8 for text. A paper's `id` is an opaque, case-sensitive string shared by the indexes, responses and graphs. Preserve the order of records and responses.

| File | Fields and units |
|---|---|
| `corpus.parquet` | One row per screened record. The analysis reads `id`. Optional collection uses `doi, openalex_id, title, year, has_abstract`. The last field is a boolean eligibility flag. The remaining metadata fields are `cited_by_count, venue, source_list, corpus_tags, referenced_works, abstract_source, send_to_extract, collect_path`. |
| `abstracts.csv.gz` | One row per available abstract with `id, doi, openalex_id, title, year, source, abstract`. Publication year is a calendar year and may be empty. |
| `responses/pass1.jsonl.gz`, `responses/pass2_li.jsonl.gz` | Each line contains a batch with `model, ids, papers`. Paper fields include `id, materials`. A material contains `family, host_formula, dopants, capacity, life, rate`, evidence text and, for the second extraction, `structure`. See the corresponding prompt and schema for the allowed values. |
| `responses/stacking.jsonl.gz` | Each batch has `ids, papers`. Each paper has `id` and a list of `materials` with `host_formula, stacking`. |
| `responses/host_perf.jsonl.gz` | Optional archived extraction of host performance. Select the matching `prompt` and `model` fields as shown in the [acquisition instructions](../acquisition/README.md#reading-the-optional-host-performance-archive). Each paper has `id, values`. Units include mAh/g for capacity, % for retention, V for limits and degrees Celsius for temperature. This file is outside the descriptor and figure calculations. |
| `properties/mass_defaults.csv` | `family, formula` for molar mass conversion if the host formula is unavailable. |
| `properties/oxidation_states.csv` | `element, oxidation_state, spin`. Oxidation state is a signed integer. Spin may be blank. |
| `properties/mo_bond_energy.csv` | `element, D298_kJmol, uncertainty, source, page`. Gas-phase metal–oxygen bond dissociation energies and uncertainties at 298 K are in kJ/mol. |
| `properties/alkali.csv` | `element, standard_potential_V_vs_SHE, source`. Standard potentials are in V versus the standard hydrogen electrode. |
| `properties/anchors.csv` | `family, formula, Ni, Co, Mn, Fe, alkali_content, a, c, O_z, quality, source_type, source`. Metal fractions are per metal site, alkali content per formula unit, lattice parameters in Å and oxygen z fractional. |
| `graphs/papers.jsonl.gz` | Each line contains a paper `id` and `relations`, a list of subject, predicate and object triples. |
| `graphs/term_labels.json`, `graphs/property_labels.json` | Maps from exact node text to a coarse classification object with `cls`, and from candidate property text to a class string, respectively. |
| `graphs/examples.csv` | `id, alkali, dopant, q, dop_node, p1, dop_is_subject, node, triple2, effect`. The second relation uses vertical bars as separators. The boolean specifies the direction of the first relation. |
| `citations/doped_works.json`, `citations/merged_ids.json`, `citations/additional_works.json` | OpenAlex work list for doped hosts, merged identifier map and supplemental work map by paper ID. Work fields include `id, doi, referenced_works`. |
| `citations/crossref.json`, `citations/additional_crossref.json` | Maps from DOI to Crossref records. The `reference` array contains DOI or bibliographic text fields. |
| `citations/cited_works.json`, `citations/titles_by_doi.json`, `citations/additional_titles.json` | OpenAlex records with `id, doi, title`, a DOI-to-title map and supplemental `doi` and `oa` maps. The latter maps each OpenAlex ID to a DOI–title pair. |
| `citations/labels.csv` | `key, cat, dopants, conf`. The analysis uses the unique reference key and category. LL and LLD denote layered lithium oxides, UN denotes unclassified references. |

D01 to D19 are the descriptors of Table 1. `src/nfm424/layout.py` lists the name, symbol and unit of each.

The literature stage writes `intermediate/descriptors.csv` with one row per O3 material. It contains `id, doi, title, year, alkali, family, structure, host_formula, dopant, dopant_mol_pct, capacity, life, rate, amount_text, capacity_evidence, life_evidence, rate_evidence, calculated_structure`, D01–D19 and `cations`. A hyphen denotes an undoped row. A plus sign separates co-dopants and spaces separate identified cations. A slash separates tested doses without a unique selected amount. Outcomes use `improved`, `not_improved` and `not_mentioned`. Missing descriptors are empty. D01, D08–D10, D12 and D16 are in Å, D04 and D15 in kJ/mol and D17 in V versus SHE. D06 is a fraction of transition-metal sites. Other descriptors are dimensionless. The model stage reads this table before imputation. The pooled, imputed rows are available in `intermediate/training.csv`.

## Model

Run the literature stage first and use the same output directory for both stages. The model uses the following inputs.

| Path | Fields and units |
|---|---|
| `OUT/intermediate/descriptors.csv` | All O3 records before imputation. Preserve record order and paper identifiers. The model uses `id`, `alkali`, `family`, `host_formula`, `dopant`, `cations`, `capacity`, `life`, `rate` and `D01` through `D19`. The last 19 columns use Table 1 units. D06 is a fraction of transition-metal (TM) sites. A dash in `dopant` denotes an undoped sample. Cation symbols are space-separated. |
| `literature/properties/{oxidation_states,mo_bond_energy,alkali,anchors}.csv` | The same property tables as in the literature stage provide valence, spin, bond energy (kJ/mol), potential (V vs. SHE), metal fractions, lattice parameters (Å) and fractional oxygen coordinates for the candidate and host calculations. |
| `configs/model.toml` | Classifier grids, tree parameters, cross-validation and bootstrap sizes, random seeds, substitution conditions, host formulas, experimental comparisons and particle-swarm settings. Content limits and increments are in mol%. |

For a smaller synthetic run, retain both outcomes in each training fold, multiple Li families, enough papers in each class to draw Na-sized subsets from Li, and both divalent or trivalent and tetravalent feasible candidates. Keep the largest neighbor count below the smallest inner training size. The reference Li structures in the host comparison come from rows with complete host descriptors. A formula absent from the input is omitted. The Na host calculation requires anchors for the O3 structure.

## Electrochemistry

All paths in this section are relative to the input directory. Each powder was measured in two cells. Cell A is the cycling cell: one cycle each at 0.1C and 0.2C, then 30 cycles at 0.5C. Cell B is the rate cell: three cycles at each of 0.1, 0.2, 0.5, 1, 2, 3, 5, 7 and 10C, then one cycle at 0.1C. Samples are named by dopant and content in mol%, such as `Ti3`. `NFM424` is the undoped sample. Capacities are in mAh per gram of active material. Every file is CSV in UTF-8, and an empty field is a missing value.

| File | Columns and units |
|---|---|
| `electrochem/voltage_profiles.csv` | `sample, cell, c_rate, step, capacity_mAh_g, voltage_V`. One row per reading in measurement order. `cell` is `A` or `B`, `c_rate` is `0.1C`, `0.2C` or `0.5C`, `step` is `charge` or `discharge`. Voltage is in V versus Na⁺/Na. The last reading of a curve gives its capacity. A curve that was not recorded has no rows. Cell B is needed only for the samples listed under `first_curve_cell` in the settings. |
| `electrochem/cycling.csv` | `sample, cycle, charge_capacity_mAh_g, discharge_capacity_mAh_g, coulombic_efficiency_pct`. Cell A at 0.5C. Cycles 1 to 30 are required for every sample in the file. |
| `electrochem/rate_capability.csv` | `sample, cycle, c_rate, charge_capacity_mAh_g, discharge_capacity_mAh_g, coulombic_efficiency_pct`. Cell B, 28 cycles in the order given above. The protocol must be the same for all samples. An empty charge capacity is calculated from the discharge capacity and the efficiency. |
| `electrochem/cycling_summary.csv` | `sample, first_discharge_mAh_g, retention_pct`. Values from a laboratory summary for samples without a per-cycle export: discharge capacity of cycle 1 at 0.5C and capacity retention after 30 cycles in %. |
| `electrochem/cycling_graph.csv` | `sample, cycle, discharge_capacity_mAh_g`. The same samples, read from the graph in the laboratory summary. Used for Fig. S13b only. |

## X-ray diffraction

| File | Columns and units |
|---|---|
| `xrd/patterns.csv` | `sample, two_theta_deg, intensity_counts`. One pattern per sample from 10° to 80° in 2θ, Cu Kα radiation without removal of Kα2. Several readings at the same angle are averaged. |
| `xrd/assigned_phases.csv` | `dopant, phase`. Impurity phase assigned to the extra peaks of a dopant series, written as a plain formula such as `Na2GeO3`. Used as a label in Fig. S10a. |

All 25 samples named in `configs/experiment.toml` are required in `patterns.csv` and `rate_capability.csv`.
