# Notes on the methods

The Methods section of the paper describes the analysis. This page adds the choices that a reader needs to follow the code, including every rule that applies to single samples. The settings are in `configs/`.

## Literature extraction and descriptors

The first extraction targets NCM and NFM. The complementary Li extraction accepts a case-insensitive li at the start of a word or lithium anywhere in the title or abstract. Table S2 reports the word-start count, where the character immediately before li cannot be an English letter. Figure 2a counts papers with a response. Each batch contributes only requested IDs. Repeated answers use the first record in archive order. NFM stacking is assigned by paper and host formula, with a paper-level fallback only for an unambiguous stacking label.

The host screen checks the elements in a resolved formula. An unresolved variable formula can retain the family assigned during extraction. A representative formula is used only for conversion from mass units. A dopant amount is expressed in mol% per transition-metal site. Unreported amounts remain missing. For co-doping, cation properties use amount weights when all amounts are available and equal weights otherwise. The elemental sources are pymatgen for six-coordinate Shannon radii and Pauling electronegativity, and the CRC tables identified in the input files for bond energies and potentials.

The O3 host calculation interpolates lattice parameters and fractional oxygen coordinates over ternary reference compositions. Outside this domain the nearest reference supplies the parameters. Periodic oxygen planes determine the interlayer distance and slab thickness. Six oxygen neighbours determine the mean metal–oxygen distance. Charge balance constrains the mean oxidation state. Quantities independent of that solution remain available when charge balance fails. Table 1 uses the configured percentiles of observed doped rows for each alkali.

Any reported lack of improvement takes precedence across capacity, cycle life and rate capability. A positive outcome requires at least one improvement. Training requires a label and D01–D05. D06 uses the median of all observed doped rows of the selected alkalis before the training filter. Host descriptors use family medians. Figure S4 uses pooled imputation before selecting Li rows for the learning curve and separate imputation for each single-alkali classifier. The candidate sweeps report the unconstrained maximum of P over the common mol% grid.

Graph construction uses the stored relations and classifications. Candidate terms must be linked to a structural change or observation near a doping node. Only SAMPLE_PROPERTY terms enter the physical-quantity groups. Covalency expressions can contribute to D02. Each group is counted once per paper, and bootstrap resampling draws whole papers with replacement. The flow diagram counts row–element pairs and then one pair for every reported outcome. An element at a frequency tie is selected through the ordered display list in the configuration.

Reference analysis uses Crossref first and OpenAlex when the Crossref reference list is empty. Within a paper, repeated identifiers or normalized reference strings count once. The citation percentage uses the number of papers with at least one available reference list as its denominator.

## Model

### Training and validation

A reported lack of improvement on any judged axis gives a negative label. At least one reported improvement and no negative report gives a positive label. Undoped samples, rows with no judged axis and rows missing D01 to D05 are excluded from training. Before splitting, D06 is filled with the median across all doped rows for the training alkali or alkalis, including unlabelled rows. Missing host fields D08 to D15 and D18 use host-family medians. The input table retains the original missing values. These medians can include held-out records.

Each paper belongs to one fold. Group assignment is stratified by the presence of a negative row. Table S3 reports the mean and sample standard deviation of pooled out-of-fold ROC AUC across repeats. Inner validation chooses a parameter on each training fold. The fixed-input comparison and subsequent XGBoost models use the modal depth. Training uses balanced class weights or equivalent sample weights except for distance-weighted nearest neighbors.

Table S4 distinguishes within-alkali validation, training on one alkali and testing on the other, and holding out one Li host family. In the family analysis a paper reporting multiple families can contribute to both sides. The learning curves use Li rows after pooled imputation. The Na-matched Li subset matches the number of papers and the number containing a negative outcome. Confidence intervals resample whole papers and omit replicates with only one class. Figure S6 compares single-dopant test rows. The lookup estimate includes co-doped training rows containing the element. The frequency predictor counts all Li literature rows containing that element. The proportion intervals are Wilson intervals.

### Candidate search and interpretation

The search uses Li literature cations with complete dopant properties, excluding the four target host elements. Condition 1 requires an available site of the corresponding valence. Divalent dopants closer in relative radius to the Na layer are assigned there with vacancy compensation. Condition 2 compares the dopant radius to the mean radius of its assigned layer. Condition 3 excludes cobalt. Failed conditions give zero fitness. The unconstrained grid maximum remains available separately.

P is the mean positive-class score of the Li-trained models. Each model uses the same rows and a distinct random seed. Class balancing affects the interpretation of P as a probability of reported improvement. P* is the constrained particle-swarm maximum. Selection uses a strict threshold. A separate concentration grid supplies the first maximizing content for TreeSHAP. The concentration comparison uses the mean P across feasible candidates and identifies the low-score window from the midpoint between its minimum and the score at the upper search boundary. In Fig. 5b, each host retains the target's feasible ions. The host descriptors and D19 change before averaging the grid maxima by valence.

`model_scores.csv` contains the concentration in mol%, the Li ensemble score for each feasible element and two means of those scores. Figure 4b uses `mean_P` in alphabetical element order. Section 2.7 uses `mean_P_experiment` in descending order of the pooled reference model's constrained score (`pooled_reference` in `candidates.csv`). The order of addition can affect the last digits of a single-precision mean. The pooled fit determines only the order of this calculation.

The D13 boundary maximizes total tree gain over all splits at the same threshold in the reference Li model. Grouping compares the tabulated D13 directly to that split. The Fig. S8a comparison requires a stated NCM formula and uses two-sided Fisher tests. In Fig. S8b, grouped effects sum the terms listed in the CSV. Horizontal offsets in Fig. S6a and jitter in Figs. S8b and S9 separate overlapping points. The CSVs preserve the unshifted quantities separately.

## Electrochemistry and X-ray diffraction

### Sample-specific rules in the electrochemistry

These rules are set in `configs/experiment.toml` and apply only to the samples named there.

- **Reported 0.1C capacity of Ge3.** Figure 6b and Table S6 give the discharge capacity of the third 0.1C cycle of cell B for Ge3 and of the first cycle for all other samples. The charge capacity and the initial Coulombic efficiency of Ge3 are those of the first cycle. Capacity changes, the A–B differences and the capacity recovery use the first cycle for every sample.
- **First cycle of the undoped sample.** Figures S11a and S13a show the first charge and discharge of cell B for the undoped sample and of cell A for the doped samples. The 0.1C cycle of the undoped cell A was recorded and is part of the input, but it is left empty in Table S6 and does not enter the tolerance.
- **Ti3 in cell A.** There is no record of the 0.1C and 0.2C cycles or of the voltage curve at 0.5C. The corresponding fields are empty, Ti3 has no curve in Fig. S11a, and it has no A–B pair. Its 30 cycles at 0.5C are complete.
- **Cycling of Mg3, Mg5 and Mg7.** No per-cycle export exists. The retention is the value given in a laboratory summary. The capacity at cycle 30 is the product of this retention and the end of the 0.5C discharge curve. The points in Fig. S13b were read from the graph in the same summary and can differ slightly from these values. The columns `cycling_source` and `source` identify the origin.

### Capacity metrics and tolerance

The capacity at each rate is that of the first of three cycles. Capacity retention is the discharge capacity of cycle 30 over that of cycle 1 at 0.5C in cell A. Capacity recovery is the final 0.1C discharge over the first 0.1C discharge in cell B. The program stops if cycle 1 at 0.5C does not match the end of the 0.5C curve of the same sample, which guards against exchanged files.

The empirical tolerance is 1.96 times the sample standard deviation of the difference between cells A and B in the first 0.1C discharge. Each powder contributes one pair, so this is a measure of cell-to-cell scatter over all powders and not a confidence interval for a single powder. `note_S2_tolerance.csv` compares three choices: the pairs in use, the same without Hf7, which has the largest difference, and all recorded pairs including the undoped sample. `note_S2_capacity_change.csv` lists every pair and whether it is used.

Figure S12b compares the divalent controls with two estimates for a Ni-site dopant that stores no charge. In the first, every replaced Ni removes the charge of two electrons. In the second, the capacity is proportional to the Ni content. Both include the change in molar mass, for which Mg is used.

### Selection of samples in Fig. 6

Figure 6c shows the content with the highest 10C capacity of each selected dopant, provided that it exceeds the undoped sample. Figure 6d shows Ti3 and, for each other dopant, the content with the highest retention, provided that it exceeds the undoped sample. Shaded cells in Fig. 6b are above the undoped sample at full precision, and bold numbers are the highest among the doped samples.

### X-ray diffraction

**XRD criterion.** A sample meets the criterion if its pattern shows no reflections beyond those of the O3 phase and of the residual NiO in the undoped powder. The classification is by inspection of the patterns. No numerical threshold was applied. It is an input: `extra_reflections_identified` in `configs/experiment.toml` lists the samples with extra reflections, which are Hf, Zr and Ge at all contents and Sn7. Table S5 and the squares in Figs. 6, S10 and S12 show this classification. Meeting the criterion is not direct evidence of site occupancy.

**Numerical screen.** A separate screen tests the patterns at eight fixed positions, which were chosen from peaks seen in these patterns. A Gaussian on a linear background is fitted at each position. The noise is the robust standard deviation of the residuals beside the peak. A position is flagged if the height is at least four times the noise in the doped sample and the undoped pattern stays below three times the noise. Two positions, 32.32° and 32.5°, are close enough to describe the same peak.

**Difference between the two.** The screen flags all samples in the list. It also flags weak features in Mg5 and Mg7 near 31.65° and in Zn5 and Zn7 near 32.3°. These four samples are classified as meeting the criterion, and no phase is assigned to the features. If the screen were used as the criterion, these four samples would not meet it. `note_S1_extra_peaks.csv` gives position, width, height, height over noise, the flag (`flagged_by_screen`) and the classification (`xrd_criterion_met`) for all samples and positions. The triangles in the drawings mark flagged positions in the samples classified as having extra reflections only.

**Area ratios.** Extra peaks and O3 (003) are integrated above a straight line through the ends of the window. The ratio of the undoped sample is subtracted. The intercept is the content at which a line through the three contents reaches zero. It is an apparent value from three points and not a solubility limit. Two further analyses use a wider (003) window and the fitted (003) area. Sn has an extra peak at one content only, so no intercept is given.

**Lattice parameters.** Ten O3 reflections are fitted separately with a split pseudo-Voigt doublet and a linear background. NiO (111) and the shoulders beside (003) and (006) are fitted together with the reflection that they overlap. Reflections that are weak or whose fit reaches a bound are left out. The lattice parameters follow from weighted least squares of the positions, with 0.01° added in quadrature to the fitted errors. No zero-shift correction is applied in the reference analysis. The error of `a` is the standard error of this fit and does not include sample-to-sample variation.

**Robustness of the trends.** The slope of `a` with content is repeated for 45 treatments per dopant: three profiles, three sets of reflections and five treatments of the zero shift (none, three based on NiO, and a refined constant shift). `note_S1_lattice_slopes.csv` gives the smallest and largest slope. A trend whose sign differs between these limits depends on the treatment.
