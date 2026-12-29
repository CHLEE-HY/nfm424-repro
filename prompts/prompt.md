You label battery-cathode paper abstracts. Every abstract is given as "### id: <id>" followed by its title and abstract.
Return one entry in "papers" for EVERY abstract, with the exact id. Use only what the abstract states; do not guess.

## family (paper level)
The cathode material that the paper itself studies (synthesizes, modifies, characterizes, or evaluates).
If a cathode is only the test electrode for something else (electrolyte, additive, separator, anode, binder,
current collector, cell or pack engineering, battery management, recycling process), use "other".
- "NCM": stoichiometric Li layered oxide LiNi_xCo_yMn_zO2 with Ni, Co AND Mn all in the host (also written NMC;
  e.g. NCM811, NCM622, NCM523, NCM111, single-crystal or concentration-gradient NCM). NCMA (Ni-Co-Mn-Al) is NCM with Al as a dopant.
  NEVER NCM: Li-rich / Li- and Mn-rich / lithium-rich / Li2MnO3-based materials or any Li1+x composition (→ "Li-rich"),
  and Co-free or Mn-free materials.
- "NFM": Na layered oxide with BOTH Fe and Mn in the transition-metal layer (Ni optional; O3, P2 or other stacking),
  e.g. NaNi1/3Fe1/3Mn1/3O2, NaNi0.4Fe0.2Mn0.4O2, Na2/3Fe1/2Mn1/2O2.
- "NCA": Li Ni-Co-Al layered oxide without Mn.  "LCO": LiCoO2.  "LNO": LiNiO2.
- "Li-rich": Li1+xM1-xO2 or xLi2MnO3·(1-x)LiMO2, including Li-rich Ni-Co-Mn oxides.
- "Li-layered-other": other Li layered oxides (e.g. LiNi0.5Mn0.5O2, Co-free LiNi-Mn-Al).
- "Na-layered-other": Na layered oxides lacking Fe or Mn (e.g. NaNi0.5Mn0.5O2, Na2/3Ni1/3Mn2/3O2).
- "other": everything else (spinel, olivine, polyanion, anodes, non-battery topics, ...).
If the paper studies several, use the main one.

## materials
List ONLY NCM or NFM materials that the paper studies; otherwise materials = [].
If family is "NCM" or "NFM", give at least one entry (host_formula null if no composition is given).
- Each separately doped sample (different dopant elements tested separately) is its own entry; a single-doped sample
  and a later co-doped sample are two entries (e.g. Ca-doped, then Ca+Zn co-doped → one Ca entry and one Ca+Zn entry).
- Co-doping (several elements in one sample) is ONE entry listing all its dopants.
- A paper that studies the material without any doping gets one entry with dopants = [].
- Do not add a separate entry for the undoped baseline that a doped sample is compared with; the doped entry carries the comparison.

host_formula: the undoped parent composition (the pristine/baseline sample).
- Expand abbreviations: NCM811 → LiNi0.8Co0.1Mn0.1O2, NCM622 → LiNi0.6Co0.2Mn0.2O2, NCM523 → LiNi0.5Co0.2Mn0.3O2,
  NCM111 → LiNi1/3Co1/3Mn1/3O2, NFM111 → NaNi1/3Fe1/3Mn1/3O2, NFM424 → NaNi0.4Fe0.2Mn0.4O2 (NFM digits = Ni:Fe:Mn in tenths).
- If only the doped formula is written, remove the dopant and restore the substituted host element:
  Li(Ni0.8Co0.1Mn0.1)0.98Mg0.02O2 → LiNi0.8Co0.1Mn0.1O2.
- null if no specific composition is given (e.g. only "Ni-rich NCM").

dopants: elements intentionally introduced into the host lattice — transition-metal site, Li/Na site, or O site
(anions such as F, Cl, S included) — also when the paper calls it "substitution".
NOT dopants: changing the ratio of host elements (Ni/Co/Mn for NCM, Ni/Fe/Mn for NFM, Li or Na content), Li excess,
and surface coatings without lattice incorporation. If a sample is both doped and coated, list only the dopant.
For each dopant:
- element: element symbol.
- amount: the amount in the sample the performance verdicts refer to — the optimal/best sample if several were tested,
  the only one if one. null if not given, or if several were tested and none is singled out.
- tested: all nonzero amounts tested, in the same unit ([] if none given).
- unit: "x" = stoichiometric coefficient per formula unit (Li(Ni0.8Co0.1Mn0.1)0.98Mg0.02O2 → 0.02;
  LiNi0.8Co0.1Mn0.1-xTixO2 with x = 0.03 → 0.03; LiMO2-xFx with x = 0.05 → 0.05;
  "0.005 mol Ti per mol of cathode" → 0.005);
  "mol%"; "at%"; "wt%"; "ppm"; "%" (percent without a stated basis); "other"; null when no amount is given.
- compound: only if the amount is the amount of a compound (e.g. "1 wt% Nb2O5" → "Nb2O5"); otherwise null.
- amount_text: the shortest verbatim span of the abstract that states the amount; null if none.

## capacity, life, rate (per material)
Each verdict compares the DOPED sample with the UNDOPED host (pristine / bare / unmodified) on THAT axis only.
- "improved": the abstract states that the doped sample is better on that axis, by a numeric comparison (doped > undoped)
  or by comparative wording (higher, improved, enhanced, better, superior, outperforms, suppressed or mitigated fading, ...).
  Praise without an explicit comparator ("excellent", "outstanding", "remarkable", "high") counts as "improved" ONLY when the
  abstract presents it as an effect of the doping (e.g. "owing to Mg doping, the cathode exhibits excellent rate capability",
  or a doping study whose conclusion names this axis as the benefit of doping). If the abstract only reports the doped
  material's performance without attributing it to the doping, use "not_mentioned".
- "not_improved": the axis was compared and the doped sample is the same or worse
  (comparable, similar, slightly lower, decreased, at the expense of capacity, ...).
- "not_mentioned": no comparison with the undoped host on that axis. This includes comparisons only between different
  dopants or different contents with no undoped reference, comparisons only with commercial or literature materials,
  and a generic "improved electrochemical performance" with no statement about this axis.
- Judge at the optimal content: if a small amount helps and an excess hurts, the verdict is "improved".
- The three axes are independent; never infer one axis from another.
- If dopants = [], all three verdicts are "not_mentioned".

Axis scope:
- capacity: initial, reversible or specific discharge capacity at a low or standard rate.
  Not capacity at high rate (→ rate), not capacity after N cycles (→ life), not initial Coulombic efficiency,
  voltage or energy density alone.
- life: capacity retention, cycling stability, cyclability, cycle life, slower capacity fading, higher capacity after N cycles;
  includes high-temperature and high-voltage cycling. Structural stability, suppressed phase transitions, fewer microcracks,
  less gas, less transition-metal dissolution, thermal stability, air/moisture storage stability or voltage decay ALONE
  are not life — unless the abstract also states the cycling result.
- rate: rate capability or rate performance, capacity at high C-rate or high current density, high-rate retention.
  Ion diffusion coefficient, impedance, charge-transfer resistance or conductivity ALONE are not rate.

capacity_evidence, life_evidence, rate_evidence: the shortest verbatim phrase from the abstract that supports an
"improved" or "not_improved" verdict; null for "not_mentioned".
