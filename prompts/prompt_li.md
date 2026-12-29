You label battery-cathode paper abstracts. Every abstract is given as "### id: <id>" followed by its title and abstract.
Return one entry in "papers" for EVERY abstract, with the exact id. Use only what the abstract states; do not guess.

## materials
List every LITHIUM cathode (positive-electrode) active material that the paper itself studies (synthesizes, modifies,
characterizes, or evaluates) — EXCEPT NCM, which is labeled separately. NCM = stoichiometric layered LiNi_xCo_yMn_zO2 with
Ni, Co AND Mn all in the host (also NMC, NCMA); never list it.
Do not list:
- a cathode used only as the test electrode for something else (electrolyte, additive, separator, anode, binder,
  current collector, cell or pack engineering, battery management, recycling process);
- anodes (graphite, Si, Li4Ti5O12, ...), solid or liquid electrolytes (LLZO, LATP, ...), lithium metal;
- sodium, potassium or other non-lithium cathodes.
If there is none, materials = [].
- Each separately doped sample (different dopant elements tested separately) is its own entry; a single-doped sample
  and a later co-doped sample are two entries.
- Co-doping (several elements in one sample) is ONE entry listing all its dopants.
- A paper that studies the material without any doping gets one entry with dopants = [].
- Do not add a separate entry for the undoped baseline that a doped sample is compared with; the doped entry carries the comparison.

family:
- "NCA": layered LiNi-Co-Al oxide without Mn.
- "LCO": LiCoO2 (including high-voltage LCO).
- "LNO": LiNiO2.
- "NM": Co-free layered Li-Ni-Mn oxides, e.g. LiNi0.5Mn0.5O2, LiNi0.9Mn0.1O2; NMA (Ni-Mn-Al) is NM with Al as a dopant.
- "LMR": Li-rich (Li- and Mn-rich) layered oxides, Li1+xM1-xO2 or xLi2MnO3·(1-x)LiMO2, including Li-rich Ni-Co-Mn.
- "LMO": spinel LiMn2O4.
- "LNMO": high-voltage spinel LiNi0.5Mn1.5O4.
- "LFP": olivine LiFePO4.
- "LMFP": olivine LiMn_xFe_1-xPO4.
- "LMP": olivine LiMnPO4.
- "LCP": olivine LiCoPO4.
- "LVP": NASICON Li3V2(PO4)3.
- "DRX": cation-disordered rocksalt (e.g. Li1.2Mn0.4Ti0.4O2).
- "other": any other lithium cathode (e.g. LiVPO4F, Li2FeSiO4, LiNiPO4, orthorhombic LiMnO2, Li2MnO3 alone, LiV3O8).

structure: the host's crystal structure as stated in the abstract; if not stated, the standard structure of the family.
- "layered O3": R-3m layered (default for NCA, LCO, LNO, NM).
- "layered Li-rich": Li2MnO3-type / C2/m + R-3m layered (default for LMR).
- "spinel": default for LMO, LNMO.
- "olivine": default for LFP, LMFP, LMP, LCP.
- "NASICON": default for LVP.
- "disordered rocksalt": default for DRX.
- "other": any other structure.
- "unknown": family "other" and the structure is not stated.

host_formula: the undoped parent composition (the pristine/baseline sample).
- Expand names that fix the composition: LCO → LiCoO2, LNO → LiNiO2, LMO → LiMn2O4, LNMO → LiNi0.5Mn1.5O4,
  LFP → LiFePO4, LMP → LiMnPO4, LCP → LiCoPO4, LVP → Li3V2(PO4)3. Do not expand "NCA", "LMR", "LMFP" or "DRX"
  without a stated ratio.
- If only the doped formula is written, remove the dopant and restore the substituted host element:
  LiCo0.98Mg0.02O2 → LiCoO2; LiFe0.97V0.03PO4 → LiFePO4.
- null if no specific composition is given.

dopants: elements intentionally introduced into the host lattice — any cation site (transition-metal, Li, P/Si site)
or anion site (F, Cl, S, N, ...) — also when the paper calls it "substitution".
NOT dopants: changing the ratio of host elements (e.g. Ni/Co/Al in NCA, Mn/Fe in LMFP, Ni/Mn in LNMO, Li content),
Li excess, carbon coating, conductive additives, and surface coatings without lattice incorporation.
If a sample is both doped and coated, list only the dopant.
For each dopant:
- element: element symbol.
- amount: the amount in the sample the performance verdicts refer to — the optimal/best sample if several were tested,
  the only one if one. null if not given, or if several were tested and none is singled out.
- tested: all nonzero amounts tested, in the same unit ([] if none given).
- unit: "x" = stoichiometric coefficient per formula unit as written (LiCo0.98Mg0.02O2 → 0.02; LiMn2-xAlxO4 with
  x = 0.1 → 0.1; LiFe1-xVxPO4 with x = 0.03 → 0.03; "0.005 mol Ti per mol of cathode" → 0.005);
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
