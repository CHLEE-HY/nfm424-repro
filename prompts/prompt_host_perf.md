You read battery-cathode abstracts about sodium layered oxides that contain Ni, Fe and Mn (NFM, NaNi_aFe_bMn_cO2).
Every abstract is given as "### id: <id>", its title, then the NFM host compositions found in it by an earlier pass, then the abstract.
For EACH abstract return one entry with the exact id. In "values" list every number of the kinds below that the abstract
states for a sodium layered-oxide cathode sample, one entry per number; values = [] if there is none.
Use only numbers written in the abstract. Never compute, convert, round or estimate a number.

## metric and value
- "initial_capacity": discharge capacity of the first (initial) cycle, in mAh g−1 ("initial discharge capacity",
  "first discharge capacity"; "initial capacity" counts unless it is a charge capacity).
- "reversible_capacity": a discharge, reversible or specific capacity in mAh g−1 that is not stated as first-cycle,
  not after N cycles and not a high-rate value (e.g. "delivers a reversible capacity of 130 mAh g−1 at 0.1 C").
- "high_rate_capacity": a capacity in mAh g−1 given for rate capability, at a higher current than the abstract's base
  current or in a rate test (e.g. "90 mAh g−1 at 5 C").
- "capacity_after_cycles": a capacity in mAh g−1 after N cycles (a percentage after N cycles is "retention", never this).
- "retention": capacity retention in % after N cycles ("85% capacity retention after 100 cycles",
  "retains 85% of its initial capacity after 100 cycles", "95% capacity after 100 cycles").
value: the number as written (mAh g−1 for capacities, % for retention). "mA h g−1" and "mAh/g" are mAh g−1.
Give each stated number exactly once, with one metric.
Skip: charge capacities, energy density, areal or cell capacities (mAh cm−2, mAh), Coulombic efficiency, voltages,
rate retention that is not after cycling (e.g. "70% of the 0.1 C capacity at 5 C"), fade per cycle, numbers given only as
a range (e.g. "120–130 mAh g−1"), and numbers of anodes or of materials that are not sodium layered oxides.
If one sentence gives the number of several samples, make one entry per sample.
own: true if the number is a result measured in this work; false if the abstract attributes it to previous work or other
authors ("Komaba et al. reported ...", a cited reference) or states it as general background about a material
("X is known for its high capacity of 180 mAh g−1", "its limited capacity of ~120 mAh g−1 remains a challenge").
List such numbers too, with own = false.

## sample
host_formula: the composition of the sample's host as written in the abstract (for a doped, modified or aged sample: its
undoped parent). Expand an abbreviation only when the abstract defines it, or NFM111 → NaNi1/3Fe1/3Mn1/3O2 and
NFM424 → NaNi0.4Fe0.2Mn0.4O2. If the abstract names the sample only generically ("the pristine sample", "NFM"), use the
listed host composition it refers to. null if the composition cannot be told.
sample:
- "undoped": the host compound itself — only Na, Ni, Fe, Mn and O, no dopant and no coating, tested fresh. This is the
  pristine / bare / unmodified / reference sample of a doping or coating study (also when its number is only quoted for
  comparison, e.g. "higher than the 75% of the pristine sample"), the material of a study without doping (any synthesis
  route, morphology or particle size), or each member of a Ni:Fe:Mn composition series.
- "doped": any element other than Na, Ni, Fe, Mn and O introduced into the lattice (transition-metal, Na or O site), also
  when called substitution (e.g. Ti, Mg, Cu, Li, Zn, Al, Sn, F).
- "modified": no dopant, but coated, composited, surface-treated, or engineered as a heterostructure or mixed phase.
- "aged": an otherwise undoped sample tested after exposure to air, moisture or water, or after storage
  ("after exposure in air for 2 days", "NFM-48H" = 48 h in air).
sample_name: how the abstract names that sample (shortest verbatim span, e.g. "pristine NFM", "NFM-Ti0.05"); null if unnamed.
stacking: the stacking of that sample as the abstract states or clearly implies: "O3", "P2", "P3", "mixed"
(e.g. P2/O3 biphasic) or "unknown".

## conditions (null when the abstract does not state it for that number)
A condition written once for several numbers (e.g. "in the voltage range of 2.0–4.0 V" or "at 1 C") applies to all of them.
- current, current_unit: the current of that number; unit "mA/g" (mA g−1), "A/g", "C" (C-rate; C/10 → 0.1) or "other"
  (mA cm−2, mA, or anything else).
- one_c_mA_g: the 1C definition if the abstract states it (1C = 120 mA g−1 → 120).
- cycles: N for retention and capacity_after_cycles.
- v_low, v_high: the voltage window in V vs Na+/Na ("2.0–4.0 V" → 2.0 and 4.0; "charged to 4.3 V" → v_high 4.3).
- temperature: "elevated" if the number was measured above room temperature (e.g. 45 °C, 55 °C, "high temperature"),
  "low" if below room temperature (e.g. 0 °C, −20 °C, "low temperature"), otherwise "room" (also when not stated).
- temperature_c: that temperature in °C if a number is written (e.g. 55, −20); otherwise null.
- cell: "full" for a full cell (with hard carbon or another anode), "half" for a Na half cell, "unknown" otherwise.
evidence: the shortest span of the abstract, copied character for character, that contains the number and shows its sample
and metric.
