"""Write a small synthetic input folder with the layout of docs/data_format.md.

Every number is made up: literature records follow an arbitrary rule plus random noise, element
properties and capacities are simple functions, and the diffraction patterns are calculated from
the lattice parameters below. The results of the demo therefore have no scientific meaning.

Usage: python make_demo_data.py --out DIR
"""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd
from pymatgen.core import Element

from nfm424 import layout
from nfm424.experiment.constants import CU_K_ALPHA_1, NIO_LATTICE_PARAMETER
from nfm424.experiment.reflections import (
    DOUBLET,
    NIO_REFLECTIONS,
    O3_REFLECTIONS,
    k_alpha_2_position,
    pseudo_voigt,
)
from nfm424.experiment.samples import SampleSet, load_settings
from nfm424.io import load_config, write_json, write_table
from nfm424.literature.descriptors import host_sites

CONFIGS = Path(__file__).resolve().parents[2] / "configs"
SEED = 1

# Literature: number of papers, first and last year, and the usual valence of the dopants.
PAPERS = {"Li": 260, "Na": 40}
YEARS = (2010, 2024)
BATCH = 20  # papers per response record
VALENCE = {
    "Mg": 2, "Ca": 2, "Cu": 2, "Zn": 2, "Al": 3, "Cr": 3, "Y": 3, "Co": 3,
    "Ti": 4, "Zr": 4, "Hf": 4, "Sn": 4, "Ge": 4, "Nb": 5, "W": 6,
}  # fmt: skip
HOST_VALENCE = {"Li": 1, "Na": 1, "Ni": 2, "Fe": 3, "Mn": 4}
FAMILY = {"LiCoO2": "LCO", "LiNiO2": "LNO", "NCA": "NCA", "NM55": "NM"}  # others are NCM
ANCHORS = {  # reference structures that span the ternary compositions
    "Li": ("LiCoO2", "LiNiO2", "LiNi0.5Mn0.5O2", "LiNi0.8Co0.1Mn0.1O2"),
    "Na": ("NaFeO2", "NaNiO2", "NaNi0.5Mn0.5O2", "NaNi0.4Fe0.2Mn0.4O2"),
}
# Terms of the knowledge graphs. The last one is not a descriptor of the model.
FACTORS = ("ionic radius", "electronegativity", "interlayer spacing", "magnetic moment")
REFERENCES = 30  # works that the Na papers can cite

# Experiment: lattice parameters in angstrom, peak heights in counts, capacities in mAh/g.
A_AXIS, C_AXIS = 2.97, 16.1
A_SLOPE = 0.0005  # angstrom per mol%
O3_HEIGHTS = {
    "003": 5000, "006": 600, "101": 600, "012": 1200, "104": 4500,
    "015": 400, "107": 700, "018": 900, "110": 800, "113": 400,
}  # fmt: skip
NIO_HEIGHTS = {"NiO111": 200, "NiO200": 700}
EXTRA_PEAK = ("Ge", 24.4, "Na2GeO3")  # dopant, position in degrees, name of the phase
BACKGROUND, NOISE, HALF_WIDTH = 200, 4, 0.1
RATES = ("0.1C", "0.2C", "0.5C", "1C", "2C", "3C", "5C", "7C", "10C")
CAPACITY = 100.0
FADE_PER_CYCLE = 0.01  # share of the first capacity lost per cycle by the undoped sample
SLOWER_FADE = 0.03  # relative reduction of the fade per mol% of dopant


def _properties(folder: Path) -> None:
    """Element tables and reference structures."""
    valence = VALENCE | HOST_VALENCE
    write_table(
        pd.DataFrame({"element": valence.keys(), "oxidation_state": valence.values(), "spin": ""}),
        folder / "oxidation_states.csv",
    )
    energy = [300 + 60 * charge + 5 * (Element(e).Z % 10) for e, charge in valence.items()]
    write_table(
        pd.DataFrame({"element": valence.keys(), "D298_kJmol": energy}),
        folder / "mo_bond_energy.csv",
    )
    write_table(
        pd.DataFrame({"element": ["Li", "Na"], "standard_potential_V_vs_SHE": [-3.0, -2.5]}),
        folder / "alkali.csv",
    )
    defaults = {"NCM": "LiNi0.8Co0.1Mn0.1O2", "NFM": "NaNi0.4Fe0.2Mn0.4O2"}
    write_table(
        pd.DataFrame(defaults.items(), columns=["family", "formula"]), folder / "mass_defaults.csv"
    )
    rows = []
    for alkali, formulas in ANCHORS.items():
        for formula in formulas:
            _, metals, _ = host_sites(formula, alkali)
            row = {"family": f"{alkali}-O3", "formula": formula, "alkali_content": 1.0}
            row |= {e: metals.get(e, 0.0) for e in ("Ni", "Co", "Mn", "Fe")}
            row["a"] = 2.9 - 0.1 * row["Co"] + 0.1 * row["Fe"]
            row["c"] = (14.0 if alkali == "Li" else 16.0) + 0.3 * row["Mn"]
            row["O_z"] = 0.26 + 0.005 * row["Mn"]
            rows.append(row)
    write_table(pd.DataFrame(rows), folder / "anchors.csv")


def _material(rng: np.random.Generator, family: str, formula: str) -> dict:
    """One extracted sample; 4+ and higher dopants at low content do better by construction."""
    material = {"family": family, "structure": "layered O3", "host_formula": formula}
    if rng.random() < 0.15:
        return material | {"dopants": []}
    dopants = rng.choice(list(VALENCE), size=1 + (rng.random() < 0.15), replace=False)
    amounts = rng.integers(1, 9, size=len(dopants))
    material["dopants"] = [
        {"element": str(e), "amount": int(a), "unit": "mol%"}
        for e, a in zip(dopants, amounts, strict=True)
    ]
    favoured = VALENCE[str(dopants[0])] >= 4 and amounts[0] <= 5
    for outcome in layout.OUTCOME_COLUMNS:
        if rng.random() < 0.7:
            improved = rng.random() < (0.95 if favoured else 0.75)
            material[outcome] = layout.IMPROVED if improved else layout.NOT_IMPROVED
    return material


def _papers(rng: np.random.Generator) -> list[dict]:
    """Synthetic papers with their extracted samples."""
    hosts = {"Li": [], "Na": []}
    for name, formula in load_config(CONFIGS / "model.toml")["hosts"].items():
        alkali = formula[:2]
        hosts[alkali].append((FAMILY.get(name, "NCM" if alkali == "Li" else "NFM"), formula))
    papers = []
    for alkali, count in PAPERS.items():
        for number in range(count):
            choice = rng.choice(len(hosts[alkali]), size=rng.integers(1, 3), replace=False)
            papers.append(
                {
                    "id": f"demo-{alkali}-{number:03d}",
                    "alkali": alkali,
                    "year": int(rng.integers(YEARS[0], YEARS[1] + 1)),
                    "materials": [_material(rng, *hosts[alkali][i]) for i in choice],
                }
            )
    return papers


def _write_lines(records: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as stream:
        stream.writelines(json.dumps(record) + "\n" for record in records)


def _responses(papers: list[dict], folder: Path, model: str) -> None:
    """Responses of the three extraction stages in batches of papers."""
    in_first = {"NCM", "NFM"}  # the second stage covers the other Li families
    selections = {
        "pass1": lambda m: m["family"] in in_first,
        "pass2_li": lambda m: m["family"] not in in_first,
    }
    for stage, selected in selections.items():
        source = papers if stage == "pass1" else [p for p in papers if p["alkali"] == "Li"]
        answers = [
            {"id": p["id"], "materials": [m for m in p["materials"] if selected(m)]} for p in source
        ]
        _write_batches(answers, folder / f"{stage}.jsonl.gz", model)
    stacking = [
        {
            "id": p["id"],
            "materials": [
                {"host_formula": m["host_formula"], "stacking": "O3"} for m in p["materials"]
            ],
        }
        for p in papers
        if p["alkali"] == "Na"
    ]
    _write_batches(stacking, folder / "stacking.jsonl.gz", model)


def _write_batches(answers: list[dict], path: Path, model: str) -> None:
    batches = [answers[i : i + BATCH] for i in range(0, len(answers), BATCH)]
    _write_lines(
        [{"model": model, "ids": [a["id"] for a in b], "papers": b} for b in batches], path
    )


def _graphs(papers: list[dict], folder: Path) -> None:
    """Relations of the form dopant -> factor -> effect for every paper with a doped sample."""
    records, examples = [], []
    for number, paper in enumerate(papers):
        elements = [d["element"] for m in paper["materials"] for d in m["dopants"]]
        if not elements:
            continue
        # The first factors occur more often than the later ones.
        factor = FACTORS[int(np.sqrt(number % len(FACTORS) ** 2))]
        dopant, effect = f"{elements[0]} doping", "ion diffusion"
        relations = [[dopant, "changes", factor], [factor, "affects", effect]]
        records.append({"id": paper["id"], "relations": relations})
        if not examples:
            examples.append(
                {
                    "id": paper["id"],
                    "alkali": paper["alkali"],
                    "dopant": elements[0],
                    "q": factor,
                    "dop_node": dopant,
                    "p1": "changes",
                    "dop_is_subject": True,
                    "node": factor,
                    "triple2": " | ".join(relations[1]),
                    "effect": effect,
                }
            )
    _write_lines(records, folder / "papers.jsonl.gz")
    write_table(pd.DataFrame(examples), folder / "examples.csv")
    write_json({f: {"cls": "PROPERTY"} for f in FACTORS}, folder / "term_labels.json")
    write_json(dict.fromkeys(FACTORS, "SAMPLE_PROPERTY"), folder / "property_labels.json")


def _citations(papers: list[dict], folder: Path, rng: np.random.Generator) -> None:
    """Write reference lists of the Na papers; every fifth paper has none."""
    keys = [f"demo/ref-{i:02d}" for i in range(REFERENCES)]
    sodium = [p for p in papers if p["alkali"] == "Na"]
    lists = {
        f"demo/{p['id']}": {
            "reference": [{"DOI": str(k)} for k in rng.choice(keys, size=5, replace=False)]
        }
        for i, p in enumerate(sodium)
        if i % 5
    }
    write_json(lists, folder / "crossref.json")
    for name in ("doped_works", "cited_works"):
        write_json([], folder / f"{name}.json")
    for name in ("merged_ids", "additional_works", "additional_crossref", "titles_by_doi"):
        write_json({}, folder / f"{name}.json")
    write_json({"doi": {}, "oa": {}}, folder / "additional_titles.json")
    category = ["LL" if i % 4 == 0 else "UN" for i in range(REFERENCES)]
    labels = {"key": [f"doi:{k}" for k in keys], "cat": category, "dopants": "", "conf": 1}
    write_table(pd.DataFrame(labels), folder / "labels.csv")


def write_literature(folder: Path) -> None:
    """Write the complete literature input."""
    rng = np.random.default_rng(SEED)
    papers = _papers(rng)
    index = pd.DataFrame(
        {
            "id": [p["id"] for p in papers],
            "doi": [f"demo/{p['id']}" for p in papers],
            "openalex_id": "",
            "title": [f"Synthetic {p['alkali']} record" for p in papers],
            "year": [p["year"] for p in papers],
            "source": "demo",
            "abstract": "Synthetic text.",
        }
    )
    folder.mkdir(parents=True, exist_ok=True)
    write_table(index, folder / "abstracts.csv.gz")
    index[["id", "doi", "title", "year"]].to_parquet(folder / "corpus.parquet")
    model = load_config(CONFIGS / "literature.toml")["extraction"]["model"]
    _properties(folder / "properties")
    _responses(papers, folder / "responses", model)
    _graphs(papers, folder / "graphs")
    _citations(papers, folder / "citations", rng)


def _capacity(samples: SampleSet, sample: str) -> float:
    """Low-rate capacity; falls with content and rises with the position in the series."""
    dopant, content = samples.split(sample)
    return CAPACITY + (2 + samples.dopants.index(dopant) - content if dopant else 0)


def _remaining(samples: SampleSet, sample: str, cycle: np.ndarray | int) -> np.ndarray | float:
    """Share of the first capacity that is left at a cycle."""
    _, content = samples.split(sample)
    return 1 - FADE_PER_CYCLE * (1 - SLOWER_FADE * content) * (cycle - 1)


def write_electrochemistry(folder: Path, samples: SampleSet, settings: dict) -> None:
    """Write charge-discharge curves, cycling and rate tests of all samples."""
    rng = np.random.default_rng(SEED)
    from_summary = settings["cycling_from_summary"]["samples"]
    last = settings["retention_cycles"]
    curve_cells = {s: "A" for s in samples.names} | settings["first_curve_cell"]
    profiles, cycling, rate = [], [], []
    for sample in samples.names:
        capacity = _capacity(samples, sample)
        ends = {("A", step): capacity * (1 - 0.05 * i) for i, step in enumerate(RATES[:3])}
        ends["A", RATES[0]] += rng.normal(0, 1)  # difference between the two cells
        ends[curve_cells[sample], RATES[0]] = ends.get((curve_cells[sample], RATES[0]), capacity)
        for (cell, step), end in ends.items():
            for direction, limits, excess in (
                ("charge", (2.5, 4.2), 1.2),
                ("discharge", (4.2, 2.0), 1.0),
            ):
                share = np.linspace(0, 1, 50)
                curve = {"sample": sample, "cell": cell, "c_rate": step, "step": direction}
                curve["capacity_mAh_g"] = end * excess * share
                curve["voltage_V"] = limits[0] + (limits[1] - limits[0]) * share**2
                profiles.append(pd.DataFrame(curve))
        cycles = np.arange(1, last + 1)
        discharge = ends["A", "0.5C"] * _remaining(samples, sample, cycles)
        cycling.append(_cycles(sample, cycles, discharge))
        steps = [*np.repeat(RATES, settings["cycles_per_rate"]), RATES[0]]
        discharge = capacity * np.array([1 - 0.08 * RATES.index(s) for s in steps])
        discharge[-1] *= 0.97
        rate.append(_cycles(sample, np.arange(1, len(steps) + 1), discharge, steps))
    cycling = pd.concat(cycling)
    printed = cycling["sample"].isin(from_summary)
    graph = cycling.loc[printed, ["sample", "cycle", "discharge_capacity_mAh_g"]]
    first = graph[graph["cycle"] == 1].drop(columns="cycle")
    summary = first.rename(columns={"discharge_capacity_mAh_g": "first_discharge_mAh_g"})
    write_table(pd.concat(profiles), folder / "voltage_profiles.csv")
    write_table(cycling[~printed], folder / "cycling.csv")
    write_table(pd.concat(rate), folder / "rate_capability.csv")
    summary["retention_pct"] = [100 * _remaining(samples, s, last) for s in summary["sample"]]
    write_table(summary, folder / "cycling_summary.csv")
    write_table(graph, folder / "cycling_graph.csv")


def _cycles(
    sample: str, cycle: np.ndarray, discharge: np.ndarray, steps: list[str] | None = None
) -> pd.DataFrame:
    """Rows of a cycling or rate file with a Coulombic efficiency of 80 % or 99 %."""
    efficiency = 80.0 if steps else 99.0
    frame = pd.DataFrame({"sample": sample, "cycle": cycle})
    if steps:
        frame["c_rate"] = steps
    frame["charge_capacity_mAh_g"] = 100 * discharge / efficiency
    frame["discharge_capacity_mAh_g"] = discharge
    frame["coulombic_efficiency_pct"] = efficiency
    return frame


def bragg_angle(inverse_spacing: float) -> float:
    """Diffraction angle 2-theta in degrees for 1/d in reciprocal angstrom."""
    return 2 * np.degrees(np.arcsin(CU_K_ALPHA_1 * inverse_spacing / 2))


def _peak(angle: np.ndarray, position: float, height: float) -> np.ndarray:
    """K-alpha doublet with equal sides."""
    shape = (HALF_WIDTH, HALF_WIDTH, 0.5)
    partner = pseudo_voigt(angle, k_alpha_2_position(position), *shape)
    return height * (pseudo_voigt(angle, position, *shape) + DOUBLET.k_alpha_2_ratio * partner)


def write_diffraction(folder: Path, samples: SampleSet) -> None:
    """Write one pattern per sample, with an extra peak in one dopant series."""
    rng = np.random.default_rng(SEED)
    angle = np.arange(10, 80, 0.02).round(2)
    dopant_with_extra, extra_position, phase = EXTRA_PEAK
    parts = []
    for sample in samples.names:
        dopant, content = samples.split(sample)
        a = A_AXIS + A_SLOPE * content
        counts = BACKGROUND + rng.normal(0, NOISE, len(angle))
        for name, (h, k, index_l) in O3_REFLECTIONS.items():
            inverse = np.sqrt(4 * (h * h + h * k + k * k) / (3 * a * a) + (index_l / C_AXIS) ** 2)
            counts += _peak(angle, bragg_angle(inverse), O3_HEIGHTS[name])
        for name, square_sum in NIO_REFLECTIONS.items():
            inverse = np.sqrt(square_sum) / NIO_LATTICE_PARAMETER
            counts += _peak(angle, bragg_angle(inverse), NIO_HEIGHTS[name])
        if dopant == dopant_with_extra:
            counts += _peak(angle, extra_position, 100 * (content - 1))
        parts.append(
            pd.DataFrame({"sample": sample, "two_theta_deg": angle, "intensity_counts": counts})
        )
    write_table(pd.concat(parts), folder / "patterns.csv")
    phases = pd.DataFrame({"dopant": [dopant_with_extra], "phase": [phase]})
    write_table(phases, folder / "assigned_phases.csv")


def main() -> None:
    """Write the synthetic input of all three parts."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True, help="folder for the synthetic input")
    out = parser.parse_args().out
    samples, settings = load_settings(CONFIGS / "experiment.toml")
    write_literature(out / layout.LITERATURE)
    write_electrochemistry(out / layout.ELECTROCHEM, samples, settings["electrochemistry"])
    write_diffraction(out / layout.XRD, samples)
    print(f"Synthetic input written to {out}")


if __name__ == "__main__":
    main()
