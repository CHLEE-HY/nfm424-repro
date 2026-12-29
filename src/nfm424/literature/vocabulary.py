"""Vocabulary and two-hop graph rules for identifying explanatory properties."""

import re
from collections import defaultdict

import pandas as pd

MECH = [
    (
        "Cation mixing",
        "cation (mixing|disorder|intermixing)|li\\+?\\s*/\\s*ni2?\\+?|"
        "ni2?\\+?\\s*/\\s*li\\+?|antisite|anti-site|ni.{0,12}(in|into|occupy|occupying|"
        "migrat\\w*).{0,15}li(\\+)? (layer|slab|site)",
    ),
    (
        "Phase transition",
        "phase (transition|transformation|change|evolution|separation)|"
        "h2\\s*[-–/→]\\s*h3|p2\\s*[-–/→]\\s*o2|o3\\s*[-–/→]\\s*p3|p3\\s*[-–/→]\\s*o3|"
        "p2\\s*[-–/→]\\s*op4|\\boz\\b|layered[- ]to[- ](spinel|rock)|rock[- ]?salt|"
        "spinel[- ]like|multiphase|biphasic|solid[- ]solution",
    ),
    ("Jahn–Teller distortion", "jahn"),
    (
        "Na/vacancy ordering",
        "vacancy order|na\\+?\\s*/\\s*vacancy|charge order|superstructure|na(\\+)?[- ]ordering",
    ),
    (
        "Oxygen release / anionic redox",
        "oxygen (release|loss|evolution|vacanc\\w*|redox|activit\\w*|stabil\\w*)|"
        "lattice oxygen|anionic redox|o2 release|\\bo\\s*redox|oxygen-redox",
    ),
    ("Microcracks", "crack|fractur|pulveri"),
    (
        "Lattice / interlayer spacing",
        "interlayer|inter-layer|interslab|lattice (parameter|expansion|spacing|constant|"
        "volume|distortion|strain)|c[- ]axis|layer spacing|slab (spacing|distance)|"
        "interplanar|d-spacing|unit[- ]cell volume|volume (change|expansion|variation|"
        "shrinkage|contraction)|anisotropic|lattice strain|\\bstrain",
    ),
    (
        "TM–O bond strength",
        "[–-]\\s*o bond|m-o|tm-o|bond (energy|strength|dissociation)|strong\\w* bond|covalen",
    ),
    (
        "TM dissolution / migration",
        "dissolution|(tm|transition[- ]metal|mn|ni|co|fe) (ion )?migration|metal migration",
    ),
    (
        "Surface / interface side reactions",
        "side reaction|electrolyte decomposition|\\bcei\\b|\\bsei\\b|interface|"
        "interfacial|surface (degradation|reconstruction|stabil\\w*|reactivity|chemistry|"
        "film|layer)|hf (attack|corrosion)|parasitic|residual (lithium|li)|"
        "surface residual",
    ),
    (
        "Ion diffusion",
        "diffusion|diffusivit|(li|na)\\+?(-ion)? (transport|kinetic\\w*|mobility|"
        "migration)|ion(ic)? (transport|conductiv\\w*|mobility)|kinetic",
    ),
    (
        "Electronic conductivity",
        "electronic conductiv|electrical conductiv|electron(ic)? (transport|conduct\\w*)|"
        "band ?gap|conductivity",
    ),
    (
        "Charge-transfer resistance / polarization",
        "charge[- ]transfer|impedance|resistance|polari[sz]ation|overpotential",
    ),
    (
        "Voltage decay / hysteresis",
        "voltage (decay|fad\\w*|hysteresis|drop|attenuation)|hysteresis",
    ),
    ("Thermal stability", "thermal (stab\\w*|runaway|decompos\\w*|safety)|exotherm"),
    (
        "Air / moisture stability",
        "air[- ]stab|moisture|humid|\\bwater\\b|air exposure|storage stab|\\bco2\\b|air sensitiv",
    ),
    (
        "Particle size / morphology",
        "particle size|morpholog|grain (size|boundar)|primary particle|"
        "secondary particle|crystallinity|crystal (growth|size)|agglomerat",
    ),
    (
        "Structural stability",
        "structur\\w* (stabil\\w*|integrity|degradation|collapse|change\\w*|evolution|"
        "reversibility|distortion|robustness)|pillar|stabiliz\\w* (the )?(structure|"
        "lattice|framework|layered)|framework|host structure",
    ),
]
MECH_RE = [(m, re.compile(p)) for m, p in MECH]
DOP_RE = re.compile(
    "dop|substitut|incorporat|co-doped|codoped|introduc\\w* (of )?\\w+ (ion|cation|element)", re.I
)
EL = {
    "Li",
    "Na",
    "K",
    "Mg",
    "Ca",
    "Sr",
    "Ba",
    "Zn",
    "Cu",
    "Ni",
    "Co",
    "Mn",
    "Fe",
    "Cr",
    "V",
    "Ti",
    "Zr",
    "Hf",
    "Nb",
    "Ta",
    "Mo",
    "W",
    "Al",
    "Ga",
    "In",
    "B",
    "Si",
    "Ge",
    "Sn",
    "Sb",
    "Bi",
    "Y",
    "La",
    "Ce",
    "Nd",
    "Sm",
    "Gd",
    "Er",
    "Yb",
    "Sc",
    "Ru",
    "Rh",
    "Te",
    "Se",
    "F",
    "Cl",
    "S",
    "P",
    "N",
    "Ag",
    "Pr",
    "Eu",
    "Lu",
    "Dy",
    "Tb",
    "Ho",
    "Tm",
    "Re",
    "Ir",
    "Pt",
    "Pd",
    "Cd",
    "Rb",
    "Cs",
}


def mech_of(e: str) -> str | None:
    """Classify a node that describes a mechanism or observation."""
    s = e.lower()
    for m, r in MECH_RE:
        if r.search(s):
            return m
    return None


def dop_tokens(dop: str) -> list[str]:
    """Extract element symbols from a single or mixed dopant field."""
    return [t.strip() for t in str(dop).split("+") if t.strip() in EL]


def is_dop_node(e: str, toks: list[str]) -> bool:
    """Test whether a term represents doping or a dopant in this paper."""
    if re.search("undoped|un-doped|non-doped|pristine|bare", e, re.I):
        return False
    if DOP_RE.search(e):
        return True
    s = e.strip()
    for t in toks:
        if re.fullmatch(f"{t}\\s*(\\d?[+]|ion\\w*|cation\\w*|element|dopant|atom\\w*)?", s):
            return True
    return False


QUANTITIES = [
    (
        "D01",
        "Dopant ionic radius",
        "ionic radi|ion(ic)? size|radius|radii|larger (dopant|ion|cation)|large[- ]sized",
    ),
    ("D02", "Dopant electronegativity", "electronegativ|covalen|ionicity|ionocovalen"),
    (
        "D03",
        "Dopant oxidation state",
        "(?<!co)valen|oxidation state|charge (compensat|balanc|neutral|redistribut)|"
        "aliovalent|heterovalent|ni2\\+ (content|ratio|concentration|amount)|"
        "mn3\\+ (content|ratio|amount|concentration)|ni2\\+/ni3\\+|mn3\\+/mn4\\+",
    ),
    (
        "D04",
        "Dopant–O bond energy",
        "bond (energy|energies|strength|dissociation)|strong\\w* .{0,15}bond|"
        "\\b[a-z]{1,2}\\s*[–-]?\\s*o bonds?\\b|metal[–-]oxygen bond|binding energy|"
        "[–-]o bonding|rigid .{0,10}bond",
    ),
    (
        "D05",
        "Dopant d-electron count",
        "\\bd0\\b|d ?0 electron|d-electron|d electron|electronic (structure|"
        "configuration)|orbital|band ?gap|empty d|d-band|density of states",
    ),
    (
        "D06",
        "Dopant content",
        "(doping|dopant|substitution) (content|amount|level|concentration|ratio|degree)|"
        "\\d+(\\.\\d+)? ?(mol|at\\.?|wt\\.?) ?%|x ?= ?0\\.\\d|optimal (doping|content|"
        "amount)",
    ),
    (
        "D07",
        "Number of dopant elements",
        "co-dop|codop|dual[- ]?(dop|element|cation|ion|substitut)|multi[- ]?element|"
        "high[- ]entropy|tri-dop|ternary dop",
    ),
    (
        "D19",
        "Dopant radius / alkali radius",
        "pillar|(dopant|doped|ion|cation)s? .{0,20}(in|into|at|on) (the )?(li|"
        "na)\\+?[- ]?(slab|layer|site)|(occup|reside|locat|enter)\\w* .{0,15}(li|"
        "na)\\+?[- ]?(slab|layer|site)",
    ),
    (
        "D08",
        "Interlayer distance",
        "(interlayer|inter-layer|interslab) (spacing|distance|space|expansion|gap|"
        "contraction)|(li|na)\\+?[- ]?(slab|layer) (spacing|distance|space)|c[- ]axis|"
        "lattice parameter c|c lattice|layer spacing|lattice (parameter|expansion|"
        "constant)|unit[- ]cell volume|cell parameter|slab dimension|(li|na) slab",
    ),
    (
        "D09",
        "TM-layer thickness",
        "(tm|transition[- ]metal|tmo2|mo2)[- ]?(layer|slab) (thickness|spacing|distance)|"
        "slab thickness|tmo2 slab|tmo2 layer|tm slab",
    ),
    (
        "D10",
        "Mean TM–O distance",
        "\\b(tm|m|ni|mn|co|fe|ti)\\s*[–-]\\s*o (bond )?(length|distance)|bond length|"
        "octahed\\w*|\\bmo6\\b(?!\\+)|tmo6",
    ),
    ("D11", "c/a", "\\bc/a\\b"),
    (
        "D18",
        "TM-layer / interlayer ratio",
        "slab thickness|(tm|tmo2)[- ]?(slab|layer).{0,30}(li|na)[- ]?(slab|layer)|(li|"
        "na)[- ]?(slab|layer).{0,30}(tm|tmo2)[- ]?(slab|layer)",
    ),
    (
        "D12–D15",
        "Host TM radius · EN · valence · M–O BE",
        "(ni|nickel|mn|manganese|co|cobalt|fe|iron) (content|concentration|ratio|"
        "fraction)|ni/mn|mn/ni|ni/co|host composition|tm composition|"
        "composition(al)? (ratio|tuning|design|variation)|average (oxidation|valence|"
        "radius)|stoichiometr|ni2\\+|ni3\\+|mn3\\+|mn4\\+|co3\\+|fe3\\+",
    ),
]
RE = [(d, n, re.compile(p)) for d, n, p in QUANTITIES]
DASH = re.compile("[\\u2010\\u2011\\u2012\\u2013\\u2014\\u2212\\u2500]")


def norm(t: str) -> str:
    """Normalize case and dash variants before matching property terms."""
    return DASH.sub("-", t.lower())


EXCL = [
    (
        "Synthesis conditions",
        "calcin|sinter|annealing|synthesis temperature|heat[- ]treat|co-?precipitat|"
        "sol[- ]gel|solid[- ]state (reaction|method|synthesis)|spray|hydrothermal",
    ),
    (
        "Dopant spatial distribution",
        "gradient|segregat|surface[- ](doping|enrich\\w*|doped)|bulk[- ]doping|"
        "grain[- ]boundary (doping|segregat\\w*)|subsurface|near[- ]surface|"
        "concentration distribution",
    ),
    (
        "Site occupancy",
        "occup\\w*|(li|na|tm|transition[- ]metal)[- ]?sites?\\b|site preference|"
        "interstitial|tetrahedral site",
    ),
    ("Surface coating", "coat"),
    (
        "Defect / formation energy (DFT)",
        "formation energ|substitution energ|segregation energ|vacancy formation",
    ),
    (
        "Particle architecture",
        "single[- ]crystal|polycrystal|primary particle|secondary particle|particle size|"
        "morpholog|nanostruct|core[- ]shell|grain size",
    ),
]
EX = [(n, re.compile(p)) for n, p in EXCL]
SKIP = re.compile("mixing|antisite|anti-site|disorder|exchange|ni (in|into|occup)|ni2\\+ (in|into)")
CL = [(d, r) for d, _, r in RE] + [(n, r) for n, r in EX]
SAMPLE = re.compile(
    "ncm|nca|lco|nmc|lini|licoo|nani|cathode|sample|material|oxide|electrode|\\bo2\\b|\\d"
)


def quantities(n: str) -> set[str]:
    """Return all quantity groups matching the node text."""
    s = norm(n)
    out = set()
    for k, r in CL:
        if r.search(s) and (not (k in ("D12–D15", "D19") and SKIP.search(s))):
            out.add(k)
    if "D07" in out and SAMPLE.search(s):
        out.discard("D07")
    return out


def explainers(graphs: dict, info: pd.DataFrame, hops: int) -> list[dict]:
    """Find candidate explanations near dopants, deduplicating each paper and term."""
    out = []
    for g in graphs.values():
        pid = g["id"]
        toks = info.loc[pid, "dopant"].split(" + ") if info.loc[pid, "dopant"] else []
        adj = defaultdict(set)
        for s, _p, o in g["relations"]:
            adj[s].add(o)
            adj[o].add(s)
        dop = {n for n in adj if is_dop_node(n, toks)}
        sub = set(dop)
        for _ in range(hops):
            sub |= {v for u in sub for v in adj[u]}
        seen = {}
        for s, p, o in g["relations"]:
            if s not in sub or o not in sub:
                continue
            for a, b in ((s, o), (o, s)):
                mb = mech_of(b)
                if not mb or mb == "TM–O bond strength" or quantities(b):
                    continue
                q = quantities(a)
                if q or (not mech_of(a) and a not in dop):
                    seen.setdefault(a, (s, p, o, mb))
        for a, t in seen.items():
            out.append(
                dict(
                    id=pid,
                    alkali=info.loc[pid, "alkali"],
                    node=a,
                    triple=" | ".join(t[:3]),
                    effect=t[3],
                )
            )
    return out
