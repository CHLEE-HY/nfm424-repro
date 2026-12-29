"""Structured output schemas for the four abstract extraction prompts."""

VERDICT = {"type": "string", "enum": ["improved", "not_improved", "not_mentioned"]}
TEXT = {"type": ["string", "null"]}
FIRST_FAMILIES = [
    "NCM",
    "NFM",
    "NCA",
    "LCO",
    "LNO",
    "Li-rich",
    "Li-layered-other",
    "Na-layered-other",
    "other",
]
DOPANT = {
    "type": "object",
    "required": ["element", "amount", "tested", "unit", "compound", "amount_text"],
    "properties": {
        "element": {"type": "string"},
        "amount": {"type": ["number", "null"]},
        "tested": {"type": "array", "items": {"type": "number"}},
        "unit": {
            "type": ["string", "null"],
            "enum": ["x", "mol%", "at%", "wt%", "ppm", "%", "other", None],
        },
        "compound": TEXT,
        "amount_text": TEXT,
    },
}
FIRST_MATERIAL = {
    "type": "object",
    "required": [
        "family",
        "host_formula",
        "dopants",
        "capacity",
        "life",
        "rate",
        "capacity_evidence",
        "life_evidence",
        "rate_evidence",
    ],
    "properties": {
        "family": {"type": "string", "enum": ["NCM", "NFM"]},
        "host_formula": TEXT,
        "dopants": {"type": "array", "items": DOPANT},
        "capacity": VERDICT,
        "life": VERDICT,
        "rate": VERDICT,
        "capacity_evidence": TEXT,
        "life_evidence": TEXT,
        "rate_evidence": TEXT,
    },
}
FIRST_SCHEMA = {
    "type": "object",
    "required": ["papers"],
    "properties": {
        "papers": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["id", "family", "materials"],
                "properties": {
                    "id": {"type": "string"},
                    "family": {"type": "string", "enum": FIRST_FAMILIES},
                    "materials": {"type": "array", "items": FIRST_MATERIAL},
                },
            },
        }
    },
}
LI_FAMILIES = [
    "NCA",
    "LCO",
    "LNO",
    "NM",
    "LMR",
    "LMO",
    "LNMO",
    "LFP",
    "LMFP",
    "LMP",
    "LCP",
    "LVP",
    "DRX",
    "other",
]
STRUCTURES = [
    "layered O3",
    "layered Li-rich",
    "spinel",
    "olivine",
    "NASICON",
    "disordered rocksalt",
    "other",
    "unknown",
]
LI_MATERIAL = {
    "type": "object",
    "required": [
        "family",
        "structure",
        "host_formula",
        "dopants",
        "capacity",
        "life",
        "rate",
        "capacity_evidence",
        "life_evidence",
        "rate_evidence",
    ],
    "properties": {
        "family": {"type": "string", "enum": LI_FAMILIES},
        "structure": {"type": "string", "enum": STRUCTURES},
        "host_formula": TEXT,
        "dopants": {"type": "array", "items": DOPANT},
        "capacity": VERDICT,
        "life": VERDICT,
        "rate": VERDICT,
        "capacity_evidence": TEXT,
        "life_evidence": TEXT,
        "rate_evidence": TEXT,
    },
}
LI_SCHEMA = {
    "type": "object",
    "required": ["papers"],
    "properties": {
        "papers": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["id", "materials"],
                "properties": {
                    "id": {"type": "string"},
                    "materials": {"type": "array", "items": LI_MATERIAL},
                },
            },
        }
    },
}
STACK_SCHEMA = {
    "type": "object",
    "required": ["papers"],
    "properties": {
        "papers": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["id", "materials"],
                "properties": {
                    "id": {"type": "string"},
                    "materials": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "required": ["host_formula", "stacking"],
                            "properties": {
                                "host_formula": {"type": "string"},
                                "stacking": {
                                    "type": "string",
                                    "enum": ["O3", "P2", "P3", "mixed", "unknown"],
                                },
                            },
                        },
                    },
                },
            },
        }
    },
}
METRICS = [
    "initial_capacity",
    "reversible_capacity",
    "high_rate_capacity",
    "capacity_after_cycles",
    "retention",
]
NUM = {"type": ["number", "null"]}
VALUE = {
    "type": "object",
    "required": [
        "host_formula",
        "sample",
        "sample_name",
        "stacking",
        "metric",
        "value",
        "own",
        "cycles",
        "current",
        "current_unit",
        "one_c_mA_g",
        "v_low",
        "v_high",
        "temperature",
        "temperature_c",
        "cell",
        "evidence",
    ],
    "properties": {
        "host_formula": TEXT,
        "sample": {"type": "string", "enum": ["undoped", "doped", "modified", "aged"]},
        "sample_name": TEXT,
        "stacking": {"type": "string", "enum": ["O3", "P2", "P3", "mixed", "unknown"]},
        "metric": {"type": "string", "enum": METRICS},
        "value": {"type": "number"},
        "own": {"type": "boolean"},
        "cycles": {"type": ["integer", "null"]},
        "current": NUM,
        "current_unit": {"type": ["string", "null"], "enum": ["mA/g", "A/g", "C", "other", None]},
        "one_c_mA_g": NUM,
        "v_low": NUM,
        "v_high": NUM,
        "temperature": {"type": "string", "enum": ["room", "elevated", "low"]},
        "temperature_c": NUM,
        "cell": {"type": "string", "enum": ["half", "full", "unknown"]},
        "evidence": {"type": "string"},
    },
}
HOST_SCHEMA = {
    "type": "object",
    "required": ["papers"],
    "properties": {
        "papers": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["id", "values"],
                "properties": {
                    "id": {"type": "string"},
                    "values": {"type": "array", "items": VALUE},
                },
            },
        }
    },
}
PASSES = {
    "pass1": ("prompt.md", FIRST_SCHEMA),
    "pass2_li": ("prompt_li.md", LI_SCHEMA),
    "stacking": ("prompt_stacking.md", STACK_SCHEMA),
    "host_perf": ("prompt_host_perf.md", HOST_SCHEMA),
}
