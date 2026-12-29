# Abstract extraction prompts

The four files below contain the instructions used for structured extraction with Claude Haiku 5.5 (`claude-haiku-5-5`). Each request supplies an identifier, title and abstract for every paper. The last two stages also supply previously identified host formulas. The exact structured-output specifications are in [acquisition/schemas.py](../acquisition/schemas.py).

| Stage | Prompt | Response within `papers[]` |
|---|---|---|
| `pass1` | [Initial material screen](prompt.md) | `id`, paper family and NCM or NFM material records. Each material identifies the host, dopants, reported concentrations and performance labels. |
| `pass2_li` | [Complementary Li screen](prompt_li.md) | `id` and material records with family and structure, dopant information, outcomes and evidence. |
| `stacking` | [NFM stacking](prompt_stacking.md) | `id` and one `host_formula, stacking` object per host. |
| `host_perf` | [Host performance](prompt_host_perf.md) | `id` and a `values` array with sample identity, performance metric, value, conditions and textual evidence. |

Amounts retain their reported units until conversion. Each performance axis distinguishes improvement, lack of improvement and absence of a report. The host-performance extraction is supplementary and does not supply training labels. The offline analysis reads archived responses and does not submit prompts.
