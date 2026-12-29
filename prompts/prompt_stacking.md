You read battery-cathode abstracts about sodium layered oxides containing Fe and Mn (NFM).
Every abstract is given as "### id: <id>", then the NFM host compositions found in it, its title and abstract.
For EACH abstract return one entry with the exact id, and for each listed host composition its stacking type:
- "O3": O3-type (octahedral Na, ABCABC oxygen stacking, alpha-NaFeO2 type, R-3m), including when written as "O3".
- "P2": P2-type (prismatic Na, ABBA oxygen stacking, P6_3/mmc).
- "P3": P3-type (prismatic Na, ABBCCA oxygen stacking, R3m).
- "mixed": a two-phase material such as P2/O3 or O3/P2 biphasic.
- "unknown": the abstract does not state or clearly imply the stacking.
Use only what the abstract states. Do not infer the stacking from the Na content.