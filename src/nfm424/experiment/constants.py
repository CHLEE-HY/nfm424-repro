"""Published physical constants used by the experimental part."""

# CODATA 2018.
FARADAY = 96485.33212  # C/mol
COULOMB_PER_MAH = 3.6  # C/mAh, by definition

# Standard atomic weights (IUPAC), g/mol.
ATOMIC_WEIGHT = {
    "O": 15.999,
    "Na": 22.98976928,
    "Mg": 24.305,
    "Mn": 54.938044,
    "Fe": 55.845,
    "Ni": 58.6934,
}

# Six-coordinate ionic radii in angstrom, high spin where it applies.
# R. D. Shannon, Acta Crystallogr. A 32 (1976) 751.
IONIC_RADIUS = {
    "Ti4+": 0.605,
    "Hf4+": 0.71,
    "Zr4+": 0.72,
    "Sn4+": 0.69,
    "Ge4+": 0.53,
    "Mn4+": 0.53,
    "Fe3+": 0.645,
    "Ni2+": 0.69,
}

# Cu K-alpha emission lines in angstrom. J. A. Bearden, Rev. Mod. Phys. 39 (1967) 78.
CU_K_ALPHA_1 = 1.540562
CU_K_ALPHA_2 = 1.544390
K_ALPHA_2_RATIO = 0.5  # intensity relative to K-alpha 1, from the statistical weights

# Room-temperature lattice parameter of cubic NiO in angstrom.
NIO_LATTICE_PARAMETER = 4.177

# Standard deviation of a normal distribution over its median absolute deviation.
SIGMA_PER_MAD = 1.4826
