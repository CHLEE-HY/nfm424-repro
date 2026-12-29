"""Dopant selection for the O3-type cathode NaNi0.4Fe0.2Mn0.4O2 (NFM424).

The package has three parts: `literature` (dataset and descriptors from abstracts), `model`
(training, validation and inverse design) and `experiment` (electrochemistry and XRD).
"""

import os

# Multi-threaded linear algebra adds numbers in a varying order, which changes the last digits.
# The limits only work when they are set before NumPy is imported.
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

__version__ = "1.0.0"
