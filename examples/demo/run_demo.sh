#!/bin/sh
# Write the synthetic input to examples/demo/data and all results to examples/demo/out.
set -eu
cd "$(dirname "$0")"
python make_demo_data.py --out data
nfm424 all --data data --out out
echo
echo "Lattice parameters recovered from the synthetic patterns (input: a = 2.970, c = 16.100):"
head -n 2 out/tables/note_S1_lattice.csv
