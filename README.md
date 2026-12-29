# From Lithium to Sodium Layered Oxide Cathodes: An Abstract-Learning Driven Strategy for Dopant Selection

This repository holds the analysis code of the paper with this title. The code turns literature
abstracts on layered oxide cathodes into a table of doping results, trains a classifier on the Li
rows, uses it to select dopants for the O3-type Na cathode NaNi0.4Fe0.2Mn0.4O2 (NFM424), and
evaluates the electrochemical and X-ray diffraction (XRD) measurements of the synthesised samples.
It computes the tables and the data of the figures in the main text and the Supplementary Data.

| Part | Input | Work |
|---|---|---|
| `literature` | stored responses of the language model, element tables, reference structures, knowledge graphs, reference lists | builds the table of doping results with 19 descriptors per row and the literature statistics |
| `model` | descriptor table of the `literature` part | compares six classifiers, trains the XGBoost ensemble, searches the dopant content that maximises the score P, and computes SHAP values |
| `experiment` | charge–discharge data and XRD patterns | capacities, retention, rate capability, lattice parameters and the test for extra reflections |

## System requirements

- Python 3.12 with the packages in `requirements.txt`
- On macOS, the OpenMP runtime for XGBoost (`brew install libomp`)
- No graphics card or other special hardware
- Tested on macOS 26 (Apple M2, 8 GB of memory) with Python 3.12.7

## Installation

Create an environment with conda,

```sh
conda env create -f environment.yml
conda activate nfm424
```

or with an existing Python 3.12,

```sh
python3.12 -m venv .venv
source .venv/bin/activate
```

and install the packages and the code from the root folder of the repository:

```sh
pip install --no-deps -r requirements.txt
pip install --no-deps -e .
```

`requirements.txt` lists every package, also the indirect ones, in the version that produced the
results. The option `--no-deps` is needed because shap 0.52.0 declares NumPy 2 as a requirement,
whereas the results were computed with NumPy 1.26.4.

The tests use synthetic data only and take about one minute:

```sh
pip install pytest
python -m pytest
```

## Demo

```sh
./examples/demo/run_demo.sh
```

The script writes a small synthetic input to `examples/demo/data` and runs all three parts with the
settings of the paper. It takes about 90 s on the computer named above and ends with

```
Lattice parameters recovered from the synthetic patterns (input: a = 2.970, c = 16.100):
sample,a_angstrom,c_angstrom,a_error_angstrom,reflections
NFM424,2.969982815805612,16.099998174562348,0.0002638757492637514,10
```

The folder `examples/demo/out` then holds the tables as CSV files, the data and plots of all
figure panels, and the intermediate results. The synthetic numbers are arbitrary, so apart from this check the
results have no scientific meaning.

## Full reproduction

The input data are not part of the repository; see [Data availability](#data-availability). Arrange
them as described in [docs/data_format.md](docs/data_format.md), then run

```sh
nfm424 all --data path/to/data --out path/to/results
```

This takes about 2 min on the computer named above.

The parts can also be run one at a time with `nfm424 literature`, `nfm424 model` and
`nfm424 experiment`. The `model` part reads the descriptor table that the `literature` part writes
to the same output folder. The `experiment` part is independent of both.

| Output | Content |
|---|---|
| `tables/table_S6.csv` | one file per table; a suffix marks a part of a table |
| `tables/note_S2_*.csv` | values given in the Supplementary Notes |
| `figures/fig_6b.csv`, `.png`, `.pdf` | data of one figure panel and a plot of these data |
| `intermediate/` | results that later steps read, such as the descriptor table |

[docs/figure_table_map.md](docs/figure_table_map.md) lists the module and the output files of every
figure panel and table, and [docs/methods_notes.md](docs/methods_notes.md) explains the rules that
apply to single samples. The plots show the content of the published panels, not their layout. All
random seeds and analysis settings are in `configs/`, and repeated runs give identical CSV files.

## Repository structure

| Path | Content |
|---|---|
| `src/nfm424/` | the package, with one subpackage per part |
| `configs/` | settings of the three parts |
| `prompts/` | instructions given to the language model for the extraction from abstracts |
| `acquisition/` | collection of the literature records and labelling with language models; not needed for the reproduction |
| `examples/demo/` | demonstration with synthetic data |
| `docs/` | [input files](docs/data_format.md), [figures and tables](docs/figure_table_map.md), [notes on the methods](docs/methods_notes.md) |
| `tests/` | tests with synthetic data |

## Data availability

The data that support the findings of this study are available from the corresponding author upon
reasonable request.

## Citation

If you use this code, please cite the paper:

> From Lithium to Sodium Layered Oxide Cathodes: An Abstract-Learning Driven Strategy for Dopant
> Selection.

## License

No license has been assigned to this repository yet.
