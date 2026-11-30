# baryogenesis-qsim

Code and data for **"Quantum simulation of baryogenesis: a Sakharov-complete 1+1D toy model"** (in preparation).

The repository contains `bqsim`, a small Python package for real-time simulation of the lattice Schwinger model with a
time-dependent θ angle and position-dependent mass (bubble walls). It also holds the notebooks that produce each figure
and the HDF5 data behind them.

## Reproduce

```bash
pip install -r requirements.txt
pip install -e .
pytest -q tests
jupyter lab notebooks/
```

Every notebook runs on a Google Colab Pro CPU runtime. Figure notebooks read only from `data/`, so they need no heavy compute.

| Figure | Notebook | Data |
| --- | --- | --- |
| (added at submission) | | |

Conventions are in [`conventions.md`](conventions.md).

## Data and code availability

Code and data supporting this study are available at https://github.com/Javad-Alizargar/baryogenesis-qsim
and archived at Zenodo (DOI to be added at release).

## Licence

Code: MIT ([LICENSE](LICENSE)). Data in `data/`: CC BY 4.0 ([LICENSE-DATA](LICENSE-DATA)).

## Citation

See [CITATION.cff](CITATION.cff).
