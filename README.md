# AIDO-NAP-01

Research code for **Detectability and Predictive Consequences of Information Loss in Discrete Data Reduction**.

This study investigates the distinction between population information loss, statistical detectability, and finite-sample predictive performance. Controlled discrete data-generating laws allow the population information loss to be evaluated exactly while sampling coverage, test calibration and estimation change the observable consequences.

## Repository contents

| Path | Purpose |
| --- | --- |
| `simulation/` | Prespecified seven-family simulation (4,200 datasets), primary analysis, conditional permutation procedures and observation verification |
| `secondary_analysis/analyze.py` | Exploratory smoothing sensitivity and decomposition of calibrated combination threshold costs |
| `reference_workflow/` | Illustrative fixed-representation diagnostic workflow and deterministic fixture checks |
| `Computational_Evidence/render_frozen_figures.py` | Original plotting script |
| `prepare_replay_archive.py` | Repository-specific adapter: assembles locally generated outputs into the input layout expected by the original analysis and plotting scripts |
| `SOURCE_SHA256.txt` | SHA-256 checksums for the original research code and protocol files |

The original research scripts and simulation protocol are preserved byte-for-byte from the computational evidence. This repository does not include the manuscript, internal notes, or previously generated observations and result tables. All simulated observations can be regenerated from the specified seeds.

## Environment

Python 3.13.5 and NumPy 2.3.5 were recorded in the original execution environment. Install compatible versions of the dependencies (NumPy, pandas, SciPy, Numba and Matplotlib):

```bash
python -m venv .venv
# Activate the virtual environment using your operating system's usual command.
python -m pip install -r requirements.txt
```

## Reproduction

From the repository root run:

```bash
python simulation/run.py
python simulation/summarize.py
python simulation/verify_observations.py
python prepare_replay_archive.py
python secondary_analysis/analyze.py Computational_Evidence/Simulation_Evidence.zip secondary_results
python Computational_Evidence/render_frozen_figures.py
python reference_workflow/test_pipeline.py
```

The first three commands generate the primary results and recreate the seeded observations, checking their risks and stratum counts. The adapter prepares a local replay archive for the secondary and figure scripts. The original submission archive is separate; this locally generated archive has a different container checksum. Numerical replay may depend on compatible software versions.

Figures are generated under `Figures/` using the original archived numbering. In the revised manuscript, archived Figure 2 corresponds to Figure 1, archived Figure 1 corresponds to Figure 2, and Figure 3 is unchanged.

The reference fixture checks illustrate workflow behavior; they do not establish general statistical validity or independent replication.

## Scope

The data-generating laws are synthetic discrete settings. The code is for the reported numerical study and is not intended as a universal information-loss detection algorithm.

No software license is assigned in this repository at present.
