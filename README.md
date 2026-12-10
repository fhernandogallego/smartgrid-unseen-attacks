# Unseen cyberattacks versus natural faults in smart grids

Code for the paper *Unseen Cyberattacks versus Natural Faults in Smart Grids: A Realistic Evaluation of Supervised, One-Class and Hybrid Detectors* (N. Soiza, D. García-Santos, D. Vasilev-Vasilev, F. Hernando-Gallego and D. Martín; submitted to *Applied Sciences*).

The code evaluates detectors of cyberattacks on the public power system attack dataset of Mississippi State University and Oak Ridge National Laboratory (MSU/ORNL, multiclass version) with:

- a **split by recording set** (3 folds of 5 sets, 2 validation sets per fold), compared with the usual random row split;
- a **leave-one-attack-family-out** (LOFO) evaluation: data injection, remote command injection and relay setting change;
- **false alarms on natural events** (faults and line maintenance) reported separately from false alarms on normal operation;
- six **supervised** classifiers, six **one-class** detectors trained only on attack-free operation, and **hybrids** of both;
- two input sets: PMU measurements plus logs (`all`) and PMU measurements only (`pmu`).

## Requirements

Python 3.10 or later and the packages in `requirements.txt`:

```bash
pip install -r requirements.txt
```

The experiments run on a CPU; the full set takes a few hours on a 32-thread workstation.

## Running

```bash
bash run.sh prepare       # downloads the dataset (~20 MB) and builds data/processed/msu_power/data.parquet
bash run.sh experiments   # all experiments; results in results/*.jsonl (resumable)
python 04_analyze.py --results results --out analysis --latex analysis/tables
python 05_figures.py --results results --out analysis/figures
```

Set `DATA_DIR` to store the data elsewhere and `NJOBS` to limit the number of threads.

## Scripts

| Script | Purpose |
|---|---|
| `00_environment.py` | Records CPU, RAM, operating system and package versions |
| `01_download_data.sh` | Downloads `multiclass.7z` and the dataset README from the original source |
| `02_prepare.py` | Merges the 15 ARFF files, labels events and attack families, encodes infinite impedances with an indicator and counts duplicates |
| `03_experiments.py` | `--exp split`: random split vs. split by set; `--exp lofo`: leave-one-family-out with supervised, one-class and hybrid detectors |
| `04_analyze.py` | Summary tables (Markdown, CSV and LaTeX) |
| `05_figures.py` | Figures of the paper |
| `06_mahalanobis_contrib.py` | Full vs. diagonal Mahalanobis distance and per-PMU contributions |

Code comments are in Spanish.

## Data

The dataset is not redistributed here. `01_download_data.sh` downloads it from the page of T. Morris (<http://www.ece.uah.edu/~thm0009/icsdatasets/>). Please cite the original work when using it:

R. C. Borges Hink, J. M. Beaver, M. A. Buckner, T. Morris, U. Adhikari and S. Pan, "Machine learning for power system disturbance and cyber-attack discrimination," *7th International Symposium on Resilient Control Systems (ISRCS)*, 2014, doi:10.1109/ISRCS.2014.6900095.

## License

MIT (see `LICENSE`). If you use this code, please cite the paper (see `CITATION.cff`).
