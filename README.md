# Unseen cyberattacks versus natural faults in smart grids

Code for the paper *Unseen Cyberattacks versus Natural Faults in Smart Grids: A Realistic Evaluation of Supervised, One-Class and Hybrid Detectors* (N. Soiza, F. Hernando-Gallego, D. Vasilev-Vasilev and D. García-Santos).

The code evaluates detectors of cyberattacks on the public power system attack dataset of Mississippi State University and Oak Ridge National Laboratory (MSU/ORNL, multiclass version) with:

- a **split by recording set** (3 folds of 5 sets, 2 validation sets per fold), compared with the usual random row split;
- a **leave-one-attack-family-out** (LOFO) evaluation: data injection, remote command injection and relay setting change;
- **false alarms on natural events** (faults and line maintenance) reported separately from false alarms on normal operation;
- six **supervised** classifiers, six **one-class** detectors trained only on attack-free operation, and **hybrids** of both;
- two input sets: PMU measurements plus logs (`all`) and PMU measurements only (`pmu`);
- the AUROC of each attack family against natural events and against normal operation separately.

The same protocol is repeated on a second dataset, recorded on the TU Delft IEC 61850 digital substation testbed (Cibin et al., 2026): 100 ms windows of the physical measurements and protection signals, optionally with host metrics of the virtualized IED, a split by run (five folds), and four attack families (GOOSE injection, resource exhaustion of the virtualized IED, SV injection and reconnaissance).

## Requirements

Python 3.11 or later and the packages in `requirements.txt`. The paper uses scikit-learn 1.9.1; with version 1.7, the Random Forest, which is trained with class weights, gives different detection rates because the bootstrap handles the weights differently.

```bash
pip install -r requirements.txt
```

The experiments run on a CPU; the full set takes a few hours on a 32-thread workstation.

## Running

```bash
bash run.sh prepare       # downloads the dataset (~20 MB) and builds data/processed/msu_power/data.parquet
bash run.sh experiments   # all experiments; results in results/*.jsonl (resumable)
bash run.sh timing        # optional: repeat the training-time measurement on an idle machine
bash run.sh tud           # second dataset: download (485 MB), prepare, experiments and tables
bash run.sh sensitivity   # optional: training-size and whole-scenario controls (after prepare, experiments and tud)
python 04_analyze.py --results results --out analysis --latex analysis/tables
python 05_figures.py --results results --out analysis/figures
# Optional summaries from saved outputs, with default paths:
python 17_incidents.py --data data/processed/tud_cpps_net --out results/incidents --latex analysis/tud
python 15_sensitivity.py --latex analysis/tables --out results/sensitivity --msu results --tud results
python 18_goose_audit.py --raw data/raw/tud_cpps --data data/processed/tud_cpps_net
```

Set `DATA_DIR` to store the data elsewhere and `NJOBS` to limit the number of threads. The `tud` mode needs `bsdtar` (libarchive) to extract the RAR archive and about 10 GB of free disk space.

The results of both datasets are stored in the same folder; `04_analyze.py` and `05_figures.py` read only the MSU/ORNL files. The cost table uses the training times of the `timing` mode when they are available. In the TU Delft host features, the columns `net_tx_mbps` and `net_rx_mbps` keep the names of the source files, but their values are in MB/s.

The main runs use scikit-learn 1.9. The original controls, matched comparisons and interval analysis used 1.7 with an adaptation for the weighted RF bootstrap. This pipeline targets 1.9. Small differences from those separate runs are possible. Matching thresholds uses natural **test** observations for a retrospective comparison only. The main one-class thresholds use separate attack-free validation data.

For incident scoring, each labeled interval is checked independently for consecutive positive windows. An alarm that continues across a boundary can qualify again. The 2 s and 3 s settings are exploratory. The packet audit compares the state number with the prior maximum per run and stream, separately from the adjacent-frame feature used for learning.

### New alarms during attacks

The final incident step of `bash run.sh tud` also checks for new alarms at 1 s persistence. To repeat only the scoring, use the `17_incidents.py --data ... --out ... --latex ...` command above. It reads the twelve saved boolean prediction files from the same run of the pipeline. Their rows must match the prepared windows sorted by run and start time. The scoring step does not fit models.

The alarm switches on at the tenth consecutive positive 100 ms window and clears at the first negative window. State carries across event boundaries within a recording. An attack counts once if the alarm switches on during its labeled interval. A continuing alarm counts only if it clears and switches on again. A streak can include pre-attack flags. Attacks starting in the first recorded window have no observed prior state and contribute only to the original coverage analysis.

- `analysis/tud/tud_alarm_onsets.csv` reports counts by model and seed. Compare `with_new_alarm` with `eligible` within each seed. The same recordings recur across seeds.
- `analysis/tud/tud_alarm_onsets_by_run.csv` identifies the family and recording, eligibility, prior alarm state and new activation. For eligible attacks, `first_onset_window` is the one-based index within the attack of the first new activation, blank if none. Values below ten indicate a streak that began before the labeled attack. Ineligible attacks have blank alarm fields.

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
| `07_fit_time.py` | Repeats the training-time measurement and records the system load |
| `08_auroc_natural.py` | AUROC of each family against natural events and against normal operation |
| `09_msu_rules.py` | MSU/ORNL data, retrospective diagnostic that uses the scenario labels (not a detector): the same baseline rule (relay operation without a voltage sag) and how often the fault is visible before a trip |
| `10_tud_prepare.py` | TU Delft data: 100 ms windows with physical and host features, labels and run metadata; leaky variables (fault command, process priority, timestamps, run length) are excluded |
| `11_tud_experiments.py` | TU Delft data: the experiments of `03_experiments.py` with folds by run and the four attack families |
| `12_tud_analyze.py` | TU Delft data: summary tables (split, LOFO, detection during and outside faults, AUROC) |
| `13_tud_rules.py` | TU Delft data: baseline rule without learning (protection operation without overcurrent) |
| `14_tud_network.py` | TU Delft data: network features per window from the vIED-side capture (SV and GOOSE sequence consistency, ARP, ICMP, SYN); variables that identify the recording are excluded |
| `15_sensitivity.py` | Controls: random split with the training size of the split by set or run, and LOFO that also drops the attack-free windows of the runs of the held-out scenario |
| `16_matched_fpr.py` | MSU/ORNL data: the hybrids with Mahalanobis against each of their parts at the same false-positive rate on natural events (retrospective: the matched thresholds use the test events) |
| `17_incidents.py` | TU Delft data: interval coverage and delay at 0.1 to 3 s persistence, plus a retrospective check for new alarm activations at 1 s |
| `18_goose_audit.py` | Retrospective packet-level diversity and state counter audit of the GOOSE runs in runs.csv |

Code comments are in Spanish.

## Data

The dataset is not redistributed here. `01_download_data.sh` downloads it from the page of T. Morris (<http://www.ece.uah.edu/~thm0009/icsdatasets/>). Please cite the original work when using it:

R. C. Borges Hink, J. M. Beaver, M. A. Buckner, T. Morris, U. Adhikari and S. Pan, "Machine learning for power system disturbance and cyber-attack discrimination," *7th International Symposium on Resilient Control Systems (ISRCS)*, 2014, doi:10.1109/ISRCS.2014.6900095.

The second dataset is not redistributed either. `run.sh tud` downloads it from Zenodo (CC BY 4.0) and checks its MD5 sum. Please cite:

N. Cibin, N. Kabbara, A. Presekal, I. Semertzis, V. S. Rajkumar, H. Goyel, P. Palensky and A. Ştefanov, "Cyber-physical power system dataset for cyber security of digital substations," *IEEE Access*, vol. 14, pp. 83420–83433, 2026, doi:10.1109/ACCESS.2026.3699153. Data: doi:10.5281/zenodo.23558261.

## License

MIT (see `LICENSE`). If you use this code, please cite the paper (see `CITATION.cff`).
