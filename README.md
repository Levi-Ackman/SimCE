# SimCE

## Setup

Run the commands from the package root on Linux x86-64 with one NVIDIA GPU (driver ≥ 530). The reproduction command downloads the pinned foundation-model files on its first run.

```bash
conda create -n simce -c conda-forge python=3.12.7 -y
conda activate simce
python -m pip install -r requirements.txt
```

## Data preparation

Download the three public EEG cohorts and arrange their files as shown. Keep the ASZED and MSU archives compressed. Copy all RepOD EDF files into the indicated directory.

| Cohort | Public citation and download | Location relative to the package root |
|---|---|---|
| ASZED | *An open-access EEG dataset from indigenous African populations for schizophrenia research* (2025). [Zenodo record](https://zenodo.org/records/14178398) | `RAW/ASZED-153.zip` |
| RepOD | *EEG in schizophrenia* (2017). [RepOD dataset](https://doi.org/10.18150/repod.0107441) | `RAW/RepOD/` |
| MSU | *Analysis of EEG structural synchrony in adolescents with schizophrenic disorders* (2005). [Public EEG archives](http://brain.bio.msu.ru/eeg_schizophrenia.htm) | `RAW/MSU/norm.zip`, `RAW/MSU/sch.zip` |

## Reproduce Tables 1 and 2

For Table 1 (public-cohort comparison) and Table 2a (ablation), run the following from a fresh output directory layout. The driver prepares the windows and subject folds, retrieves the weights, fits the models, measures inference time and evaluates the predictions.

```bash
md5sum -c raw.md5
python -m simce.reproduce_all --raw RAW --data DATA --weights WEIGHTS --runs RUNS
```

Table 2b uses SZSG, a private cohort of 45 patients with schizophrenia graded Mild vs Severe. Access is available on request. With authorized access, place the supplied recordings under `PRIVATE/EEG/` and the accompanying `labels.csv` and `split.json` under `PRIVATE/`. To reproduce all three table panels in one run, use the following command.

```bash
python -m simce.reproduce_all --raw RAW --private PRIVATE --data DATA --weights WEIGHTS --runs RUNS_ALL
```

For a single cell, use the prepared data and weights from either command.

```bash
python -m simce.train --dataset ASZED --model SimCE --data DATA --weights WEIGHTS --runs RUNS_CELL
python -m simce.train --dataset ASZED --model SimCE --variant S1B0 --data DATA --weights WEIGHTS --runs RUNS_CELL
```

## Expected outputs

The public run writes per-fold `window_predictions.csv`, `history.json` and `model.pt` under `RUNS/<cohort>/<model-or-variant>/fold*/`. It prints Tables 1 and 2a, writes `RUNS/results.json` and checks aggregate scores and significance flags against `expected_results.json`. The expected final line is `PASS 135/135`. The run with SZSG also prints Table 2b, writes `RUNS_ALL/results.json` and ends with `PASS 174/174`. To print and verify the tables again from a completed run:

```bash
python -m simce.evaluate --runs RUNS
```

Use `--runs RUNS_ALL` for the run with SZSG. F1 is window-level macro-F1. On the public cohorts, F1 is averaged over folds, and AUROC and AUPRC pool all held-out windows, weighting subjects by their window counts. The Mean column averages the three cohorts. An asterisk indicates that the lower 95% bootstrap bound for the pooled-window gain over each baseline exceeds zero.

In Table 2a, S0/S1/S2 denote all-lead mixing, lead mean and per-lead encoding, respectively. Each lead is an EEG electrode. B0/B1/B2 denote Conv, Pool and MLP blocks. Table 2b reports severe-class F1 and the macro-F1 difference (SimCE minus the comparator) alongside the three overall metrics.

Table 1 reports the paper's median GPU time per window in microseconds on ASZED (fold 1, batch size 256). Reruns on other hardware will yield different absolute times.

```text
Table 1  F1/AUROC/AUPRC: ASZED | RepOD | MSU | Mean | Time (us)
SimCE      78.3 81.8 78.2 | 78.8 83.4 79.6 | 83.1 90.6 91.1 | 80.1* 85.3* 83.0 | 4.0
EEGNet     76.2 82.4 75.9 | 69.9 75.8 76.1 | 77.9 86.7 86.2 | 74.7 81.6 79.4 | 52.2
TeCh       78.1 81.2 73.4 | 66.5 71.6 70.0 | 71.1 78.7 79.1 | 71.9 77.2 74.2 | 17.5
Medformer  75.6 78.4 71.7 | 65.9 73.0 68.5 | 68.5 76.1 77.7 | 70.0 75.8 72.6 | 22.0
PatchTST   68.6 75.1 69.4 | 53.4 55.8 60.3 | 69.7 77.5 80.5 | 63.9 69.5 70.1 | 38.5
REVE       77.8 85.4 79.1 | 68.2 71.3 67.2 | 76.9 81.2 81.3 | 74.3 79.3 75.9 | 80.3
CBraMod    71.8 79.1 73.8 | 50.5 54.5 57.8 | 69.5 75.2 75.7 | 63.9 69.6 69.1 | 43.8
LaBraM     75.7 82.0 76.2 | 56.8 61.9 61.7 | 66.5 72.1 72.3 | 66.4 72.0 70.1 | 33.0
Table 2a  F1: ASZED | RepOD | MSU | Mean
S0B0       78.3 | 78.8 | 83.1 | 80.1
S0B1       76.2 | 74.8 | 81.2 | 77.4
S0B2       76.5 | 75.4 | 77.3 | 76.4
S1B0       66.8 | 41.4 | 66.5 | 58.2
S1B1       64.8 | 40.2 | 67.8 | 57.6
S1B2       64.8 | 44.2 | 59.5 | 56.2
S2B0       69.1 | 40.0 | 75.4 | 61.5
S2B1       63.8 | 40.6 | 67.9 | 57.4
S2B2       64.5 | 43.8 | 61.6 | 56.6
Table 2b  F1 AUROC AUPRC F1-severe dF1
SimCE      76.6 88.1 51.9 63.2 --
EEGNet     71.0 82.6 51.2 51.7 +5.6
TeCh       65.1 77.3 41.3 44.7 +11.5
Medformer  68.5 82.2 42.4 49.3 +8.1
PatchTST   66.2 74.3 37.0 46.2 +10.4
REVE       49.0 57.0 20.4 29.9 +27.6
CBraMod    39.7 52.2 15.8 31.9 +36.9
LaBraM     45.4 44.5 15.9 12.5 +31.2
```
