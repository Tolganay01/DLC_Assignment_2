# DLC Assignment 2 — Operation Night Shift

## Project Overview

This project implements two deep learning detectors for a Security Operations Centre (SOC):

- A character-level Convolutional Neural Network (CNN) for phishing URL detection.
- A Gated Recurrent Unit (GRU) for HDFS log anomaly detection.

Both models are compared against traditional machine learning baselines. The project also investigates dataset bias, model robustness, sequence order sensitivity, and expected operational performance.

## Environment

- Python 3.12
- PyTorch
- Scikit-learn
- Pandas
- NumPy
- Matplotlib
- Jupyter Notebook
- Random seed: 42

## Installation

Clone the repository:

```bash
git clone https://github.com/Tolganay01/DLC_Assignment_2.git
cd DLC_Assignment_2
```

Create a virtual environment:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

## Datasets

The original datasets are not included in this repository.

Download the following datasets:

- PhiUSIIL Phishing URL Dataset:
  https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset

- HDFS_v1 Dataset:
  https://zenodo.org/records/8196385

Place the required files inside the `data/` directory:

```text
data/
├── PhiUSIIL_Phishing_URL_Dataset.csv
├── Event_traces.csv
├── anomaly_label.csv
└── HDFS.log_templates.csv
```

Labels used throughout the project:

- 0 = legitimate URL or normal log block
- 1 = phishing URL or anomalous log block

## Execution Order

Run the notebooks in the following order:

1. `part1_phishing.ipynb`
2. `part2_logs.ipynb`
3. `part3_handover.ipynb`

The first two notebooks train and evaluate the models, save the final checkpoints, and generate the files required by Part 3.

Run Part 2 before Part 3 to regenerate `test_blocks.csv`, which is not included in the repository.

## Model Results

### Part 1 — Phishing Detection

| Model | PR-AUC | F1 | FPR |
|---|---:|---:|---:|
| TF-IDF + Logistic Regression | 0.99878 | 0.99650 | 0.001131 |
| Character-level CNN | 0.99880 | 0.99758 | 0.000098 |

CNN validation threshold: 0.4529.

### Part 2 — HDFS Anomaly Detection

| Model | PR-AUC | F1 | FPR |
|---|---:|---:|---:|
| Event Counts + Logistic Regression | 0.95147 | 0.97914 | 0.001190 |
| GRU | 0.99877 | 0.98272 | 0.000824 |

GRU validation threshold: 0.8477.

GRU PR-AUC on unseen sequences: 0.99387.

## Prediction Tool

Run the prediction tool on the provided test files:

```bash
python predict.py redteam_urls.csv redteam_pred.csv
python predict.py blocks20.csv blocks20_pred.csv
```

The input CSV must contain either a `url` column or an `events` column.

The output contains the original columns and:

- `score`: model score between 0 and 1.
- `alert`: predicted class based on the validation threshold.

## Reproducibility

All experiments use random seed 42.

URL data is split by domain, while HDFS data is split by block identifier using stratified sampling.

The split manifests are stored in `manifests/` and document the assignment of individual samples to the training, validation, and test sets.

The manifests contain sample identifiers and labels rather than the original URL strings or log sequences.

Model settings and classification thresholds are saved inside the trained model files.

Small numerical differences may occur across Python environments, hardware, and library versions.

## Project Structure

```text
DLC_Assignment_2/
├── data/                     # Original datasets, excluded from Git
├── manifests/                # Train/validation/test assignments
├── models/                   # Saved models and evaluation results
├── part1_phishing.ipynb
├── part2_logs.ipynb
├── part3_handover.ipynb
├── predict.py
├── requirements.txt
├── README.md
├── redteam_urls.csv
├── redteam_scored.csv
├── redteam_pred.csv
├── blocks20.csv
└── blocks20_pred.csv
```

## Limitations

The URL detector demonstrates substantial sensitivity to dataset-specific formatting patterns despite its high test performance.

The GRU demonstrates strong anomaly detection performance but remains sensitive to event ordering and distribution shifts.

Both models require further validation on representative operational data before production deployment.

## Course

Deep Learning in Cybersecurity — Assignment 2

Astana IT University