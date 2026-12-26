# DLC Assignment 2: Operation Night Shift

Labels everywhere: 1 = phishing / anomaly, 0 = legitimate / normal. Seed 42.

## Setup
Tested with Python 3.13 on CPU.

    pip install -r requirements.txt

## Datasets (not included)
Create a folder `data/` next to the notebooks and put these files into it:

| File | Source |
|---|---|
| `PhiUSIIL_Phishing_URL_Dataset.csv` | https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset |
| `Event_traces.csv`, `anomaly_label.csv`, `HDFS.log_templates.csv` | `HDFS_v1.zip`, folder `preprocessed`, https://zenodo.org/records/8196385 |

## Run order
1. `part1_phishing.ipynb` (about 4 min): saves the CNN, the TF-IDF baseline and `redteam_urls.csv`
2. `part2_logs.ipynb` (about 1 min): saves the GRU, the count baseline and `test_blocks.csv`
3. `part3_handover.ipynb` (under 1 min): runs `predict.py`, forecast and CISO brief

## Prediction tool

    python predict.py input.csv output.csv

The input has a column `url` or a column `events` (for example `E5 E22 E5 E11 E9`).
The output has the same rows plus `score` (0 to 1) and `alert` (0 or 1).
The saved models are included, so the tool works without the datasets. URLs are never opened.

## Files
- `models/`: `cnn_url.pt`, `rnn_logs.pt` (weights, vocabulary, L, threshold), `tfidf_url.joblib`, `counts_logs.joblib` (baselines with thresholds), test results as JSON
- `redteam_urls.csv`, `redteam_scored.csv`, `redteam_pred.csv`: red-team list, scores from Part 1, output of `predict.py`
- `blocks20.csv`, `blocks20_pred.csv`: 20 random test blocks and the output of `predict.py`
