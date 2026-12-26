"""Score new URLs or HDFS log blocks with the saved detectors.

Usage:  python predict.py input.csv output.csv
The input needs a column `url` (scored by the CNN) or `events` (scored by the GRU),
for example  E5 E22 E5 E11 E9  or  [E5,E22,E5,E11,E9].
The output has the same rows plus `score` (0 to 1) and `alert` (0 or 1).
URLs are treated as strings only and are never opened.
"""
import argparse
import re
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence

MODELS = Path(__file__).resolve().parent / "models"


class CharCNN(nn.Module):                      # same class as in part1_phishing.ipynb
    def __init__(self, V, emb=32, filters=128, kernel=5, dropout=0.3):
        super().__init__()
        self.emb = nn.Embedding(V, emb, padding_idx=0)
        self.conv = nn.Conv1d(emb, filters, kernel)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(filters, 1)

    def forward(self, x, lengths=None):
        h = torch.relu(self.conv(self.emb(x).transpose(1, 2)))
        return self.out(self.drop(h.max(dim=2).values)).squeeze(1)


class EventRNN(nn.Module):                     # same class as in part2_logs.ipynb
    def __init__(self, E, emb=16, hidden=64, cell="GRU"):
        super().__init__()
        self.emb = nn.Embedding(E, emb, padding_idx=0)
        self.rnn = {"GRU": nn.GRU, "LSTM": nn.LSTM}[cell](emb, hidden, batch_first=True)
        self.out = nn.Linear(hidden, 1)

    def forward(self, x, lengths):
        packed = pack_padded_sequence(self.emb(x), lengths, batch_first=True, enforce_sorted=False)
        _, h = self.rnn(packed)
        if isinstance(h, tuple):
            h = h[0]
        return self.out(h[-1]).squeeze(1)


def load(kind):
    """kind is 'url' or 'events'. Returns the model and its saved settings."""
    file, cls = {"url": ("cnn_url.pt", CharCNN), "events": ("rnn_logs.pt", EventRNN)}[kind]
    ck = torch.load(MODELS / file, weights_only=True)
    model = cls(**ck["config"])
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, ck


def tokens(text, kind):
    """URL -> characters, events -> list of event IDs."""
    return list(text.strip()) if kind == "url" else re.findall(r"E\d+", text)


@torch.no_grad()
def score(texts, kind, batch=2048):
    """Return scores (0 to 1) and the validation threshold."""
    model, ck = load(kind)
    vocab, L = ck["vocab"], ck["L"]
    out = []
    for start in range(0, len(texts), batch):
        ids = [[vocab.get(t, 1) for t in tokens(s, kind)[:L]] for s in texts[start:start + batch]]
        if any(len(i) == 0 for i in ids):
            raise SystemExit(f"Empty value in column '{kind}': every row needs content.")
        x = torch.zeros(len(ids), L, dtype=torch.long)
        for r, seq in enumerate(ids):
            x[r, :len(seq)] = torch.tensor(seq)
        out.append(torch.sigmoid(model(x, torch.tensor([len(i) for i in ids]))))
    return torch.cat(out).double().numpy(), ck["threshold"]


def main():
    ap = argparse.ArgumentParser(description="Score URLs or HDFS log blocks.")
    ap.add_argument("input")
    ap.add_argument("output")
    args = ap.parse_args()

    df = pd.read_csv(args.input)
    kinds = [c for c in ("url", "events") if c in df.columns]
    if len(kinds) != 1 or df.empty:
        raise SystemExit("The input CSV must have rows and exactly one of the columns 'url' or 'events'.")
    kind = kinds[0]
    p, thr = score(df[kind].fillna("").astype(str).tolist(), kind)
    df["score"] = p.round(6)
    df["alert"] = (p >= thr).astype(int)
    df.to_csv(args.output, index=False)
    print(f"{len(df)} rows scored by the {'CNN' if kind == 'url' else 'GRU'}, "
          f"threshold {thr:.4f}, alerts {df['alert'].sum()} -> {args.output}")


if __name__ == "__main__":
    main()
