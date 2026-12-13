#!/usr/bin/env python3
"""Additional checks: (1) full experiment without duplicated rows, compared with the main results;
(2) reliability diagram of both models on clean data.
Put next to credit_corruption_experiment.py and run:
    python -u ek_kontroller.py --data "default of credit card clients.xls"
"""
import argparse, os
import pandas as pd
import credit_corruption_experiment as exp

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--main", default="results", help="folder of the main experiment")
ap.add_argument("--out", default="results_nodup")
a = ap.parse_args()

df = exp.load_data(a.data)
nd = df.drop_duplicates().reset_index(drop=True)
print(f"Rows: {len(df)} -> {len(nd)} ({len(df) - len(nd)} duplicates removed)")
raw = exp.run_experiment(nd, list(range(exp.N_SEEDS)), exp.CORRUPTIONS, exp.LEVELS, a.out, "")
exp.analyze(raw, a.out, make_figures=False)

def compare(name, keys, col):
    x = pd.read_csv(os.path.join(a.main, name)).merge(
        pd.read_csv(os.path.join(a.out, name)), on=keys, suffixes=("_main", "_nodup"))
    d = (x[col + "_main"] != x[col + "_nodup"]) if col in ("supported", "Lmax") else None
    if d is not None:
        print(f"\n{name}: {int(d.sum())} of {len(x)} entries of '{col}' differ")
        if d.any():
            print(x.loc[d, keys + [col + "_main", col + "_nodup"]].to_string(index=False))
    else:
        gap = (x[col + "_main"] - x[col + "_nodup"]).abs()
        print(f"\n{name}: largest absolute difference in '{col}' = {gap.max():.4f}")

compare("results_summary.csv", ["corruption", "level", "model", "k"], "ec")
compare("paired_effects.csv", ["corruption", "model", "k", "level"], "rel_mean")
compare("h1_label_vs_missing.csv", ["model", "k", "level"], "supported")
compare("h2_rf_vs_lr_label.csv", ["k", "level"], "supported")
compare("tolerable_levels.csv", ["corruption", "model", "k"], "Lmax")
print("\nH3 (no duplicates):")
print(pd.read_csv(os.path.join(a.out, "h3_kendall_tau.csv"))[["metric", "k", "mean", "lo", "hi"]].to_string(index=False))

# (2) reliability diagram, clean training data (all rows), test predictions pooled over the seeds
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

X = df[exp.FEATURES]
y = df[exp.TARGET].to_numpy(dtype=int)
edges = np.linspace(0, 1, 11)
rows = []
fig, ax = plt.subplots(figsize=(5.5, 5))
for m in exp.MODELS:
    probs, truth = [], []
    for s in range(exp.N_SEEDS):
        tr, te = train_test_split(np.arange(len(y)), test_size=exp.TEST_SIZE, stratify=y, random_state=s)
        pipe = exp.build_pipeline(m, s).fit(X.iloc[tr].astype(float), y[tr])
        probs.append(pipe.predict_proba(X.iloc[te].astype(float))[:, 1])
        truth.append(y[te])
    q, t = np.concatenate(probs), np.concatenate(truth)
    b = np.clip(np.digitize(q, edges[1:-1]), 0, 9)
    for i in range(10):
        sel = b == i
        if sel.any():
            rows.append(dict(model=m, bin_low=edges[i], bin_high=edges[i + 1], n=int(sel.sum()),
                             mean_predicted=q[sel].mean(), observed_rate=t[sel].mean()))
    d = pd.DataFrame([r for r in rows if r["model"] == m])
    ax.plot(d.mean_predicted, d.observed_rate, "o-", label=m)
ax.plot([0, 1], [0, 1], "k:", lw=1, label="perfect calibration")
for k in exp.KS:
    ax.axvline(1 / (1 + k), color="grey", lw=.6, ls="--")
ax.set_xlabel("mean predicted probability")
ax.set_ylabel("observed default rate")
ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(a.out, "reliability.png"), dpi=150)
pd.DataFrame(rows).to_csv(os.path.join(a.out, "reliability.csv"), index=False)
print("\nReliability diagram written to", a.out)
