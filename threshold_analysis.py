#!/usr/bin/env python3
"""Exploratory analysis, added after the full experiment: noise-corrected threshold under label noise.

Standard threshold : t = 1/(1+k)
Corrected          : t_adj = p + (1 - 2p) * t      (assumes the noise rate p is known)
Cost increase over clean = threshold part (EC_std - EC_adj) + remaining part (EC_adj - EC_clean)

Put this file next to credit_corruption_experiment.py and run:
    python -u esik_analizi.py --data "default of credit card clients.xls"
"""
import argparse, os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import credit_corruption_experiment as exp

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--out", default="results")
a = ap.parse_args()

df = exp.load_data(a.data)
X = df[exp.FEATURES].to_numpy(dtype=float)
y = df[exp.TARGET].to_numpy(dtype=int)
rows = []
for s in range(exp.N_SEEDS):
    tr, te = train_test_split(np.arange(len(y)), test_size=exp.TEST_SIZE, stratify=y, random_state=s)
    X_te = pd.DataFrame(X[te], columns=exp.FEATURES)
    for c, p in [("none", 0.0)] + [("label", p) for p in exp.LEVELS]:
        # same generator seed as the main experiment, so the corrupted data are identical
        rng = np.random.default_rng(s * 10**6 + exp.CORR_ID[c] * 10**5 + int(round(1000 * p)))
        Xc, yc = exp.corrupt(c, p, X[tr], y[tr], rng)
        for m in exp.MODELS:
            pipe = exp.build_pipeline(m, s).fit(pd.DataFrame(Xc, columns=exp.FEATURES), yc)
            q = pipe.predict_proba(X_te)[:, 1]
            for k in exp.KS:
                t = 1.0 / (1.0 + k)
                res = {}
                for name, thr in [("std", t), ("adj", p + (1 - 2 * p) * t)]:
                    flag = q >= thr
                    fn, fp = np.sum(~flag & (y[te] == 1)), np.sum(flag & (y[te] == 0))
                    res[f"ec_{name}"] = (k * fn + fp) / len(te)
                    res[f"flagged_{name}"] = flag.mean()
                rows.append(dict(seed=s, level=p, model=m, k=k, **res))
        print(f"seed={s} p={p:.2f} done", flush=True)

r = pd.DataFrame(rows)

# check: the standard-threshold costs must equal those of the main experiment
main_file = os.path.join(a.out, "raw_results.csv")
if os.path.exists(main_file):
    raw = pd.read_csv(main_file)
    raw = raw[raw.corruption.isin(["none", "label"])]
    old = pd.concat([raw[["seed", "level", "model"]].assign(k=k, ec_main=raw[f"ec_{k}"]) for k in exp.KS])
    chk = r.merge(old, on=["seed", "level", "model", "k"])
    gap = (chk.ec_std - chk.ec_main).abs().max()
    print(f"Check against main experiment: {len(chk)}/{len(r)} rows matched, largest difference = {gap:.6f}")
else:
    print("raw_results.csv not found, no check against the main experiment.")

clean = r[r.level == 0][["seed", "model", "k", "ec_std"]].rename(columns={"ec_std": "ec_clean"})
r = r.merge(clean, on=["seed", "model", "k"])
r["total_increase"] = r.ec_std - r.ec_clean
r["threshold_part"] = r.ec_std - r.ec_adj
r["remaining_part"] = r.ec_adj - r.ec_clean

keys = ["model", "k", "level"]
out = r.groupby(keys)[["ec_clean", "ec_std", "ec_adj", "flagged_std", "flagged_adj"]].mean().reset_index()
for col in ["total_increase", "threshold_part", "remaining_part"]:
    g = exp.summarize(r, keys, col).rename(columns={"mean": col, "lo": col + "_lo", "hi": col + "_hi"})
    out = out.merge(g[keys + [col, col + "_lo", col + "_hi"]], on=keys)
os.makedirs(a.out, exist_ok=True)
r.to_csv(os.path.join(a.out, "threshold_raw.csv"), index=False)
out.to_csv(os.path.join(a.out, "threshold_analysis.csv"), index=False)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, axes = plt.subplots(1, len(exp.KS), figsize=(13, 4))
for ax, k in zip(axes, exp.KS):
    for m, color in zip(exp.MODELS, ["C0", "C1"]):
        d = out[(out.model == m) & (out.k == k)].sort_values("level")
        ax.plot(d.level, d.ec_std, "o-", color=color, label=f"{m} standard")
        ax.plot(d.level, d.ec_adj, "s--", color=color, label=f"{m} corrected")
    ax.set_title(f"Label noise, C_FN={k}")
    ax.set_xlabel("noise level p")
    ax.grid(alpha=.3)
axes[0].set_ylabel("expected cost")
axes[0].legend()
fig.tight_layout()
fig.savefig(os.path.join(a.out, "threshold_analysis.png"), dpi=150)
print(out[keys + ["ec_clean", "ec_std", "ec_adj"]].round(4).to_string(index=False))
print("Written to", a.out)
