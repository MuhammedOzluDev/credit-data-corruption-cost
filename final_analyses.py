#!/usr/bin/env python3
"""Final extra analyses, added after the advisor's review (December 2026).

Put this file next to credit_corruption_experiment.py and run:
    python -u final_analyses.py --data "default of credit card clients.xls" --main results --out results_final

Outputs (in --out):
  flag_rates.csv        share of test customers flagged at the standard threshold, per condition  (A.2)
  oracle_estimated.csv  label noise: standard / corrected(true p) / corrected(estimated p) / oracle threshold (C.1, C.2)
  nadeau_bengio.csv     Delta intervals with and without the Nadeau-Bengio correction              (C.3)
  nb_h1.csv, nb_h2.csv  H1 and H2 recounted with the corrected intervals                           (C.3)
  curves.png, relative_increase.png   figures with "inaccurate" instead of "inconsistent"          (A.3)
Add --skip-training to run only the parts that need raw_results.csv (C.3 and the figures).
"""
import argparse
import os
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import train_test_split
import credit_corruption_experiment as exp

ap = argparse.ArgumentParser()
ap.add_argument("--data", default=None)
ap.add_argument("--main", default="results", help="folder holding raw_results.csv of the main experiment")
ap.add_argument("--out", default="results_final")
ap.add_argument("--skip-training", action="store_true")
ap.add_argument("--audit", type=int, default=500, help="size of the audited training sample used to estimate p")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
NAME = {"missing": "missing", "inconsistent": "inaccurate", "label": "label noise"}

# --------------------------------------------------------------------------
# Part 1 (needs the data): flag rates, oracle threshold, estimated noise rate
# --------------------------------------------------------------------------
if not a.skip_training:
    df = exp.load_data(a.data)
    X = df[exp.FEATURES].to_numpy(dtype=float)
    y = df[exp.TARGET].to_numpy(dtype=int)
    grid = np.linspace(0.01, 0.99, 99)
    rows = []
    conditions = [("none", 0.0)] + [(c, p) for c in exp.CORRUPTIONS for p in exp.LEVELS]
    for s in range(exp.N_SEEDS):
        tr, te = train_test_split(np.arange(len(y)), test_size=exp.TEST_SIZE, stratify=y, random_state=s)
        X_te = pd.DataFrame(X[te], columns=exp.FEATURES)
        y_te = y[te]
        for c, p in conditions:
            rng = np.random.default_rng(s * 10**6 + exp.CORR_ID[c] * 10**5 + int(round(1000 * p)))  # same data as main run
            Xc, yc = exp.corrupt(c, p, X[tr], y[tr], rng)
            # estimated noise rate from a small audited sample (true labels known for `audit` rows)
            aud = np.random.default_rng(10**7 + s).choice(len(yc), size=a.audit, replace=False)
            p_hat = float(np.mean(yc[aud] != y[tr][aud])) if c == "label" else 0.0
            for m in exp.MODELS:
                q = exp.build_pipeline(m, s).fit(pd.DataFrame(Xc, columns=exp.FEATURES), yc) \
                    .predict_proba(X_te)[:, 1]
                for k in exp.KS:
                    t = 1.0 / (1.0 + k)

                    def cost(thr):
                        f = q >= thr
                        return (k * np.sum(~f & (y_te == 1)) + np.sum(f & (y_te == 0))) / len(y_te)
                    ec_std = cost(t)
                    r = dict(seed=s, corruption=c, level=p, model=m, k=k, flag_std=float((q >= t).mean()),
                             mean_prob=float(q.mean()), ec_std=ec_std)
                    if c == "label":
                        r["p_hat"] = p_hat
                        r["ec_adj_true_p"] = cost(p + (1 - 2 * p) * t)
                        r["ec_adj_est_p"] = cost(p_hat + (1 - 2 * p_hat) * t)
                    costs = np.array([cost(g) for g in grid])
                    r["ec_oracle"], r["t_oracle"] = float(costs.min()), float(grid[costs.argmin()])
                    rows.append(r)
            print(f"seed={s} {c} p={p:.2f} done", flush=True)
    R = pd.DataFrame(rows)

    # check against the main experiment
    mf = os.path.join(a.main, "raw_results.csv")
    raw = pd.read_csv(mf) if os.path.exists(mf) else None
    if raw is not None:
        old = pd.concat([raw[["seed", "corruption", "level", "model"]].assign(k=k, ec_main=raw[f"ec_{k}"]) for k in exp.KS])
        chk = R.merge(old, on=["seed", "corruption", "level", "model", "k"])
        print(f"Check: {len(chk)}/{len(R)} rows matched, largest difference to main run = "
              f"{(chk.ec_std - chk.ec_main).abs().max():.6f}")

    g = R.groupby(["corruption", "level", "model", "k"])
    fr = g[["flag_std", "mean_prob"]].mean().reset_index()
    fr["corruption"] = fr["corruption"].map(lambda v: NAME.get(v, v))
    fr.round(3).to_csv(os.path.join(a.out, "flag_rates.csv"), index=False)
    print("\n=== Flag rate at the standard threshold (share of test customers flagged) ===")
    print(fr.pivot_table(index=["corruption", "level", "model"], columns="k", values="flag_std").round(3).to_string())

    L = R[R.corruption.isin(["none", "label"])]
    clean = L[L.corruption == "none"].set_index(["seed", "model", "k"])["ec_std"]
    out = []
    for (p, m, k), d in L[L.corruption == "label"].groupby(["level", "model", "k"]):
        d = d.set_index("seed")
        ec0 = clean.xs((m, k), level=("model", "k")).reindex(d.index)
        row = dict(level=p, model=m, k=k, ec_clean=ec0.mean(), ec_std=d.ec_std.mean(),
                   ec_adj_true_p=d.ec_adj_true_p.mean(), ec_adj_est_p=d.ec_adj_est_p.mean(),
                   ec_oracle=d.ec_oracle.mean(), p_hat_mean=d.p_hat.mean(), t_oracle=d.t_oracle.mean())
        den = (d.ec_std - ec0).mean()
        for nm in ["adj_true_p", "adj_est_p", "oracle"]:
            row[f"recovered_{nm}"] = (d.ec_std - d[f"ec_{nm}"]).mean() / den if den > 0 else np.nan
        out.append(row)
    O = pd.DataFrame(out)
    O.round(3).to_csv(os.path.join(a.out, "oracle_estimated.csv"), index=False)
    print("\n=== Label noise: share of the cost increase removed by each threshold ===")
    print(O[["level", "model", "k", "ec_clean", "ec_std", "ec_adj_true_p", "ec_adj_est_p", "ec_oracle",
             "p_hat_mean", "recovered_adj_true_p", "recovered_adj_est_p", "recovered_oracle"]].round(3).to_string(index=False))

# --------------------------------------------------------------------------
# Part 2 (needs raw_results.csv only): Nadeau-Bengio corrected intervals
# --------------------------------------------------------------------------
raw = pd.read_csv(os.path.join(a.main, "raw_results.csv"))
n = raw.seed.nunique()
ratio = exp.TEST_SIZE / (1 - exp.TEST_SIZE)                      # n_test / n_train = 3/7
infl = np.sqrt(1 + ratio * n) if n else 1.0                    # SE factor relative to the naive SE (about 2.3)
tcrit = stats.t.ppf(0.975, n - 1)
print(f"\nNadeau-Bengio: n={n}, n_te/n_tr={ratio:.3f}, SE inflation factor = {infl:.2f}")


def interval(d):
    m, sd = d.mean(), d.std(ddof=1)
    se, se_nb = sd / np.sqrt(len(d)), sd * np.sqrt(1 / len(d) + ratio)
    return m, m - tcrit * se, m + tcrit * se, m - tcrit * se_nb, m + tcrit * se_nb


def excl(lo, hi):
    return bool(lo > 0 or hi < 0)


long = exp.to_long(raw)
piv = long.pivot_table(index=["seed", "model", "k", "corruption", "level"], values="ec").ec
clean = piv.xs("none", level="corruption").droplevel("level")
rows = []
for (m, k, c, p), d in long[long.corruption != "none"].groupby(["model", "k", "corruption", "level"]):
    d = d.set_index("seed").ec
    delta = d - clean.xs((m, k), level=("model", "k")).reindex(d.index)
    mean, lo, hi, lo_nb, hi_nb = interval(delta)
    rows.append(dict(model=m, k=k, corruption=NAME[c], level=p, delta=mean, lo=lo, hi=hi, lo_nb=lo_nb, hi_nb=hi_nb,
                     excludes_0_naive=excl(lo, hi), excludes_0_nb=excl(lo_nb, hi_nb)))
NB = pd.DataFrame(rows)
NB.round(4).to_csv(os.path.join(a.out, "nadeau_bengio.csv"), index=False)
print("Delta intervals that exclude 0: naive %d of %d, corrected %d of %d"
      % (NB.excludes_0_naive.sum(), len(NB), NB.excludes_0_nb.sum(), len(NB)))

def delta_series(m, k, c, p):
    d = long[(long.model == m) & (long.k == k) & (long.corruption == c) & (long.level == p)].set_index("seed").ec
    return d - clean.xs((m, k), level=("model", "k")).reindex(d.index)

h1, h2 = [], []
for m in exp.MODELS:
    for k in exp.KS:
        for p in exp.LEVELS:
            diff = delta_series(m, k, "label", p) - delta_series(m, k, "missing", p)          # H1: label minus missing
            mean, lo, hi, lo_nb, hi_nb = interval(diff)
            h1.append(dict(model=m, k=k, level=p, diff=mean, lo=lo, hi=hi, lo_nb=lo_nb, hi_nb=hi_nb,
                           supported_naive=lo > 0, supported_nb=lo_nb > 0))
for k in exp.KS:
    for p in exp.LEVELS:
        diff = delta_series("RF", k, "label", p) - delta_series("LR", k, "label", p)          # H2: RF minus LR
        mean, lo, hi, lo_nb, hi_nb = interval(diff)
        h2.append(dict(k=k, level=p, diff=mean, lo=lo, hi=hi, lo_nb=lo_nb, hi_nb=hi_nb,
                       supported_naive=lo > 0, supported_nb=lo_nb > 0))
H1, H2 = pd.DataFrame(h1), pd.DataFrame(h2)
H1.round(4).to_csv(os.path.join(a.out, "nb_h1.csv"), index=False)
H2.round(4).to_csv(os.path.join(a.out, "nb_h2.csv"), index=False)
print(f"H1 (label > missing): naive {H1.supported_naive.sum()}/{len(H1)}, corrected {H1.supported_nb.sum()}/{len(H1)}")
print(f"H2 (RF > LR, label)  : naive {H2.supported_naive.sum()}/{len(H2)}, corrected {H2.supported_nb.sum()}/{len(H2)}")
print(H2.round(3).to_string(index=False))

# --------------------------------------------------------------------------
# Part 3: figures with "inaccurate" instead of "inconsistent"
# --------------------------------------------------------------------------
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

base = raw[raw.corruption == "none"]
panels = [("ec_1", "EC (1:1)"), ("ec_3", "EC (3:1)"), ("ec_5", "EC (5:1)"), ("auc", "AUC"), ("f1", "F1")]
fig, axes = plt.subplots(len(panels), 3, figsize=(12, 13), sharex=True, sharey="row")
for i, (col, lab) in enumerate(panels):
    for j, c in enumerate(exp.CORRUPTIONS):
        ax = axes[i, j]
        for m in exp.MODELS:
            b = base[base.model == m][col].mean()
            d = raw[(raw.corruption == c) & (raw.model == m)].groupby("level")[col].mean()
            ax.plot([0] + list(d.index), [b] + list(d.values), marker="o", label=m)
        ax.set_title(f"{NAME[c].capitalize()}: {lab}")
        ax.grid(alpha=.3)
        ax.set_ylabel(lab)
        if i == len(panels) - 1:
            ax.set_xlabel("Corruption level p")
axes[0, 0].legend()
fig.tight_layout()
fig.savefig(os.path.join(a.out, "curves.png"), dpi=200)
plt.close(fig)

fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
for ax, k in zip(axes, exp.KS):
    for c in exp.CORRUPTIONS:
        for m, ls in zip(exp.MODELS, ["-", "--"]):
            d = NB[(NB.model == m) & (NB.k == k) & (NB.corruption == NAME[c])].sort_values("level")
            e0 = base[base.model == m][f"ec_{k}"].mean()
            ax.errorbar(d.level, 100 * d.delta / e0, yerr=100 * (d.hi - d.delta) / e0, ls=ls, marker="o",
                        capsize=3, label=f"{NAME[c]} - {m}")
    ax.axhline(100 * exp.TOLERANCE, color="k", lw=.8, ls=":")
    ax.set_title(f"Relative increase in expected cost ({k}:1)")
    ax.set_xlabel("Corruption level p")
    ax.grid(alpha=.3)
axes[0].set_ylabel("Relative increase (%)")
axes[-1].legend(fontsize=7)
fig.tight_layout()
fig.savefig(os.path.join(a.out, "relative_increase.png"), dpi=200)
print("\nDone. Files are in", a.out)
