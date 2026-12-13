#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
The Effect of Data Quality Corruption on Decision Cost in Credit Default Prediction
Experiment code (Appendix A) -- DRAFT v1, not yet run on the real data.

Data   : UCI "Default of Credit Card Clients" (Yeh, 2009), 30,000 x 23 + target.
Models : Logistic Regression (LR), Random Forest (RF), scikit-learn defaults.
Design : 10 seeds x (clean + 3 corruptions x 4 levels) x 2 models = 260 trainings.
Cost   : EC = (C_FN*FN + C_FP*FP) / N_te, with C_FP = 1, C_FN in {1, 3, 5}.

Usage (in this order)
    python kredi_bozulma_deney.py --data "default of credit card clients.xls" --check
    python kredi_bozulma_deney.py --test
    python kredi_bozulma_deney.py --data "default of credit card clients.xls" --pilot
    python kredi_bozulma_deney.py --data "default of credit card clients.xls" --full
    python kredi_bozulma_deney.py --analyze        # re-run only the analysis on results/raw_results.csv

Optional: --merge-codes  merges EDUCATION {0,5,6} -> 4 and MARRIAGE {0} -> 3 (default: keep as is).
Requires: Python 3, pandas, numpy, scipy, scikit-learn >= 1.2, matplotlib (+ xlrd for .xls files).
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ----------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------
TARGET = "default"
CAT_COLS = ["SEX", "EDUCATION", "MARRIAGE"]
FEATURES = (["LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE"]
            + ["PAY_0"] + [f"PAY_{i}" for i in range(2, 7)]
            + [f"BILL_AMT{i}" for i in range(1, 7)]
            + [f"PAY_AMT{i}" for i in range(1, 7)])
NUM_COLS = [c for c in FEATURES if c not in CAT_COLS]

CORRUPTIONS = ["missing", "inconsistent", "label"]
CORR_ID = {"none": 0, "missing": 1, "inconsistent": 2, "label": 3}
LEVELS = [0.05, 0.10, 0.20, 0.30]
MODELS = ["LR", "RF"]
KS = [1, 3, 5]            # C_FN values (C_FP = 1)
N_SEEDS = 10
TEST_SIZE = 0.30
TOLERANCE = 0.10          # hypothetical 10% limit for H4
MAX_DISCRETE = 12         # a column with 2..12 distinct values is "discrete"


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
def load_data(path, merge_codes=False):
    """Read the UCI file (.xls/.xlsx/.csv) and return a clean DataFrame with FEATURES + TARGET."""
    if path is None:
        try:
            from ucimlrepo import fetch_ucirepo
            ds = fetch_ucirepo(id=350)
            df = pd.concat([ds.data.features, ds.data.targets], axis=1)
            df.columns = list(FEATURES) + [TARGET]
        except Exception as e:
            sys.exit(f"No --data file given and ucimlrepo failed: {e}")
    elif path.lower().endswith((".xls", ".xlsx")):
        try:
            df = pd.read_excel(path, header=1)      # row 0 holds X1..X23,Y; row 1 holds the real names
        except ImportError:
            sys.exit("Reading .xls needs xlrd:  pip install xlrd   (or save the file as .csv)")
    else:
        df = pd.read_csv(path)
        if "X1" in df.columns:                      # csv saved from the UCI xls keeps the extra X1..Y row
            df = pd.read_csv(path, header=1)
    df = df.rename(columns={c: TARGET for c in df.columns if str(c).lower().startswith("default")})
    df = df.rename(columns={"PAY_1": "PAY_0"})
    df = df.drop(columns=[c for c in df.columns if str(c).upper() == "ID"], errors="ignore")
    missing = [c for c in FEATURES + [TARGET] if c not in df.columns]
    if missing:
        sys.exit(f"Missing columns in the data file: {missing}")
    df = df[FEATURES + [TARGET]].copy()
    if merge_codes:
        df["EDUCATION"] = df["EDUCATION"].replace({0: 4, 5: 4, 6: 4})
        df["MARRIAGE"] = df["MARRIAGE"].replace({0: 3})
    return df


def data_check(df):
    """Week-1 data check (fills Table 1 of the methodology)."""
    pay = [c for c in FEATURES if c.startswith("PAY_") and not c.startswith("PAY_AMT")]
    print("Records / features        :", len(df), "/", len(FEATURES))
    print("Default rate; defaults    : %.4f ; %d" % (df[TARGET].mean(), df[TARGET].sum()))
    print("Missing cells             :", int(df.isna().sum().sum()))
    print("Duplicated rows           :", int(df.duplicated().sum()))
    print("EDUCATION outside 1-4     :", int((~df["EDUCATION"].isin([1, 2, 3, 4])).sum()),
          dict(df.loc[~df["EDUCATION"].isin([1, 2, 3, 4]), "EDUCATION"].value_counts()))
    print("MARRIAGE outside 1-3      :", int((~df["MARRIAGE"].isin([1, 2, 3])).sum()),
          dict(df.loc[~df["MARRIAGE"].isin([1, 2, 3]), "MARRIAGE"].value_counts()))
    print("PAY values -2 / 0 (count) :", int((df[pay] == -2).sum().sum()), "/", int((df[pay] == 0).sum().sum()))
    print("Distinct values per column (discrete rule 2..12):")
    for c in FEATURES:
        k = df[c].nunique()
        print(f"   {c:10s} K={k:6d}  {'discrete' if 2 <= k <= MAX_DISCRETE else 'continuous'}")


# ----------------------------------------------------------------------------
# Corruption procedures (Algorithm 2)
# ----------------------------------------------------------------------------
def corrupt_missing(X, p, rng):
    """(a) MCAR: every cell is deleted independently with probability p."""
    Xv = X.copy()
    Xv[rng.random(Xv.shape) < p] = np.nan
    return Xv


def corrupt_inconsistent(X, p, rng):
    """(b) Valid but wrong values: discrete -> another observed category; continuous -> value of a random row."""
    n, d = X.shape
    Xv = X.copy()
    mask = rng.random((n, d)) < p
    for j in range(d):
        rows = np.where(mask[:, j])[0]
        if len(rows) == 0:
            continue
        col = X[:, j]
        u = np.unique(col[~np.isnan(col)])
        K = len(u)
        if 2 <= K <= MAX_DISCRETE:
            r = np.searchsorted(u, col[rows])            # rank of the original value (0-based)
            o = rng.integers(1, K, size=len(rows))        # shift 1..K-1, so the value always changes
            Xv[rows, j] = u[(r + o) % K]
        else:
            k = rng.integers(0, n, size=len(rows))        # value of a random row of the same column
            Xv[rows, j] = col[k]
    return Xv


def corrupt_label(y, p, rng):
    """(c) Symmetric label noise (NCAR): exactly round(p*n) labels are flipped."""
    yv = y.copy()
    m = int(round(p * len(yv)))
    idx = rng.choice(len(yv), size=m, replace=False)
    yv[idx] = 1 - yv[idx]
    return yv


def corrupt(c, p, X, y, rng):
    """Return corrupted copies (X~, y~). The inputs are never modified."""
    if c == "none":
        return X.copy(), y.copy()
    if c == "missing":
        return corrupt_missing(X, p, rng), y.copy()
    if c == "inconsistent":
        return corrupt_inconsistent(X, p, rng), y.copy()
    if c == "label":
        return X.copy(), corrupt_label(y, p, rng)
    raise ValueError(c)


def realized_rate(c, X, y, Xc, yc):
    """Share of cells (or labels) that really changed."""
    if c == "none":
        return 0.0
    if c == "label":
        return float(np.mean(y != yc))
    same = (X == Xc) | (np.isnan(X) & np.isnan(Xc))
    return float(1.0 - same.mean())


# ----------------------------------------------------------------------------
# Models
# ----------------------------------------------------------------------------
def build_pipeline(model, seed):
    cat = Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                    ("ohe", OneHotEncoder(handle_unknown="ignore"))])
    num_steps = [("imp", SimpleImputer(strategy="median"))]
    if model == "LR":
        num_steps.append(("sc", StandardScaler()))
    pre = ColumnTransformer([("cat", cat, CAT_COLS), ("num", Pipeline(num_steps), NUM_COLS)])
    if model == "LR":
        clf = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000, random_state=seed)
    else:
        clf = RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=-1)
    return Pipeline([("pre", pre), ("clf", clf)])


# ----------------------------------------------------------------------------
# Cost-based evaluation
# ----------------------------------------------------------------------------
def expected_cost(y_true, p_hat, k):
    """EC = (k*FN + FP)/N with the cost-optimal threshold t = 1/(1+k) (C_FP = 1)."""
    t = 1.0 / (1.0 + k)
    y_hat = (p_hat >= t).astype(int)
    fn = int(np.sum((y_hat == 0) & (y_true == 1)))
    fp = int(np.sum((y_hat == 1) & (y_true == 0)))
    return (k * fn + fp) / len(y_true)


def reference_costs(y_true, k):
    """Reference policies: flag nobody / flag everybody."""
    pi = float(np.mean(y_true))
    return k * pi, 1.0 - pi


# ----------------------------------------------------------------------------
# Experiment loop (Algorithm 1)
# ----------------------------------------------------------------------------
def run_experiment(df, seeds, corruptions, levels, out_dir, tag):
    X_all = df[FEATURES].to_numpy(dtype=float)
    y_all = df[TARGET].to_numpy(dtype=int)
    conditions = [("none", 0.0)] + [(c, p) for c in corruptions for p in levels]
    rows, t0 = [], time.time()
    total = len(seeds) * len(conditions) * len(MODELS)
    for s in seeds:
        idx_tr, idx_te = train_test_split(np.arange(len(y_all)), test_size=TEST_SIZE,
                                          stratify=y_all, random_state=s)
        X_tr, y_tr, X_te, y_te = X_all[idx_tr], y_all[idx_tr], X_all[idx_te], y_all[idx_te]
        X_te_df = pd.DataFrame(X_te, columns=FEATURES)
        for (c, p) in conditions:
            rng = np.random.default_rng(s * 10**6 + CORR_ID[c] * 10**5 + int(round(1000 * p)))
            Xc, yc = corrupt(c, p, X_tr, y_tr, rng)             # test set is never touched
            rate = realized_rate(c, X_tr, y_tr, Xc, yc)
            Xc_df = pd.DataFrame(Xc, columns=FEATURES)
            for m in MODELS:
                pipe = build_pipeline(m, s).fit(Xc_df, yc)
                p_hat = pipe.predict_proba(X_te_df)[:, 1]
                row = dict(seed=s, corruption=c, level=p, model=m, realized=rate,
                           auc=roc_auc_score(y_te, p_hat),
                           f1=f1_score(y_te, (p_hat >= 0.5).astype(int)),
                           brier=brier_score_loss(y_te, p_hat), pi_te=float(y_te.mean()))
                for k in KS:
                    row[f"ec_{k}"] = expected_cost(y_te, p_hat, k)
                    row[f"ecn_{k}"], row[f"eca_{k}"] = reference_costs(y_te, k)
                rows.append(row)
                print(f"[{len(rows):3d}/{total}] seed={s} {c:12s} p={p:.2f} {m}  "
                      f"AUC={row['auc']:.3f}  EC1={row['ec_1']:.3f}  ({time.time()-t0:.0f}s)", flush=True)
        os.makedirs(out_dir, exist_ok=True)
        pd.DataFrame(rows).to_csv(os.path.join(out_dir, f"raw_results{tag}.csv"), index=False)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# Analysis (Algorithm 3)
# ----------------------------------------------------------------------------
def summarize(df, by, col):
    """Mean and 95% t-interval over seeds (Equation 12)."""
    g = df.groupby(by)[col].agg(["mean", "std", "count"]).reset_index()
    tcrit = stats.t.ppf(0.975, (g["count"] - 1).clip(lower=1))
    se = g["std"] / np.sqrt(g["count"])
    g["lo"], g["hi"] = g["mean"] - tcrit * se, g["mean"] + tcrit * se
    return g


def to_long(raw):
    parts = []
    for k in KS:
        d = raw[["seed", "corruption", "level", "model", "realized", "auc", "f1", "brier"]].copy()
        d["k"] = k
        d["ec"], d["ec_nobody"], d["ec_all"] = raw[f"ec_{k}"], raw[f"ecn_{k}"], raw[f"eca_{k}"]
        parts.append(d)
    return pd.concat(parts, ignore_index=True)


def lmax(levels, values, tol=TOLERANCE):
    """Largest tested level such that the value is <= tol at that and at every lower level."""
    best = 0.0
    for p, v in sorted(zip(levels, values)):
        if v <= tol:
            best = p
        else:
            break
    return best


def analyze(raw, out_dir, make_figures=True):
    os.makedirs(out_dir, exist_ok=True)
    long = to_long(raw)
    long["ec_ref"] = long[["ec_nobody", "ec_all"]].min(axis=1)
    long["value_added"] = (long["ec_ref"] - long["ec"]) / long["ec_ref"]

    # clean baselines
    base = long[long.corruption == "none"].groupby(["model", "k"])[
        ["auc", "f1", "brier", "ec", "ec_nobody", "ec_all", "value_added"]].mean().reset_index()
    base.to_csv(os.path.join(out_dir, "baseline_summary.csv"), index=False)

    # summary of every condition
    summ = long.groupby(["corruption", "level", "model", "k"])[
        ["realized", "auc", "f1", "brier", "ec", "ec_nobody", "ec_all", "value_added"]].mean().reset_index()
    summ.to_csv(os.path.join(out_dir, "results_summary.csv"), index=False)

    # paired effects against the clean model of the same seed and model (Equation 11)
    clean = long[long.corruption == "none"][["seed", "model", "k", "ec"]].rename(columns={"ec": "ec0"})
    pr = long[long.corruption != "none"].merge(clean, on=["seed", "model", "k"])
    pr["delta"] = pr["ec"] - pr["ec0"]
    pr["rel"] = pr["delta"] / pr["ec0"]
    by = ["corruption", "model", "k", "level"]
    pe = summarize(pr, by, "delta").rename(columns={"mean": "delta_mean", "lo": "delta_lo", "hi": "delta_hi"})
    re = summarize(pr, by, "rel").rename(columns={"mean": "rel_mean", "lo": "rel_lo", "hi": "rel_hi"})
    paired = pe[by + ["delta_mean", "delta_lo", "delta_hi"]].merge(re[by + ["rel_mean", "rel_lo", "rel_hi"]], on=by)
    paired.to_csv(os.path.join(out_dir, "paired_effects.csv"), index=False)

    # H1: label minus missing, same model, level and cost ratio
    w = pr.pivot_table(index=["seed", "model", "k", "level"], columns="corruption", values="delta").reset_index()
    if {"label", "missing"} <= set(w.columns):
        w["d1"] = w["label"] - w["missing"]
        h1 = summarize(w, ["model", "k", "level"], "d1")
        h1["supported"] = (h1["mean"] > 0) & (h1["lo"] > 0)
        h1.to_csv(os.path.join(out_dir, "h1_label_vs_missing.csv"), index=False)

    # H2: RF minus LR under label noise
    lab = pr[pr.corruption == "label"].pivot_table(index=["seed", "k", "level"], columns="model",
                                                   values="delta").reset_index()
    if {"RF", "LR"} <= set(lab.columns):
        lab["d2"] = lab["RF"] - lab["LR"]
        h2 = summarize(lab, ["k", "level"], "d2")
        h2["supported"] = (h2["mean"] > 0) & (h2["lo"] > 0)
        h2.to_csv(os.path.join(out_dir, "h2_rf_vs_lr_label.csv"), index=False)

    # H3: Kendall tau_b between AUC (or F1) and -EC over all conditions of a seed
    trows = []
    for (s, k), sub in long.groupby(["seed", "k"]):
        for metric in ["auc", "f1"]:
            tau = stats.kendalltau(sub[metric], -sub["ec"])[0]
            trows.append(dict(seed=s, k=k, metric=metric, tau=tau))
    tau_df = pd.DataFrame(trows)
    h3 = summarize(tau_df, ["metric", "k"], "tau")
    diff = tau_df.pivot_table(index=["seed", "metric"], columns="k", values="tau").reset_index()
    if {1, 5} <= set(diff.columns):
        diff["diff"] = diff[1] - diff[5]
        dsum = summarize(diff, ["metric"], "diff")
        dsum["k"] = "tau(1:1)-tau(5:1)"
        h3 = pd.concat([h3, dsum], ignore_index=True)
    h3.to_csv(os.path.join(out_dir, "h3_kendall_tau.csv"), index=False)

    # H4: maximum tolerable corruption level
    rows = []
    for (c, m, k), g in paired.groupby(["corruption", "model", "k"]):
        rows.append(dict(corruption=c, model=m, k=k,
                         Lmax=lmax(g["level"], g["rel_mean"]),
                         Lmax_conservative=lmax(g["level"], g["rel_hi"])))
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, "tolerable_levels.csv"), index=False)

    realized = long.groupby(["corruption", "level"])["realized"].mean().reset_index()
    realized.to_csv(os.path.join(out_dir, "realized_rates.csv"), index=False)

    if make_figures:
        make_plots(summ, paired, out_dir)
    print("Analysis written to", out_dir)


def make_plots(summ, paired, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = [("ec", 1), ("ec", 3), ("ec", 5), ("auc", None), ("f1", None)]
    fig, axes = plt.subplots(len(panels), 3, figsize=(12, 13), sharex=True)
    for i, (metric, k) in enumerate(panels):
        for j, c in enumerate(CORRUPTIONS):
            ax = axes[i, j]
            for m in MODELS:
                kk = k if k is not None else KS[0]
                d = summ[(summ.model == m) & (summ.k == kk)]
                base = d[d.corruption == "none"][metric].iloc[0]
                dc = d[d.corruption == c].sort_values("level")
                ax.plot([0] + list(dc.level), [base] + list(dc[metric]), marker="o", label=m)
            ax.set_title(f"{c}: {metric.upper()}" + (f" (C_FN={k})" if k else ""))
            ax.grid(alpha=.3)
            if i == len(panels) - 1:
                ax.set_xlabel("corruption level p")
    axes[0, 0].legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "curves.png"), dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, len(KS), figsize=(13, 4), sharey=True)
    for ax, k in zip(axes, KS):
        for c in CORRUPTIONS:
            for m, ls in zip(MODELS, ["-", "--"]):
                d = paired[(paired.corruption == c) & (paired.model == m) & (paired.k == k)].sort_values("level")
                ax.errorbar(d.level, 100 * d.rel_mean, yerr=100 * (d.rel_hi - d.rel_mean), ls=ls,
                            marker="o", capsize=3, label=f"{c}-{m}")
        ax.axhline(100 * TOLERANCE, color="k", lw=.8, ls=":")
        ax.set_title(f"Relative cost increase, C_FN={k}")
        ax.set_xlabel("corruption level p")
        ax.grid(alpha=.3)
    axes[0].set_ylabel("%")
    axes[-1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "relative_increase.png"), dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------------
# Unit tests (synthetic data; no real data needed)
# ----------------------------------------------------------------------------
def run_tests():
    # 1. cost function on a hand-computed case: k=3 -> t=0.25, FN=1, FP=1, N=4 -> (3*1+1)/4 = 1.0
    y = np.array([1, 1, 0, 0])
    p = np.array([0.9, 0.1, 0.4, 0.05])
    assert abs(expected_cost(y, p, 3) - 1.0) < 1e-12
    # k=1 -> t=0.5: flagged = [1,0,0,0]; FN=1, FP=0 -> EC = 0.25 (equals the error rate)
    assert abs(expected_cost(y, p, 1) - 0.25) < 1e-12
    # reference policies: pi = 0.5 -> nobody = k*pi, all = 1-pi
    assert reference_costs(y, 3) == (1.5, 0.5)

    rng = np.random.default_rng(0)
    n, d = 20000, 6
    X = np.column_stack([rng.integers(1, 4, n), rng.integers(-2, 9, n), rng.integers(0, 2, n),
                         rng.normal(size=n), rng.exponential(size=n), rng.normal(size=n)]).astype(float)
    yy = rng.integers(0, 2, n)
    X0, y0 = X.copy(), yy.copy()

    # 2. exact label-flip rate and inputs untouched
    for p_ in [0.05, 0.3]:
        yc = corrupt_label(yy, p_, np.random.default_rng(1))
        assert int(np.sum(yc != yy)) == int(round(p_ * n))
    assert np.array_equal(yy, y0)

    # 3. realized rates of feature corruptions; inputs untouched
    Xm = corrupt_missing(X, 0.2, np.random.default_rng(2))
    assert abs(np.isnan(Xm).mean() - 0.2) < 0.01
    Xi = corrupt_inconsistent(X, 0.2, np.random.default_rng(3))
    r = realized_rate("inconsistent", X, yy, Xi, yy)
    assert 0.15 < r <= 0.21, r
    assert np.array_equal(X, X0)

    # 4. discrete columns: replacement is always a different observed value
    for j in range(3):
        ch = Xi[:, j] != X[:, j]
        assert set(np.unique(Xi[:, j])) <= set(np.unique(X[:, j]))
        assert abs(ch.mean() - 0.2) < 0.01                    # discrete: exactly the selected cells change

    # 5. imputation statistics come from the training set only
    train = pd.DataFrame({"a": [1.0, 2.0, np.nan, 100.0]})
    imp = SimpleImputer(strategy="median").fit(train)
    assert imp.statistics_[0] == 2.0
    test = pd.DataFrame({"a": [1000.0, np.nan]})
    out = imp.transform(test)
    assert out[1, 0] == 2.0                                   # test NaN is filled with the TRAIN median
    assert imp.statistics_[0] == 2.0                          # transform does not change what was learned

    # 6. lmax logic
    assert lmax([0.05, 0.1, 0.2, 0.3], [0.02, 0.08, 0.2, 0.05]) == 0.1
    assert lmax([0.05, 0.1], [0.5, 0.01]) == 0.0
    print("All unit tests passed.")


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None, help="path to the UCI file (.xls/.xlsx/.csv)")
    ap.add_argument("--out", default="results")
    ap.add_argument("--check", action="store_true", help="data check (Table 1)")
    ap.add_argument("--test", action="store_true", help="unit tests")
    ap.add_argument("--pilot", action="store_true", help="pilot: 3 corruptions at 10%% and 30%%, 2 seeds (28 trainings)")
    ap.add_argument("--full", action="store_true", help="full experiment (260 trainings) + analysis")
    ap.add_argument("--analyze", action="store_true", help="analysis of an existing raw_results.csv")
    ap.add_argument("--merge-codes", action="store_true", help="merge undocumented EDUCATION/MARRIAGE codes")
    a = ap.parse_args()

    if a.test:
        run_tests()
    if a.check or a.pilot or a.full:
        df = load_data(a.data, a.merge_codes)
        if a.check:
            data_check(df)
        if a.pilot:
            raw = run_experiment(df, seeds=[0, 1], corruptions=CORRUPTIONS, levels=[0.10, 0.30],
                                 out_dir=os.path.join(a.out, "pilot"), tag="")
            analyze(raw, os.path.join(a.out, "pilot"), make_figures=False)
        if a.full:
            raw = run_experiment(df, seeds=list(range(N_SEEDS)), corruptions=CORRUPTIONS, levels=LEVELS,
                                 out_dir=a.out, tag="")
            analyze(raw, a.out)
    if a.analyze:
        raw = pd.read_csv(os.path.join(a.out, "raw_results.csv"))
        analyze(raw, a.out)
    if not (a.check or a.test or a.pilot or a.full or a.analyze):
        ap.print_help()


if __name__ == "__main__":
    main()
