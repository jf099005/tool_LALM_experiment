"""Second-stage analysis on table.pkl from analyze_tool_usefulness.py.

A) Conditional prediction: only items where a tool CAN help, so the audio features are not just
   re-detecting "hard item" (which the original UQ run already tells us):
     A1  p_true_orig <= 0.8           label useful (dP >= 0.2 & correct after the tool)
     A2  original answer wrong        label fixed  (correct after the tool)
B) Tool-choice policy: tools were drawn at random per item, so per-tool models of
   P(label | audio) can be evaluated off-policy. Cross-fitted: train per-tool models on 4/5 of the
   items, recommend argmax-tool for the held-out items, and measure the label rate on the held-out
   items whose randomly applied tool equals the recommendation (unbiased value of the policy).
   Compared with a random tool and with always using the best single tool.

    python tool_selection/conditional_and_policy.py --table table.pkl --out_dir OUT
"""
import argparse
import os
import warnings

# Single-threaded models, tools run in parallel processes: OpenMP in HistGradientBoosting is ~9x
# SLOWER than one thread on these small (hundreds of rows) per-tool sets.
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
import pandas as pd
from scipy.stats import mannwhitneyu
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

QUALITY = ["denoise", "clipping", "super_resolution", "amplitude_normalize", "loudness_normalize",
           "spectral_normalize", "pre_emphasis", "trim_silence", "remove_dc_offset"]
CONTENT = ["pitch_shift", "time_stretch", "human_voice_enhance", "extract_target", "remove_target"]
NON_AUDIO = {"p_true_orig", "p_true_tool", "dP", "correct_orig", "correct_tool", "correct_orig_i",
             "useful", "fixed", "harmful", "duration_s"}


def bh(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p)
    q = np.empty(n); q[o] = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    return np.minimum(q, 1)


def logreg():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(C=0.05, class_weight="balanced", max_iter=3000))


def gbm(seed=0):
    return HistGradientBoostingClassifier(max_iter=150, learning_rate=0.05, max_leaf_nodes=8, min_samples_leaf=25,
                                          l2_regularization=1.0, class_weight="balanced", random_state=seed)


def cv_auc(X, y, make, repeats=3):
    if y.sum() < 15 or (len(y) - y.sum()) < 15:
        return np.nan, np.nan
    aucs = []
    for r in range(repeats):
        oof = np.zeros(len(y))
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=r).split(X, y):
            oof[te] = make().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        aucs.append(roc_auc_score(y, oof))
    return float(np.mean(aucs)), float(np.std(aucs))


def conditional(df, audio, cond_name, cond, label, out_dir):
    print(f"\n===== {cond_name}: label={label}")
    print(f"{'tool':22s}{'n':>6s}{'pos':>5s}{'rate':>7s}{'M0 pT':>8s}{'M1 lr':>8s}{'M1 gbm':>8s}{'M2 gbm':>8s}  sig  top features (AUC)")
    subs = [(tool, df[(df["tool"] == tool) & cond(df)]) for tool in QUALITY + CONTENT]
    out = Parallel(n_jobs=min(14, os.cpu_count()))(
        delayed(conditional_tool)(tool, s, audio, cond_name, label) for tool, s in subs if len(s) >= 40)
    rows, uni = [], []
    for row, u, line in out:
        print(line)
        rows.append(row)
        if len(u):
            uni.append(u)
    if uni:
        pd.concat(uni).to_csv(f"{out_dir}/cond_univariate_{cond_name}.csv", index=False)
    return pd.DataFrame(rows)


def conditional_tool(tool, s, audio, cond_name, label):
    y = s[label].to_numpy()
    if True:
        x_feats = [c for c in s.columns if c.startswith("x_") and s[c].notna().any()]
        feats = audio + x_feats
        u = []
        for f in feats:
            x = s[f].to_numpy(float); ok = np.isfinite(x)
            if ok.sum() < 30 or np.nanstd(x) == 0 or y[ok].sum() < 5 or y[ok].sum() == ok.sum():
                continue
            u.append((f, roc_auc_score(y[ok], x[ok]), mannwhitneyu(x[ok][y[ok] == 1], x[ok][y[ok] == 0]).pvalue,
                      np.nanmedian(x[ok][y[ok] == 1]), np.nanmedian(x[ok][y[ok] == 0])))
        u = pd.DataFrame(u, columns=["feature", "auc", "p", "median_pos", "median_neg"])
        if len(u):
            u["q"] = bh(u["p"]); u["dev"] = (u["auc"] - 0.5).abs(); u = u.sort_values("dev", ascending=False)
            u.insert(0, "tool", tool)
        m0 = cv_auc(s[["p_true_orig"]].to_numpy(float), y, logreg)
        m1l = cv_auc(s[feats].to_numpy(float), y, logreg)
        m1g = cv_auc(s[feats].to_numpy(float), y, gbm)
        m2g = cv_auc(s[feats + ["p_true_orig"]].to_numpy(float), y, gbm)
        nsig = int((u["q"] < 0.05).sum()) if len(u) else 0
        top = ", ".join(f"{r.feature}({r.auc:.2f})" for r in u.head(3).itertuples()) if len(u) else ""
        line = (f"{tool:22s}{len(s):6d}{int(y.sum()):5d}{y.mean():7.1%}{m0[0]:8.3f}{m1l[0]:8.3f}{m1g[0]:8.3f}"
                f"{m2g[0]:8.3f}  {nsig:3d}  {top}")
        row = {"cond": cond_name, "label": label, "tool": tool, "n": len(s), "pos": int(y.sum()),
               "rate": y.mean(), "M0_ptrue": m0[0], "M1_logreg": m1l[0], "M1_logreg_sd": m1l[1],
               "M1_gbm": m1g[0], "M1_gbm_sd": m1g[1], "M2_gbm": m2g[0], "n_sig_q05": nsig, "top": top}
        return row, u, line


def policy(df, audio, cond_name, cond, label, tools, out_dir, make=logreg, seeds=(0, 1, 2)):
    """Off-policy value of 'apply the tool with the highest predicted P(label | audio)'."""
    s = df[cond(df) & df["tool"].isin(tools)].copy()
    feats = audio
    X = s[feats].to_numpy(float); y = s[label].to_numpy(); t = s["tool"].to_numpy()
    rate_by_tool = s.groupby("tool")[label].mean()
    res = []
    for seed in seeds:
        rng_folds = StratifiedKFold(5, shuffle=True, random_state=seed)
        match_y, match_n, pred_best = [], 0, []
        strat = pd.factorize(pd.Series(t) + "_" + pd.Series(y).astype(str))[0]
        for tr, te in rng_folds.split(X, strat):
            scores = np.full((len(te), len(tools)), np.nan)
            best_tool_tr = s.iloc[tr].groupby("tool")[label].mean().idxmax()
            for k, tool in enumerate(tools):
                m = tr[t[tr] == tool]
                if y[m].sum() < 8:
                    scores[:, k] = y[m].mean()  # too few positives: constant = tool base rate
                    continue
                model = make().fit(X[m], y[m])
                # calibrate the balanced-weight scores back to probabilities: rank-preserving rescale
                p = model.predict_proba(X[te])[:, 1]
                p_tr = model.predict_proba(X[m])[:, 1]
                scores[:, k] = p / max(p_tr.mean(), 1e-9) * y[m].mean()
            rec = np.array(tools)[np.nanargmax(scores, axis=1)]
            hit = rec == t[te]
            match_y.extend(y[te][hit]); match_n += hit.sum()
            pred_best.extend(y[te][t[te] == best_tool_tr])
        res.append((np.mean(match_y), match_n, np.mean(pred_best)))
    val = np.mean([r[0] for r in res]); n_match = np.mean([r[1] for r in res]); best = np.mean([r[2] for r in res])
    rand = s[label].mean()
    print(f"\n----- policy [{cond_name}] label={label}, tools={len(tools)}, items={len(s)}")
    print(f"random tool           : {rand:.4f}")
    print(f"best single tool      : {best:.4f}   ({rate_by_tool.idxmax()} overall {rate_by_tool.max():.4f})")
    print(f"audio-feature policy  : {val:.4f}   (evaluated on {n_match:.0f} items where the random tool matched; "
          f"per seed {[round(r[0], 4) for r in res]})")
    print(f"  -> x{val / max(rand, 1e-9):.2f} vs random, x{val / max(best, 1e-9):.2f} vs best single tool")
    return {"cond": cond_name, "label": label, "n_tools": len(tools), "items": len(s), "random": rand,
            "best_single": best, "policy": val, "n_matched": n_match}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", required=True)
    ap.add_argument("--out_dir", required=True)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    df = pd.read_pickle(a.table)
    audio = [c for c in df.columns if df[c].dtype.kind in "fi" and c not in NON_AUDIO
             and not c.startswith("param_") and not c.startswith("x_") and c not in ("channels",)]
    print(f"{len(df)} items, {len(audio)} audio features")

    conds = {
        "A1_headroom_ptrue<=0.8": (lambda d: d["p_true_orig"] <= 0.8, "useful"),
        "A2_orig_wrong": (lambda d: ~d["correct_orig"], "fixed"),
    }
    tabs = [conditional(df, audio, n, c, lab, a.out_dir) for n, (c, lab) in conds.items()]
    pd.concat(tabs).to_csv(f"{a.out_dir}/conditional_summary.csv", index=False)

    pol = []
    for n, (c, lab) in conds.items():
        pol.append(policy(df, audio, n, c, lab, QUALITY, a.out_dir))
        pol.append(policy(df, audio, n, c, lab, QUALITY + CONTENT, a.out_dir))
    pd.DataFrame(pol).to_csv(f"{a.out_dir}/policy_summary.csv", index=False)


if __name__ == "__main__":
    main()
