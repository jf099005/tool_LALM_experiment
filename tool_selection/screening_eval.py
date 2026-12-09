"""How many UQ runs can data generation skip? Score every generated (item, tool) variant with cheap
signals and run UQ only on the top k%; report the share of useful variants kept (recall@k).

Cheap signals, in order of cost:
  S0  tool identity                        free
  S1  original P(True) + correctness       one UQ run per ORIGINAL clip (shared by all its variants)
  S2  + change magnitude original->tool    one signal-tool run, no model (pair_change_features.py)
  S3  + audio features of the original     (extract_audio_features.py)
Pooled over tools (one-hot tool), 5-fold CV, gradient boosting.

    python tool_selection/screening_eval.py --table table_with_changed.pkl --pair pair_change.pkl --out_dir OUT
"""
import argparse
import os
import warnings

os.environ["OMP_NUM_THREADS"] = "4"

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.metrics import average_precision_score, roc_auc_score  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402

warnings.filterwarnings("ignore")
QUALITY = ["denoise", "clipping", "super_resolution", "amplitude_normalize", "loudness_normalize",
           "spectral_normalize", "pre_emphasis", "trim_silence", "remove_dc_offset"]
PAIR = ["d_logmel_mean", "d_spec_shape", "d_logmel_std", "d_mfcc_mean", "d_mfcc_std", "d_rms_db", "dur_ratio",
        "d_aligned_logmel", "corr_envelope", "identical"]
NON_AUDIO = {"p_true_orig", "p_true_tool", "dP", "correct_orig", "correct_tool", "correct_orig_i", "useful",
             "fixed", "harmful", "changed", "absdP"}


def oof_scores(X, y, seed=0):
    oof = np.zeros(len(y))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
        m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=40,
                                           l2_regularization=1.0, random_state=seed).fit(X[tr], y[tr])
        oof[te] = m.predict_proba(X[te])[:, 1]
    return oof


def recall_at(y, s, k):
    n = max(1, int(round(len(y) * k)))
    return y[np.argsort(-s)[:n]].sum() / max(y.sum(), 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", required=True)
    ap.add_argument("--pair", required=True)
    ap.add_argument("--out_dir", required=True)
    a = ap.parse_args()
    df = pd.read_pickle(a.table).join(pd.read_pickle(a.pair)[PAIR], how="inner")
    audio = [c for c in df.columns if df[c].dtype.kind in "fi" and c not in NON_AUDIO and c not in PAIR
             and not c.startswith(("param_", "x_")) and c != "channels"]
    tool_oh = pd.get_dummies(df["tool"], prefix="tool").astype(float)
    df = df.join(tool_oh)
    toolc = list(tool_oh.columns)

    # 1) does the change magnitude track the model's reaction (within each tool)?
    print("Spearman of change magnitude with |dP| and with 'answer changed', within tool:")
    print(f"{'tool':22s}" + "".join(f"{c[:14]:>16s}" for c in ["d_logmel_mean", "d_spec_shape", "d_mfcc_mean", "d_aligned_logmel"]))
    rows = []
    for tool, s in df.groupby("tool"):
        line, row = f"{tool:22s}", {"tool": tool}
        for c in ["d_logmel_mean", "d_spec_shape", "d_mfcc_mean", "d_aligned_logmel"]:
            if s[c].notna().sum() > 50 and s[c].std() > 0:
                r = spearmanr(s[c], s["absdP"], nan_policy="omit")[0]
                rc = spearmanr(s[c], s["changed"], nan_policy="omit")[0]
                line += f"{r:+8.3f}/{rc:+6.3f} "
                row[f"{c}_rho_absdP"] = r; row[f"{c}_rho_changed"] = rc
            else:
                line += f"{'-':>16s}"
        print(line)
        rows.append(row)
    pd.DataFrame(rows).to_csv(f"{a.out_dir}/change_vs_reaction.csv", index=False)

    # 2) screening: score variants, keep top k%, how many useful ones survive?
    sets = {
        "S0 tool only": toolc,
        "S1 tool + orig UQ": toolc + ["p_true_orig", "correct_orig_i"],
        "S2 + change magnitude": toolc + ["p_true_orig", "correct_orig_i"] + PAIR,
        "S3 + original audio feats": toolc + ["p_true_orig", "correct_orig_i"] + PAIR + audio,
        "(audio + change, no UQ)": toolc + PAIR + audio,
    }
    out = []
    for scope, sub in [("all 14 tools", df), ("quality tools", df[df["tool"].isin(QUALITY)])]:
        for label in ["useful", "fixed"]:
            y = sub[label].to_numpy()
            print(f"\n== screening [{scope}] label={label}: {len(sub)} variants, {int(y.sum())} positive ({y.mean():.2%})")
            print(f"{'scores':30s}{'AUC':>7s}{'AP':>7s}   recall of positives when running UQ on top  5% / 10% / 20% / 30%")
            for name, cols in sets.items():
                s = np.mean([oof_scores(sub[cols].to_numpy(float), y, seed) for seed in (0, 1)], axis=0)
                rec = [recall_at(y, s, k) for k in (0.05, 0.10, 0.20, 0.30)]
                auc, ap_ = roc_auc_score(y, s), average_precision_score(y, s)
                print(f"{name:30s}{auc:7.3f}{ap_:7.3f}   " + "  ".join(f"{r:6.1%}" for r in rec))
                out.append({"scope": scope, "label": label, "scores": name, "auc": auc, "ap": ap_,
                            "base": y.mean(), "rec5": rec[0], "rec10": rec[1], "rec20": rec[2], "rec30": rec[3]})
    pd.DataFrame(out).to_csv(f"{a.out_dir}/screening.csv", index=False)


if __name__ == "__main__":
    main()
