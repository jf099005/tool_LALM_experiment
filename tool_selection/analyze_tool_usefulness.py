"""Can signal features of the ORIGINAL audio predict whether a tool will help (and with which
parameters), so data generation can pick tools instead of applying them at random?

Inputs: a paired Qwen3 UQ run (original + tool-applied results), the dataset manifest (tool and
parameters per item) and the features from extract_audio_features.py. Each item has one tool.

Labels per item (within its tool):
    useful   dP(True) >= --useful_dp AND correct after the tool   (main label)
    fixed    wrong on the original audio, correct after the tool (F->T)
    harmful  correct on the original, wrong after the tool        (T->F)

Per tool: univariate AUC / Spearman of every feature (BH-FDR within tool), cross-validated models
(M0 = original P(True) + original correctness only, which data generation already has;
M1 = audio features only; M2 = both), lift of the top-scored 10% / 20%, and for parametric tools
the useful rate per parameter value plus which features predict the parameter that worked.

    python tool_selection/analyze_tool_usefulness.py --run_dir RUN --manifest manifest.json \
        --subset original_subset.json --features features.pkl --out_dir OUT
"""
import argparse
import glob
import json
import os
import warnings
from collections import OrderedDict

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, mannwhitneyu, spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

CONTENT_TOOLS = {"extract_target", "remove_target", "human_voice_enhance", "pitch_shift", "time_stretch"}
TOOL_ORDER = ["denoise", "clipping", "super_resolution", "amplitude_normalize", "loudness_normalize",
              "spectral_normalize", "pre_emphasis", "trim_silence", "remove_dc_offset",
              "pitch_shift", "time_stretch", "human_voice_enhance", "extract_target", "remove_target"]
UQ_COLS = ["p_true_orig", "correct_orig_i"]


def ts_seconds(s):
    h, m, sec = s.split(":")
    return int(h) * 3600 + int(m) * 60 + float(sec)


def load_run(run_dir):
    out = {}
    for side in ("original", "tool_applied"):
        (p,) = glob.glob(f"{run_dir}/*_{side}_uq_results_no_tool_chain_results.json")
        out[side] = {r["id"]: r for r in json.load(open(p))}
    return out


def build_table(a):
    run = load_run(a.run_dir)
    man = {r["id"]: r["tool_chain"][0] for r in json.load(open(a.manifest))}
    sub = {r["id"]: r for r in json.load(open(a.subset))}
    rows = []
    for i, t in man.items():
        o, ta = run["original"].get(i), run["tool_applied"].get(i)
        if o is None or ta is None:
            continue
        po, pt = o["uncertainty"].get("p_true"), ta["uncertainty"].get("p_true")
        if po is None or pt is None:
            continue
        r = {"id": i, "tool": t["tool"], "p_true_orig": po, "p_true_tool": pt, "dP": pt - po,
             "correct_orig": bool(o["correct"]), "correct_tool": bool(ta["correct"]),
             "question_type": sub.get(i, {}).get("question_type", "?"), "source": i.split("_")[0]}
        for k, v in (t.get("parameters") or {}).items():
            if k in ("audio_begin", "audio_end"):
                continue
            r[f"param_{k}"] = v
        if t["tool"] in ("clipping", "trim_silence"):
            r["param_audio_end_s"] = ts_seconds(t["parameters"]["audio_end"])
        rows.append(r)
    df = pd.DataFrame(rows).set_index("id")
    df["correct_orig_i"] = df["correct_orig"].astype(int)
    df["useful"] = ((df["dP"] >= a.useful_dp) & df["correct_tool"]).astype(int)
    df["fixed"] = (~df["correct_orig"] & df["correct_tool"]).astype(int)
    df["harmful"] = (df["correct_orig"] & ~df["correct_tool"]).astype(int)
    return df


def add_param_audio_features(df):
    """Features that combine the drawn parameter with the audio: what the tool actually did."""
    d = df
    eps = 1e-9
    # clipping keeps [0, end]: fraction kept and the share of energy it throws away
    m = d["tool"] == "clipping"
    if m.any():
        frac = (d.loc[m, "param_audio_end_s"] / d.loc[m, "duration"]).clip(0, 1)
        d.loc[m, "x_clip_keep_frac"] = frac
        pts = np.array([0.0, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
        cols = ["energy_first_40", "energy_first_50", "energy_first_60", "energy_first_70",
                "energy_first_80", "energy_first_90"]
        kept = [np.interp(f, pts, np.r_[0.0, row, 1.0]) for f, row in zip(frac, d.loc[m, cols].to_numpy())]
        d.loc[m, "x_clip_energy_removed"] = 1 - np.array(kept)
        d.loc[m, "x_clip_seconds_removed"] = d.loc[m, "duration"] - d.loc[m, "param_audio_end_s"]
    # trim_silence: seconds actually trimmed at the drawn threshold
    m = d["tool"] == "trim_silence"
    if m.any():
        th = d.loc[m, "param_threshold_db"].astype(int)
        lead = np.array([d.at[i, f"lead_sil_{t}"] for i, t in th.items()])
        trail = np.array([d.at[i, f"trail_sil_{t}"] for i, t in th.items()])
        d.loc[m, "x_trim_seconds"] = lead + trail
        d.loc[m, "x_trim_frac"] = (lead + trail) / d.loc[m, "duration"]
    # amplitude_normalize: gain applied (peak or rms target, linear 0.6-0.95)
    m = d["tool"] == "amplitude_normalize"
    if m.any():
        tgt = 20 * np.log10(d.loc[m, "param_target_level"].astype(float))
        cur = np.where(d.loc[m, "param_method"] == "peak", d.loc[m, "peak_db"], d.loc[m, "rms_db"])
        d.loc[m, "x_gain_db"] = tgt - cur
    # loudness_normalize: gain ~ target LUFS - current level (rms dBFS as a loudness proxy)
    m = d["tool"] == "loudness_normalize"
    if m.any():
        d.loc[m, "x_gain_db"] = d.loc[m, "param_target_lufs"].astype(float) - (d.loc[m, "rms_db"] - 3.0)
        d.loc[m, "x_peak_after_db"] = d.loc[m, "peak_db"] + d.loc[m, "x_gain_db"]  # >0 dB means it clips
    # pitch_shift: f0 after the shift
    m = d["tool"] == "pitch_shift"
    if m.any():
        d.loc[m, "x_f0_after_log2"] = d.loc[m, "f0_log2_median"] + d.loc[m, "param_n_steps"].astype(float) / 12
        d.loc[m, "x_shift_abs"] = d.loc[m, "param_n_steps"].astype(float).abs()
    # time_stretch: tempo / onset rate after the stretch
    m = d["tool"] == "time_stretch"
    if m.any():
        r = d.loc[m, "param_rate"].astype(float)
        d.loc[m, "x_tempo_after"] = d.loc[m, "tempo"] * r
        d.loc[m, "x_onset_rate_after"] = d.loc[m, "onset_rate"] * r
        d.loc[m, "x_log_rate"] = np.log2(r)
    return d


def bh(p):
    p = np.asarray(p, float)
    n = len(p)
    order = np.argsort(p)
    q = np.empty(n)
    q[order] = np.minimum.accumulate((p[order] * n / np.arange(1, n + 1))[::-1])[::-1]
    return np.minimum(q, 1)


def univariate(sub, feats, label):
    y = sub[label].to_numpy()
    rows = []
    for f in feats:
        x = sub[f].to_numpy(float)
        ok = np.isfinite(x)
        if ok.sum() < 30 or np.nanstd(x) == 0 or y[ok].sum() < 5 or y[ok].sum() == ok.sum():
            continue
        auc = roc_auc_score(y[ok], x[ok])
        p = mannwhitneyu(x[ok][y[ok] == 1], x[ok][y[ok] == 0]).pvalue
        rho = spearmanr(x[ok], sub["dP"].to_numpy()[ok])[0]
        rows.append({"feature": f, "auc": auc, "auc_dev": abs(auc - 0.5), "direction": "+" if auc > 0.5 else "-",
                     "p": p, "rho_dP": rho, "mean_useful": np.nanmean(x[ok][y[ok] == 1]),
                     "mean_other": np.nanmean(x[ok][y[ok] == 0])})
    u = pd.DataFrame(rows)
    if len(u):
        u["q"] = bh(u["p"])
        u = u.sort_values("auc_dev", ascending=False)
    return u


def lift(y, s, top):
    k = max(1, int(round(len(y) * top)))
    idx = np.argsort(-s)[:k]
    return y[idx].mean() / max(y.mean(), 1e-9)


def cv_models(sub, feats, label, repeats=3, seed=0):
    y = sub[label].to_numpy()
    if y.sum() < 20:
        return None
    sets = OrderedDict([("M0_uq", UQ_COLS), ("M1_audio", feats), ("M2_audio+uq", feats + UQ_COLS)])
    res = {}
    for name, cols in sets.items():
        X = sub[cols].to_numpy(float)
        for mname, make in (
            ("logreg", lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                             LogisticRegression(C=0.05, class_weight="balanced", max_iter=3000))),
            ("gbm", lambda: HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
                                                           min_samples_leaf=20, l2_regularization=1.0,
                                                           class_weight="balanced", random_state=seed)),
        ):
            if name == "M0_uq" and mname == "gbm":
                continue
            aucs, aps, l10, l20 = [], [], [], []
            rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=repeats, random_state=seed)
            oof = np.zeros((repeats, len(y)))
            for k, (tr, te) in enumerate(rskf.split(X, y)):
                m = make().fit(X[tr], y[tr])
                oof[k // 5, te] = m.predict_proba(X[te])[:, 1]
            for r in range(repeats):
                aucs.append(roc_auc_score(y, oof[r])); aps.append(average_precision_score(y, oof[r]))
                l10.append(lift(y, oof[r], 0.10)); l20.append(lift(y, oof[r], 0.20))
            res[f"{name}/{mname}"] = {"auc": np.mean(aucs), "auc_sd": np.std(aucs), "ap": np.mean(aps),
                                      "base": y.mean(), "lift10": np.mean(l10), "lift20": np.mean(l20)}
    return res


def param_tables(sub, label):
    out = {}
    pcols = [c for c in sub.columns if c.startswith("param_") and c != "param_audio_end_s" and sub[c].notna().any()]
    for c in pcols:
        v = sub[c]
        if v.dtype.kind == "f" and v.nunique() > 8:  # continuous -> quartile bins
            v = pd.qcut(v, 4, duplicates="drop").astype(str)
        g = sub.groupby(v)
        t = pd.DataFrame({"n": g.size(), "useful_rate": g[label].mean(), "fixed_rate": g["fixed"].mean(),
                          "harmful_rate": g["harmful"].mean(), "mean_dP": g["dP"].mean()})
        ct = pd.crosstab(v, sub[label])
        p = chi2_contingency(ct)[1] if ct.shape[0] > 1 and ct.shape[1] > 1 else np.nan
        out[c] = (t, p)
    return out


def param_feature_dependence(sub, feats, label, param):
    """Among items where the tool was useful, which audio features correlate with the drawn
    parameter? Parameters are drawn independently of the audio, so on all items these
    correlations are ~0; a correlation among the useful ones means the best parameter depends on
    the audio. Compared against the same correlation on all items."""
    u = sub[sub[label] == 1]
    x_all = pd.to_numeric(sub[param], errors="coerce")
    x_u = pd.to_numeric(u[param], errors="coerce")
    if x_u.nunique() < 2 or len(u) < 15:
        return pd.DataFrame()
    rows = []
    for f in feats:
        if sub[f].notna().sum() < 30:
            continue
        r_u, p_u = spearmanr(u[f], x_u, nan_policy="omit")
        r_a, _ = spearmanr(sub[f], x_all, nan_policy="omit")
        rows.append({"feature": f, "rho_useful": r_u, "p_useful": p_u, "rho_all": r_a})
    d = pd.DataFrame(rows).dropna()
    if len(d):
        d["q"] = bh(d["p_useful"])
        d = d.reindex(d["rho_useful"].abs().sort_values(ascending=False).index)
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--subset", required=True)
    ap.add_argument("--features", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--useful_dp", type=float, default=0.2)
    ap.add_argument("--label", default="useful", choices=["useful", "fixed", "harmful"])
    ap.add_argument("--repeats", type=int, default=3)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    df = build_table(a)
    feat = pd.read_pickle(a.features)
    feat = feat[[c for c in feat.columns if c not in ("error", "empty", "sr")]]
    audio_feats = [c for c in feat.columns if feat[c].dtype.kind in "fi"]
    df = df.join(feat, how="inner")
    df = add_param_audio_features(df)
    df.to_pickle(f"{a.out_dir}/table.pkl")
    label = a.label
    print(f"items with features + UQ: {len(df)}; label={label} (useful: dP>={a.useful_dp} & correct after tool)\n")

    summary, uni_all, param_all = [], [], []
    for tool in TOOL_ORDER:
        sub = df[df["tool"] == tool].copy()
        if not len(sub):
            continue
        x_feats = [c for c in sub.columns if c.startswith("x_") and sub[c].notna().any()]
        feats = audio_feats + x_feats
        u = univariate(sub, feats, label)
        if len(u):
            u.insert(0, "tool", tool)
            uni_all.append(u)
        cv = cv_models(sub, feats, label, repeats=a.repeats)
        row = {"tool": tool, "group": "content" if tool in CONTENT_TOOLS else "quality", "n": len(sub),
               "pos": int(sub[label].sum()), "base_rate": sub[label].mean(),
               "n_sig_feats_q05": int((u["q"] < 0.05).sum()) if len(u) else 0,
               "top_feats": "; ".join(f"{r.feature}({r.direction}{r.auc:.2f})" for r in u.head(4).itertuples()) if len(u) else ""}
        if cv:
            for k, v in cv.items():
                row[f"{k}:auc"] = v["auc"]; row[f"{k}:auc_sd"] = v["auc_sd"]
                row[f"{k}:lift10"] = v["lift10"]; row[f"{k}:lift20"] = v["lift20"]; row[f"{k}:ap"] = v["ap"]
        summary.append(row)
        print(f"== {tool}: n={len(sub)} {label}={row['pos']} ({row['base_rate']:.1%}); "
              f"features with q<0.05: {row['n_sig_feats_q05']}")
        if len(u):
            print(u.head(8)[["feature", "auc", "rho_dP", "q", "mean_useful", "mean_other"]].to_string(index=False, float_format=lambda v: f"{v:.3g}"))
        if cv:
            for k, v in cv.items():
                print(f"   {k:20s} AUC {v['auc']:.3f}±{v['auc_sd']:.3f}  AP {v['ap']:.3f} (base {v['base']:.3f})  "
                      f"lift@10% {v['lift10']:.2f}  lift@20% {v['lift20']:.2f}")
        for c, (t, p) in param_tables(sub, label).items():
            print(f"   param {c}  (chi2 p={p:.3g})")
            print("     " + t.to_string(float_format=lambda v: f"{v:.3f}").replace("\n", "\n     "))
            t = t.reset_index().rename(columns={c: "value"})
            t.insert(0, "param", c); t.insert(0, "tool", tool); t["chi2_p"] = p
            param_all.append(t)
            num = pd.to_numeric(sub[c], errors="coerce")
            if num.notna().all() and num.nunique() > 1:
                dep = param_feature_dependence(sub, feats, label, c)
                if len(dep):
                    print(f"   features vs {c} among useful items (rho_all ~ 0 expected):")
                    print("     " + dep.head(5).to_string(index=False, float_format=lambda v: f"{v:.3g}").replace("\n", "\n     "))
                    dep.insert(0, "param", c); dep.insert(0, "tool", tool)
                    dep.to_csv(f"{a.out_dir}/param_feature_dependence_{tool}_{c}.csv", index=False)
        print()
    pd.DataFrame(summary).to_csv(f"{a.out_dir}/summary_{label}.csv", index=False)
    if uni_all:
        pd.concat(uni_all).to_csv(f"{a.out_dir}/univariate_{label}.csv", index=False)
    if param_all:
        pd.concat(param_all).to_csv(f"{a.out_dir}/param_tables_{label}.csv", index=False)
    print(f"outputs in {a.out_dir}")


if __name__ == "__main__":
    main()
