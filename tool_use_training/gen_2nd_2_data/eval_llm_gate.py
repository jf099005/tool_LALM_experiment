"""Score the LLM tool gate against real outcomes (Qwen3 UQ on the applied tool).

Labels per (item, applied ML tool): useful (dP(True) >= 0.2 & correct after), harmful (T->F),
fixed (F->T), dP. Gate files: P(Yes) per (item, applied tool). Choice files: the LLM's distribution
over the 11 ML options per item; evaluated off-policy on the random part (the applied tool was
drawn at random, so items where it equals the LLM's pick estimate the outcome of following it).

    python eval_llm_gate.py --labels eval_labels.pkl --items eval_items.json RESULT.jsonl [...]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from llm_tool_gate import ML_OPTIONS, option_key  # noqa: E402


def auc(y, s):
    ok = ~np.isnan(s)
    return roc_auc_score(y[ok], s[ok]) if 0 < y[ok].sum() < ok.sum() else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--items", required=True)
    ap.add_argument("results", nargs="+")
    a = ap.parse_args()
    lab = pd.read_pickle(a.labels)
    items = {it["id"]: it for it in json.load(open(a.items))}
    lab["applied"] = [option_key(items[i]["tool"], items[i]["params"]) for i in lab.index]
    rnd = lab[lab["in_random"]]
    print(f"eval: {len(lab)} items ({int(lab.useful.sum())} useful); random part {len(rnd)}: "
          f"useful {rnd.useful.mean():.2%}  harmful {rnd.harmful.mean():.2%}  fixed {rnd.fixed.mean():.2%}\n")
    rows = []
    for path in a.results:
        recs = [json.loads(l) for l in open(path) if l.strip()]
        name = Path(path).stem
        if "p_yes" in recs[0]:
            s = pd.Series({r["id"]: (np.nan if r["p_yes"] is None else r["p_yes"]) for r in recs})
            d = lab.join(s.rename("score"), how="inner")
            r_ = d[d["in_random"]]
            row = {"run": name, "kind": "gate", "n": len(d), "null": int(d.score.isna().sum()),
                   "auc_useful": auc(d.useful.to_numpy(), d.score.to_numpy()),
                   "auc_fixed": auc(r_.fixed.to_numpy(), r_.score.to_numpy()),
                   "auc_harmful": auc(r_.harmful.to_numpy(), r_.score.to_numpy()),
                   "rho_dP": spearmanr(r_.score, r_.dP, nan_policy="omit")[0]}
            print(f"== {name}  [gate]  AUC useful {row['auc_useful']:.3f}  fixed {row['auc_fixed']:.3f}  "
                  f"harmful {row['auc_harmful']:.3f}  Spearman(score,dP) {row['rho_dP']:+.3f}  null {row['null']}")
            print(f"   {'threshold':>9s} {'accept':>8s} {'useful':>8s} {'fixed':>8s} {'harmful':>8s}   (random part; base "
                  f"{r_.useful.mean():.2%} / {r_.fixed.mean():.2%} / {r_.harmful.mean():.2%})")
            for th in (0.3, 0.5, 0.7, 0.8, 0.9, 0.95):
                acc = r_[r_.score >= th]
                if len(acc):
                    print(f"   {th:9.2f} {len(acc) / len(r_):8.1%} {acc.useful.mean():8.2%} {acc.fixed.mean():8.2%} {acc.harmful.mean():8.2%}")
                    row[f"accept@{th}"] = len(acc) / len(r_); row[f"useful@{th}"] = acc.useful.mean()
                    row[f"harmful@{th}"] = acc.harmful.mean()
            per = r_.groupby("applied").agg(n=("score", "size"), mean_pyes=("score", "mean"), useful=("useful", "mean"),
                                            harmful=("harmful", "mean"), mean_dP=("dP", "mean"))
            print("   per applied option (random part):")
            print("   " + per.sort_values("mean_pyes").to_string(float_format=lambda v: f"{v:.3f}").replace("\n", "\n   "))
            print(f"   option-level Spearman(mean P(Yes), useful rate) {spearmanr(per.mean_pyes, per.useful)[0]:+.3f}, "
                  f"(mean P(Yes), -harmful rate) {spearmanr(per.mean_pyes, -per.harmful)[0]:+.3f}\n")
        else:
            keys = [option_key(o["tool"], o["params"]) for o in ML_OPTIONS]
            dist = {r["id"]: r["dist"] for r in recs}
            d = lab[lab.index.isin(dist)].copy()
            d["pick"] = [keys[int(np.argmax(dist[i]))] if dist[i] else None for i in d.index]
            d["p_applied"] = [dist[i][keys.index(d.at[i, "applied"])] if dist[i] else np.nan for i in d.index]
            r_ = d[d["in_random"]]
            hit = r_[r_.pick == r_.applied]
            row = {"run": name, "kind": "choice", "n": len(d), "null": int(d.pick.isna().sum()),
                   "auc_useful": auc(d.useful.to_numpy(), d.p_applied.to_numpy()),
                   "auc_fixed": auc(r_.fixed.to_numpy(), r_.p_applied.to_numpy()),
                   "auc_harmful": auc(r_.harmful.to_numpy(), r_.p_applied.to_numpy()),
                   "rho_dP": spearmanr(r_.p_applied, r_.dP, nan_policy="omit")[0],
                   "matched": len(hit), "useful_if_follow": hit.useful.mean(), "harmful_if_follow": hit.harmful.mean(),
                   "fixed_if_follow": hit.fixed.mean()}
            print(f"== {name}  [forced choice]  P(applied option) as score: AUC useful {row['auc_useful']:.3f}  "
                  f"fixed {row['auc_fixed']:.3f}  harmful {row['auc_harmful']:.3f}  Spearman dP {row['rho_dP']:+.3f}")
            print(f"   follow the LLM's pick (off-policy, {len(hit)} matched items): useful {hit.useful.mean():.2%}  "
                  f"fixed {hit.fixed.mean():.2%}  harmful {hit.harmful.mean():.2%}   vs random tool: "
                  f"{r_.useful.mean():.2%} / {r_.fixed.mean():.2%} / {r_.harmful.mean():.2%}")
            pc = r_.pick.value_counts(normalize=True)
            print("   pick distribution: " + ", ".join(f"{k} {v:.0%}" for k, v in pc.head(6).items()) + "\n")
        rows.append(row)
    out = Path(a.results[0]).parent / "eval_summary.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"summary -> {out}")


if __name__ == "__main__":
    main()
