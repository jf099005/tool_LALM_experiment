"""metrics.csv + qa.jsonl -> summary.md. Paired by question; 95% CI = bootstrap over questions."""
import argparse, csv, json, math
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser(); ap.add_argument("--out", type=Path, required=True); out = ap.parse_args().out
items = {i["id"]: i for i in json.loads((out / "items.json").read_text(encoding="utf-8"))}
ids = list(items)
qa = {}
for r in map(json.loads, (out / "qa.jsonl").open(encoding="utf-8")):
    qa.setdefault(r["condition"], {})[r["id"]] = r
rng = np.random.default_rng(0)
L = []
RESTORE = {"noise": ["denoise_ss", "denoise_wiener", "human_voice_enhance", "speech_enhance", "remove_bg_sound"],
           "pad": ["clipping", "trim_60"], "stretch_x2": ["time_stretch", "time_stretch_hq"],
           "stretch_x0.5": ["time_stretch", "time_stretch_hq"], "speed_x2": ["time_stretch", "change_speed"]}


def ci(d):
    b = d[rng.integers(0, len(d), (4000, len(d)))].mean(1)
    return np.percentile(b, [2.5, 97.5])


def mcnemar(up, down):  # exact two-sided
    n = up + down
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, k) for k in range(min(up, down) + 1)) / 2 ** n)


def compare(a, b, sub=ids):
    """b - a over the questions answered in both."""
    k = [i for i in sub if i in qa.get(a, {}) and i in qa.get(b, {})]
    x, y = (np.array([qa[c][i]["correct"] for i in k], float) for c in (a, b))
    pa, pb = (np.array([qa[c][i]["p_correct"] or 0 for i in k]) for c in (a, b))
    up, down = int(((y > x)).sum()), int((y < x).sum())
    lo, hi = ci(y - x); pl, ph = ci(pb - pa)
    return dict(n=len(k), a=x.mean(), b=y.mean(), up=up, down=down, lo=lo, hi=hi, p=mcnemar(up, down),
                dp=(pb - pa).mean(), pl=pl, ph=ph)


acc = lambda c, sub=ids: np.mean([qa[c][i]["correct"] for i in sub if i in qa[c]])
L += ["## Signal restoration (median over clips)", "",
      "| corruption | tool | n | lag-aligned mel distance dB (corrupted -> restored) | removed | SI-SDR dB (corrupted -> restored) | lag ms | dur err s |",
      "|---|---|---|---|---|---|---|---|"]
g = {}
for r in csv.DictReader((out / "metrics.csv").open()):
    g.setdefault((r["corruption"], r["variant"]), {})[r["id"]] = [float(r[k]) for k in ("mel_aligned", "si_sdr", "lag_ms", "dur_err_s")]
for (c, v), m in g.items():
    if v == "none":
        continue
    k = list(m); a, b = np.array([g[(c, "none")][i] for i in k]), np.array([m[i] for i in k])
    ma, mb = np.median(a, 0), np.median(b, 0)
    L.append(f"| {c} | {v} | {len(k)} | {ma[0]:.2f} -> {mb[0]:.2f} | {np.median(1 - b[:,0] / np.maximum(a[:,0], 1e-6)):+.0%} | "
             f"{ma[1]:.1f} -> {mb[1]:.1f} | {mb[2]:.1f} | {mb[3]:+.3f} |")
row = lambda n, r: (f"| {n} | {r['n']} | {r['a']:.1%} | {r['b']:.1%} | {r['b']-r['a']:+.1%} [{r['lo']:+.1%}, {r['hi']:+.1%}] | "
                    f"{r['up']} / {r['down']} | {r['p']:.3f} | {r['dp']:+.3f} [{r['pl']:+.3f}, {r['ph']:+.3f}] |")
head = "| comparison | n | before | after | change [95% CI] | F->T / T->F | McNemar p | change in p(correct) |\n|---|---|---|---|---|---|---|---|"
L += ["", "## Damage: clean -> corrupted", "", head]
for c in ["silence", *RESTORE]:
    if f"{c}/none" in qa:
        L.append(row(c, compare("clean/none", f"{c}/none")))
L += ["", "## Tool effect: corrupted -> after tool", "", head]
for c, vs in RESTORE.items():
    for v in [*vs, "mismatch_denoise"]:
        if f"{c}/{v}" in qa:
            L.append(row(f"{c}: {v}", compare(f"{c}/none", f"{c}/{v}")))
L += ["", "## Remaining gap: clean -> after tool", "", head]
for c, vs in RESTORE.items():
    for v in vs:
        if f"{c}/{v}" in qa:
            L.append(row(f"{c}: {v}", compare("clean/none", f"{c}/{v}")))
L += ["", "## Accuracy by question type", ""]
types = {"speech": lambda t: t == "speech", "sound": lambda t: t == "sound", "music": lambda t: t == "music", "mix": lambda t: t.startswith("mix")}
sub = {t: [i for i in ids if f(items[i]["question_type"])] for t, f in types.items()}
L += ["| condition | all | " + " | ".join(f"{t} (n={len(s)})" for t, s in sub.items()) + " | mmau | mmar |", "|---" * 8 + "|"]
bench = {b: [i for i in ids if items[i]["benchmark"] == b] for b in ("mmau", "mmar")}
for c in qa:
    L.append(f"| {c} | {acc(c):.1%} | " + " | ".join(f"{acc(c, s):.1%}" for s in [*sub.values(), *bench.values()]) + " |")
L += ["", "## Tool choice per corruption", "",
      "`oracle` picks the best option per question after seeing the results, so random answer flips inflate it.", "",
      "| corruption | no tool | best fixed tool | oracle (tools + no_tool) | questions fixed by >= 1 tool | questions broken by >= 1 restoring tool |", "|---|---|---|---|---|---|"]
for c, vs in RESTORE.items():
    vs = [v for v in vs if len(qa.get(f"{c}/{v}", {})) == len(ids)]
    if not vs:
        continue
    M = np.array([[qa[f"{c}/{v}"][i]["correct"] for v in ["none", *vs]] for i in ids], float)
    best = int(M[:, 1:].mean(0).argmax())
    L.append(f"| {c} | {M[:,0].mean():.1%} | {M[:,1+best].mean():.1%} ({vs[best]}) | {M.max(1).mean():.1%} | "
             f"{int(((M[:,0]==0)&(M[:,1:].max(1)==1)).sum())} | {int(((M[:,0]==1)&(M[:,1:].min(1)==0)).sum())} |")
(out / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8"); print("\n".join(L))
