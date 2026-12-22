"""Original -> tool-applied confusion matrices over a dP(True) threshold sweep, split by tool group.

Reads the per-threshold item files that uq_threshold_confusion.py --save-items wrote
(items_<tag>_dptrue_ge<th>.json: id, tool, correct_original, correct_tool_applied, ...) and draws
one grid figure per group plus a markdown table.

    python plot_dptrue_sweep_groups.py SWEEP_DIR --grouping content --manifest manifest.json
"""
import argparse
import collections
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

GROUPINGS = {
    # does the tool change WHAT is in the audio, or only how it sounds?
    "content": {
        "content": ("Content-changing tools (extract/remove target, voice enhance, pitch shift, time stretch)",
                    {"extract_target", "remove_target", "human_voice_enhance", "pitch_shift", "time_stretch"}),
        "quality": ("Quality/level-only tools (denoise, clipping, super-res, normalize, pre-emphasis, trim, DC)",
                    None),  # None = every tool not in the other groups
    },
    "ml": {
        "ml": ("ML tools (SAM-Audio extract/remove, DeepFilterNet, AudioSR)",
               {"remove_target", "extract_target", "human_voice_enhance", "super_resolution"}),
        "signal": ("Signal-processing tools", None),
    },
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sweep_dir")
    ap.add_argument("--grouping", choices=GROUPINGS, default="content")
    ap.add_argument("--manifest", help="dataset manifest (for each group's total item count)")
    ap.add_argument("--tag", default="qwen3")
    ap.add_argument("--thresholds", default="0.2,0.3,0.4,0.5,0.6,0.7,0.8")
    ap.add_argument("--title", default="Qwen3-Omni-30B-A3B IQ2_M, 40,000 paired items (50k strong set)")
    a = ap.parse_args()
    ths = a.thresholds.split(",")
    groups = GROUPINGS[a.grouping]
    named = set().union(*(s for _, s in groups.values() if s))
    member = {g: (s if s is not None else None) for g, (_, s) in groups.items()}

    def in_group(g, tool):
        return tool in member[g] if member[g] is not None else tool not in named

    totals = collections.Counter()
    if a.manifest:
        for r in json.load(open(a.manifest)):
            tool = r["tool_chain"][0]["tool"]
            for g in groups:
                if in_group(g, tool):
                    totals[g] += 1

    for g, (label, _) in groups.items():
        fig, axes = plt.subplots(2, 4, figsize=(16, 8.6))
        fig.patch.set_facecolor("white")
        tools_seen = set()
        print(f"\n### {label}" + (f"  (group total {totals[g]:,} items)" if totals else ""))
        print("| ΔP ≥ | n | share of group | T→T | T→F | F→T | F→F | acc orig → tool | net | F→T/(F→T+T→F) |")
        print("|---|---|---|---|---|---|---|---|---|---|")
        for ax, th in zip(axes.flat, ths):
            items = [x for x in json.load(open(f"{a.sweep_dir}/items_{a.tag}_dptrue_ge{th}.json")) if in_group(g, x["tool"])]
            tools_seen |= {x["tool"] for x in items}
            m = np.zeros((2, 2), int)
            for x in items:
                m[0 if x["correct_original"] else 1, 0 if x["correct_tool_applied"] else 1] += 1
            n = m.sum()
            fr = m / max(n, 1)
            ax.imshow(fr, cmap="Blues", vmin=0, vmax=0.6)
            for i in range(2):
                for j in range(2):
                    ax.text(j, i, f"{m[i, j]}\n{fr[i, j]:.1%}", ha="center", va="center", fontsize=13,
                            color="white" if fr[i, j] > 0.3 else "black")
            ax.set_xticks([0, 1], ["T", "F"]); ax.set_yticks([0, 1], ["T", "F"])
            ax.set_xlabel("tool-applied"); ax.set_ylabel("original")
            ao, at, net, flips = m[0].sum() / max(n, 1), m[:, 0].sum() / max(n, 1), m[1, 0] - m[0, 1], m[1, 0] + m[0, 1]
            ax.set_title(f"ΔP(True) ≥ {th}   n={n}\nacc {ao:.1%} → {at:.1%}   net {net:+d}", fontsize=11)
            share = f"{n / totals[g]:.2%}" if totals else "–"
            ratio = f"{m[1, 0] / flips:.0%}" if flips else "–"
            print(f"| {th} | {n} | {share} | {m[0, 0]} | {m[0, 1]} | {m[1, 0]} | {m[1, 1]} | {ao:.1%} → {at:.1%} | {net:+d} | {ratio} |")
        ax = axes.flat[-1]
        ax.axis("off")
        ax.text(0, 0.5, f"{a.title}\n\n{label.split(' (')[0]}:\n" + "\n".join(f"  {t}" for t in sorted(tools_seen))
                + "\n\nrows: original audio correct?\ncols: tool-applied correct?", fontsize=10.5, va="center")
        out = f"{a.sweep_dir}/confusion_sweep_grid_{g}.png"
        plt.tight_layout(); plt.savefig(out, dpi=110); plt.close(fig)
        print(f"figure: {out}")


if __name__ == "__main__":
    main()
