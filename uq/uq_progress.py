"""Progress report + finish-time estimate for a qwen3_uq_benchmark.py run over several contexts
(run_qwen3_llamacpp_local.sh calls it periodically and on `status`).

Work is counted in (item, side) units, in the runner's order: tool_only = original + tool side
(2N, or N + questions when tool copies share the original side), then before_after (N), then agent (N) -- the original side is shared, so later contexts
only add their tool side. Each call appends a snapshot {time, done per context} to
<output_dir>/progress_state.jsonl. A context's speed (s/unit) is measured from consecutive
snapshots in which it advanced (last --window hours); a context with no measurement yet uses
<output_dir>/speed_prior.json ({context: s/unit}, e.g. from a short pilot), else the measured
tool_only speed times DEFAULT_FACTOR.

    python uq_progress.py --output_dir DIR --tag TAG --total N --contexts tool_only before_after agent
"""
from __future__ import annotations

import json
import time
from argparse import ArgumentParser
from datetime import datetime
from pathlib import Path

RESULT_SUFFIX = "_uq_results_no_tool_chain_results.json"
DEFAULT_FACTOR = {"tool_only": 1.0, "before_after": 1.5, "agent": 3.0}  # rough, vs tool_only


def done_ids(path: Path) -> set:
    ids = set()
    if path.exists():
        try:
            ids |= {r["id"] for r in json.loads(path.read_text(encoding="utf-8"))}
        except (json.JSONDecodeError, KeyError, TypeError):
            pass
    partial = Path(f"{path}.partial.jsonl")
    if partial.exists():
        with partial.open(encoding="utf-8") as f:
            for line in f:
                try:
                    ids.add(json.loads(line)["id"])
                except (json.JSONDecodeError, KeyError):
                    pass  # a line being written right now
    return ids


def counts(out: Path, tag: str, contexts) -> dict:
    files = {"original": out / f"{tag}_original{RESULT_SUFFIX}"}
    for c in contexts:
        files[c] = out / (f"{tag}_tool_applied{RESULT_SUFFIX}" if c == "tool_only"
                          else f"{tag}_tool_applied_{c}{RESULT_SUFFIX}")
    n = {k: len(done_ids(p)) for k, p in files.items()}
    res = {c: n[c] for c in contexts}
    if "tool_only" in res:
        res["tool_only"] += n["original"]
    return res


def fmt_t(ts: float) -> str:
    return datetime.fromtimestamp(ts).strftime("%m-%d %H:%M")


def fmt_d(sec: float) -> str:
    h, m = divmod(int(sec) // 60, 60)
    return f"{h // 24}d {h % 24}h{m:02d}m" if h >= 24 else f"{h}h{m:02d}m"


def main():
    p = ArgumentParser()
    p.add_argument("--output_dir", type=Path, required=True)
    p.add_argument("--tag", required=True)
    p.add_argument("--total", type=int, required=True, help="items per side")
    p.add_argument("--original_total", type=int, default=None,
                   help="original-side items (default --total; fewer when tool copies of one question "
                        "share it, see qwen3_uq_benchmark.py --dedupe_original)")
    p.add_argument("--contexts", nargs="+", required=True)
    p.add_argument("--window", type=float, default=6.0, help="hours of snapshots used for the speed")
    p.add_argument("--no-save", action="store_true", help="don't append a snapshot")
    a = p.parse_args()

    now = time.time()
    n_orig = a.total if a.original_total is None else a.original_total
    need = {c: a.total + (n_orig if c == "tool_only" else 0) for c in a.contexts}
    cur = counts(a.output_dir, a.tag, a.contexts)
    state = a.output_dir / "progress_state.jsonl"
    snaps = []
    if state.exists():
        snaps = [json.loads(l) for l in state.read_text(encoding="utf-8").splitlines() if l.strip()]
    snaps.append({"t": now, "done": cur})
    if not a.no_save:
        with state.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"t": now, "done": cur}) + "\n")

    # Measured s/unit per context: over snapshot pairs (last --window h) in which it advanced.
    speed = {}
    recent = [s for s in snaps if s["t"] >= now - a.window * 3600]
    for c in a.contexts:
        du = dt = 0.0
        for s0, s1 in zip(recent, recent[1:]):
            d = s1["done"].get(c, 0) - s0["done"].get(c, 0)
            if d > 0:
                du += d
                dt += s1["t"] - s0["t"]
        if du >= 20:
            speed[c] = dt / du
    prior_f = a.output_dir / "speed_prior.json"
    prior = json.loads(prior_f.read_text()) if prior_f.exists() else {}
    base = speed.get("tool_only") or prior.get("tool_only")

    parts, eta, total_left, unknown = [], now, 0.0, False
    for c in a.contexts:
        left = max(need[c] - cur[c], 0)
        s = speed.get(c) or prior.get(c) or (base * DEFAULT_FACTOR.get(c, 2.0) if base else None)
        src = "measured" if c in speed else ("pilot" if c in prior else "guess")
        if left and s is None:
            unknown = True
        sec = left * (s or 0)
        total_left += sec
        eta += sec
        pct = 100.0 * min(cur[c], need[c]) / need[c]
        line = f"  {c:13} {pct:5.1f}%  {min(cur[c], need[c]):>7,}/{need[c]:,}"
        if s:
            line += f"   {s:.2f} s/unit ({src})"
        if left:
            line += "" if s is None else f"   left {fmt_d(sec)} -> done ~{fmt_t(eta)}"
        else:
            line += "   done"
        parts.append(line)
    done_all = sum(min(cur[c], need[c]) for c in a.contexts)
    need_all = sum(need.values())
    head = (f"[{datetime.fromtimestamp(now):%Y-%m-%d %H:%M}] {done_all:,}/{need_all:,} units "
            f"({100.0 * done_all / need_all:.1f}%)")
    head += ("   ETA: unknown (no speed yet)" if unknown else
             ("   finished" if total_left == 0 else f"   ETA all: {fmt_t(eta)} (in {fmt_d(total_left)})"))
    print(head + "\n" + "\n".join(parts), flush=True)


if __name__ == "__main__":
    main()
