"""Summarise the FarmShare reliability sweep (results/heldout_*_sweep_*.json).

A run counts as having "found the map" if, in speakers' own voices, its median
error on never-stated pairs is under 5% (the fourth run's seed 0 reached 1.6%;
the seeds that memorised instead stayed at 8-24%).

    .venv/bin/python -m lm.sweep_summary
"""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
FOUND = 0.05


def main():
    rows = defaultdict(list)
    for f in sorted((ROOT / "results").glob("heldout_*_sweep_*.json")):
        for r in json.loads(f.read_text()):
            hp = r.get("hp", {})
            key = (hp.get("weight_decay"), hp.get("dropout"))
            rows[key].append((r["seed"], r["train_seed"], r["best_step"]["LM"],
                              r["speaker_voice"]["LM"]["median_rel_err"],
                              r["surveyor_voice"]["LM"]["median_rel_err"]))
    if not rows:
        print("No sweep results found.")
        return
    out = ["| Weight decay | Dropout | Runs | Found the map | Speaker voice (median over runs) | "
           "Surveyor voice | Per run: world/train → speaker-voice error (best step) |",
           "|---|---|---|---|---|---|---|"]
    for (wd, do), rs in sorted(rows.items()):
        sv = np.array([r[3] for r in rs]); su = np.array([r[4] for r in rs])
        per = ", ".join(f"{w}/{t} → {e:.1%} ({b})" for w, t, b, e, _ in sorted(rs))
        out.append(f"| {wd} | {do} | {len(rs)} | {(sv < FOUND).sum()}/{len(rs)} | "
                   f"{np.median(sv):.1%} | {np.median(su):.1%} | {per} |")
    text = "\n".join(out)
    (ROOT / "results" / "sweep_summary.md").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
