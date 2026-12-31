"""Summarise the compression sweep (results/heldout_per_speaker_cs_*.json).

Writes results/compression_summary.md and results/compression_sweep.png.

    .venv/bin/python -m lm.compression_summary
"""

import glob
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
FOUND = 0.05  # "found the map": under 5% error in a speaker's own voice
BLUE, ORANGE, INK, INK2 = "#257de0", "#f47230", "#191919", "#666666"
CENTRE = (0.3, 256, 4000)


def load():
    rs = []
    for f in sorted(glob.glob(str(ROOT / "results" / "heldout_per_speaker_cs_*.json"))):
        for r in json.load(open(f)):
            r["key"] = (r["hp"]["weight_decay"], r["hp"]["d_model"], r["per_speaker"])
            rs.append(r)
    return rs


def med(xs):
    xs = [x for x in xs if x is not None and not np.isnan(x)]
    return float(np.median(xs)) if xs else np.nan


def table(rs, model="LM"):
    groups = defaultdict(list)
    for r in rs:
        if not r.get("prefix") and model in r["bits"]:
            groups[r["key"]].append(r)
    rows = []
    for key in sorted(groups):
        g = groups[key]
        err = [r["speaker_voice"][model]["median_rel_err"] for r in g]
        rows.append({
            "key": key, "n": len(g), "found": sum(e < FOUND for e in err), "err": med(err),
            "bits_train": med([r["bits"][model]["train"] for r in g]),
            "bits_ns": med([r["bits"][model]["never_stated"] for r in g]),
            "norm": med([r["weight_norm"][model] for r in g]),
            "params": g[0]["n_params"],
            "ref_world": med([r["bits_ref"]["never_stated"]["world model"] for r in g]),
            "ref_marg": med([r["bits_ref"]["never_stated"]["marginal"] for r in g]),
        })
    return rows


def prequential(rs):
    """Total code length of the training text: the first 10% at the marginal
    rate, then each later block coded by the model trained on what came before."""
    groups = defaultdict(list)
    for r in rs:
        if r.get("prefix"):
            groups[(r["hp"]["weight_decay"], r["seed"], r["train_seed"])].append(r)
    out = []
    for (wd, w, t), g in sorted(groups.items()):
        g = sorted(g, key=lambda r: r["prefix"][0])
        if [r["prefix"][0] for r in g] != [0.1, 0.2, 0.4, 0.8]:
            continue
        n_first = g[0]["n_train"]
        total = n_first * g[0]["bits_ref"]["train"]["marginal"]
        total += sum(r["next_block_size"] * r["bits"]["LM"]["next_block"] for r in g)
        n_all = n_first + sum(r["next_block_size"] for r in g)
        out.append({"wd": wd, "world": w, "train": t, "bits_per_distance": total / n_all,
                    "megabits": total / 1e6, "world_ref": g[0]["bits_ref"]["train"]["world model"],
                    "marg_ref": g[0]["bits_ref"]["train"]["marginal"]})
    return out


def fmt_rows(rows, label):
    lines = [f"| {label} | Params | Found the map | Error, speaker's voice | Bits: training text | "
             "**Bits: never-stated pairs** | Weight norm |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        wd, d, ps = r["key"]
        name = {"weight decay": f"{wd:g}", "width": f"{d}", "text per speaker": f"{ps}",
                "setting": f"wd {wd:g}, width {d}, {ps}/speaker"}[label]
        lines.append(f"| {name} | {r['params'] / 1e6:.2f}M | {r['found']}/{r['n']} | {r['err']:.1%} | "
                     f"{r['bits_train']:.2f} | **{r['bits_ns']:.2f}** | {r['norm']:.0f} |")
    return lines


def axis_rows(rows, i):
    """Rows that vary only coordinate i of (wd, width, text) around the centre."""
    return sorted([r for r in rows if all(r["key"][j] == CENTRE[j] for j in range(3) if j != i)],
                  key=lambda r: r["key"][i])


def plot(lm, ctl, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#cccccc", "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                         "axes.spines.right": False})
    labels = ["Weight decay", "Width (4 layers)", "Sentences per speaker"]
    fig, ax = plt.subplots(2, 3, figsize=(11, 6.2), constrained_layout=True)
    for i in range(3):
        a = axis_rows(lm, i)
        c = axis_rows(ctl, i)
        xs = lambda rows: [max(r["key"][i], 0.01) if i == 0 else r["key"][i] for r in rows]
        for row, field in ((0, "err"), (1, "bits_ns")):
            axx = ax[row, i]
            axx.plot(xs(a), [r[field] * (100 if field == "err" else 1) for r in a], "-o", color=BLUE,
                     lw=2, ms=6, label="Language model")
            if c:
                axx.plot(xs(c), [r[field] * (100 if field == "err" else 1) for r in c], "-o",
                         color=ORANGE, lw=2, ms=6, label="Shuffled-distance control")
            axx.set_xscale("log")
            axx.grid(axis="y", color="#eeeeee")
            if field == "err":
                axx.set_yscale("log"); axx.axhline(FOUND * 100, color=INK2, lw=1, ls="--")
                axx.text(xs(a)[0] if a else 1, FOUND * 100 * 1.1, "found the map (5%)", color=INK2, fontsize=8)
            elif a:
                for ref, name in (("ref_world", "world model"), ("ref_marg", "no world (marginal)")):
                    axx.axhline(a[0][ref], color=INK2, lw=1, ls="--")
                    axx.text(xs(a)[0], a[0][ref] + 0.08, name, color=INK2, fontsize=8)
            axx.set_xlabel(labels[i] + (" (0 plotted at 0.01)" if i == 0 else ""))
    ax[0, 0].set_ylabel("Error on never-stated pairs (%)")
    ax[1, 0].set_ylabel("Bits per distance, never-stated pairs")
    ax[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle("Compression pressure vs world model (per_speaker world, median of runs)",
                 color=INK, fontsize=11)
    fig.savefig(path, dpi=150)


def main():
    rs = load()
    lm = table(rs, "LM")
    ctl = table(rs, "LM, scrambled control")
    lines = [f"Compression sweep: {len(rs)} result files. Median over runs. \"Found the map\": under "
             f"{FOUND:.0%} error on never-stated pairs in a speaker's own voice. Bits are per stated "
             "distance (its digits and \"km\"), given the speaker and the two towns.", ""]
    if lm:
        lines += [f"References on never-stated pairs: world model {lm[0]['ref_world']:.2f} bits, "
                  f"no world (marginal) {lm[0]['ref_marg']:.2f} bits.", ""]
    for i, label in enumerate(["weight decay", "width", "text per speaker"]):
        rows = axis_rows(lm, i)
        if rows:
            lines += [f"**Varying {label}** (others at the centre: wd 0.3, width 256, 4,000/speaker)", ""]
            lines += fmt_rows(rows, label) + [""]
            c = axis_rows(ctl, i)
            if c:
                lines += [f"Shuffled-distance control, varying {label}:", ""] + fmt_rows(c, label) + [""]
    lines += ["**All settings**", ""] + fmt_rows(lm, "setting") + [""]
    pq = prequential(rs)
    if pq:
        lines += ["**Prequential code length of the training text** (bits per distance, averaged over "
                  "the whole text; lower is better compression including the cost of learning)", "",
                  "| Weight decay | World / seed | Bits per distance | Total (megabits) | World-model reference | Marginal |",
                  "|---|---|---|---|---|---|"]
        for p in pq:
            lines.append(f"| {p['wd']:g} | {p['world']}/{p['train']} | {p['bits_per_distance']:.2f} | "
                         f"{p['megabits']:.2f} | {p['world_ref']:.2f} | {p['marg_ref']:.2f} |")
        lines.append("")
    out = ROOT / "results" / "compression_summary.md"
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    if lm:
        plot(lm, ctl, ROOT / "results" / "compression_sweep.png")


if __name__ == "__main__":
    main()
