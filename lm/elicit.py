"""Seventh run: is the eastern error in the model's map, or in the elicitation?

In the regional world (sixth run) the surveyor's voice was fitted on 66 true
sentences from the west, and was 14-25% off in the east. Two explanations:

- the map: the model's internal geometry is itself stretched in the east,
  so no speaker vector can read true distances out of it there;
- the elicitation: the map is fine, but a speaker vector fitted on western
  examples doesn't transfer to the east.

This reloads the trained checkpoints (no retraining) and refits only the
surveyor's speaker embedding on different sets of true sentences, then scores
the same never-stated test pairs by region. If true eastern examples bring the
east down to the level of the west, the map was right and the gap was the
elicitation. If even many true examples everywhere leave the east off, the map
itself is distorted there.

    .venv/bin/python -m lm.elicit --runs 'heldout_regional_wd*'
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from pilot.dense import DenseConfig, make_dense

from .heldout import REGIONS, predict, scores
from .model import GPT
from .run_lm import CTX, DEVICE, Tokenizer, fit_surveyor

ROOT = Path(__file__).resolve().parent.parent


def anchor_set(d, cfg, x_frac, rng):
    """12 towns in a disc at x = x_frac of the map width (as the original
    surveyor), all their pairs, true distances. Pairs never stated by anyone
    are dropped so they stay test-only."""
    w = d.world
    centre = np.array([x_frac * cfg.size, rng.uniform(0.3, 0.7) * cfg.size])
    near = np.flatnonzero(np.linalg.norm(w.xy - centre, axis=1) <= 0.15 * cfg.size)
    a = rng.choice(near, size=cfg.anchor_towns, replace=False)
    j, k = np.array([(x, y) for i, x in enumerate(a) for y in a[i + 1:]]).T
    keep = d.split[j, k] != 2
    return j[keep], k[keep]


def spread_set(d, cfg, n, rng):
    """n stated pairs within 100 km, anywhere on the map, true distances."""
    w = d.world
    j = rng.integers(0, cfg.n_towns, 40 * n)
    k = rng.integers(0, cfg.n_towns, 40 * n)
    dd = np.linalg.norm(w.xy[j] - w.xy[k], axis=1)
    ok = (j != k) & (dd <= 100) & (d.split[j, k] == 0)
    return j[ok][:n], k[ok][:n]


def elicitation_sets(d, cfg, seed):
    p = d.parsed
    is_sv = p.spk == p.surveyor
    rng = np.random.default_rng([seed, 777])
    west = (p.j[is_sv], p.k[is_sv])
    east = anchor_set(d, cfg, 0.8, rng)
    middle = anchor_set(d, cfg, 0.5, rng)
    return {
        "west (original, 66)": west,
        "middle (66)": middle,
        "east (66)": east,
        "west + east (132)": tuple(np.r_[a, b] for a, b in zip(west, east)),
        "everywhere (2,000)": spread_set(d, cfg, 2000, rng),
    }


def run_world(world, ckpts, log, n_test=20000):
    cfg = DenseConfig()
    d = make_dense(world, "regional", cfg)
    p, w = d.parsed, d.world
    tok = Tokenizer(p.towns, len(p.speakers))
    sv = p.surveyor
    sets = elicitation_sets(d, cfg, world)
    used = {(min(a, b), max(a, b)) for j, k in sets.values() for a, b in zip(j, k)}

    ti, tk = np.nonzero(np.triu(d.split == 2, 1))
    true_d = np.linalg.norm(w.xy[ti] - w.xy[tk], axis=1)
    near = (true_d <= 100) & np.array([(a, b) not in used for a, b in zip(ti, tk)])
    ti, tk, true_d = ti[near], tk[near], true_d[near]
    pick = np.random.default_rng([world, 778]).permutation(len(ti))[:n_test]
    ti, tk, true_d = ti[pick], tk[pick], true_d[pick]
    mid = (w.xy[ti, 0] + w.xy[tk, 0]) / 2 / cfg.size
    log(f"world {world}: {len(ti)} never-stated test pairs; elicitation sets: "
        + ", ".join(f"{name} -> {len(j)} pairs" for name, (j, k) in sets.items()))

    out = []
    for path in ckpts:
        state = torch.load(path, map_location="cpu")
        model = GPT(len(tok.itos), CTX).to(DEVICE)
        res = {"checkpoint": str(path.relative_to(ROOT)), "world": world, "elicitation": {}}
        for name, (j, k) in sets.items():
            model.load_state_dict(state); model.eval()
            x = np.linalg.norm(w.xy[j] - w.xy[k], axis=1)
            x = np.maximum(1, np.round(x))
            seqs = [tok.sentence(sv, a, b, c) for a, b, c in zip(j, k, x)] + \
                   [tok.sentence(sv, b, a, c) for a, b, c in zip(j, k, x)]
            fit_surveyor(model, tok, seqs, sv)
            res["elicitation"][name] = scores(predict(model, tok, np.full(len(ti), sv), ti, tk),
                                              true_d, mid)
            r = res["elicitation"][name]["regions"]
            log(f"  {path.parent.name}/{path.stem}: {name:22s} "
                + "  ".join(f"{k} {v:5.1%}" for k, v in r.items()))
        out.append(res)
    return out


def summarise(rs):
    names = list(rs[0]["elicitation"])
    lines = ["Surveyor's voice vs the true distance on never-stated pairs, by region. Only the "
             "surveyor's speaker embedding is refitted; the trained model is unchanged. Median "
             "over checkpoints (range).", ""]
    for label, sel in (("Language models", lambda r: "_lm_" in r["checkpoint"]),
                       ("Shuffled-distance controls", lambda r: "_control_" in r["checkpoint"])):
        group = [r for r in rs if sel(r)]
        if not group:
            continue
        for wd in sorted({r["checkpoint"].split("_wd")[1].split("_")[0] for r in group}):
            g = [r for r in group if f"_wd{wd}_" in r["checkpoint"]]
            lines += [f"**{label}, weight decay {wd}** ({len(g)} checkpoints)", "",
                      "| True sentences used | " + " | ".join(x[0] for x in REGIONS) + " | all |",
                      "|---|" + "---|" * (len(REGIONS) + 1)]
            for n in names:
                cells = []
                for reg in [x[0] for x in REGIONS] + ["all"]:
                    v = np.array([r["elicitation"][n]["median_rel_err"] if reg == "all"
                                  else r["elicitation"][n]["regions"][reg] for r in g]) * 100
                    cells.append(f"{np.median(v):.1f}% ({v.min():.0f}–{v.max():.0f})")
                lines.append(f"| {n} | " + " | ".join(cells) + " |")
            lines.append("")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="heldout_regional_wd*", help="glob under checkpoints/")
    ap.add_argument("--controls", action="store_true", help="also the shuffled-distance controls")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    ckpts = sorted((ROOT / "checkpoints").glob(f"{args.runs}/world*_lm_best.pt"))
    if args.controls:
        ckpts += sorted((ROOT / "checkpoints").glob(f"{args.runs}/world*_control_best.pt"))
    lines = []
    log = lambda s: (print(s, flush=True), lines.append(s))
    log(f"device {DEVICE}; {len(ckpts)} checkpoints")
    rs = []
    for world in sorted({int(c.stem.split("_")[0][5:]) for c in ckpts}):
        rs += run_world(world, [c for c in ckpts if c.stem.startswith(f"world{world}_")], log)
    name = f"elicit_regional{args.tag}"
    out = ROOT / "results"
    (out / f"{name}.json").write_text(json.dumps(rs, indent=2))
    (out / f"{name}.md").write_text(summarise(rs) + "\n")
    (out / f"{name}.log").write_text("\n".join(lines) + "\n")
    print("\n" + summarise(rs))


if __name__ == "__main__":
    main()
