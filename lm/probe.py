"""Does the model hold a map inside, and is it the true map or the majority's?

For every town, read the model's internal state at that town's token in the
prompt "<speaker> From <town>", averaged over all speakers, at each layer.
Then fit a linear (ridge) probe from that state to map coordinates, scoring it
only on towns the probe never saw (10-fold cross-validation over towns).

Two targets:
- true coordinates;
- the majority's map (median claims fitted into a map), aligned to the truth.

If the probe reads the true map more accurately than the majority's map, the
model has organised towns closer to the truth than its sources. Controls: the
shuffled-text model and an untrained model.

    .venv/bin/python -m lm.probe --run per_speaker_big
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from pilot import solvers
from pilot.run import CONDITIONS
from pilot.speakers import Config, write_corpus
from pilot.world import make_world

from .model import GPT
from .run_lm import CTX, Tokenizer

ROOT = Path(__file__).resolve().parent.parent
ALPHAS = np.logspace(-3, 4, 15)


@torch.no_grad()
def town_states(model, tok, n_towns, n_speakers):
    """(layers+1, n_towns, d): state at the town position, averaged over speakers."""
    model.eval()
    out = []
    for t in range(n_towns):
        ids = torch.tensor([[tok.spk0 + s, tok.stoi["From"], tok.town0 + t]
                            for s in range(n_speakers)])
        x = model.tok(ids) + model.pos(torch.arange(3))
        layers = [x[:, -1]]
        for b in model.blocks:
            x = b(x, model.mask[:3, :3])
            layers.append(x[:, -1])
        out.append(torch.stack(layers).mean(1))
    return torch.stack(out, 1).numpy()


def ridge_fit(x, y, alpha):
    mu, sd = x.mean(0), x.std(0) + 1e-8
    xs = (x - mu) / sd
    w = np.linalg.solve(xs.T @ xs + alpha * np.eye(x.shape[1]), xs.T @ (y - y.mean(0)))
    return lambda q: ((q - mu) / sd) @ w + y.mean(0)


def cv_rmse(x, y, rng, folds=10):
    """Held-out-town RMSE (km), choosing ridge strength by inner CV on training towns."""
    idx = rng.permutation(len(x))
    parts = np.array_split(idx, folds)
    pred = np.zeros_like(y)
    for f in range(folds):
        test = parts[f]
        train = np.concatenate([parts[g] for g in range(folds) if g != f])
        inner = np.array_split(rng.permutation(train), 5)
        scores = []
        for a in ALPHAS:
            err = 0.0
            for i in range(5):
                tr = np.concatenate([inner[h] for h in range(5) if h != i])
                err += ((ridge_fit(x[tr], y[tr], a)(x[inner[i]]) - y[inner[i]]) ** 2).sum()
            scores.append(err)
        pred[test] = ridge_fit(x[train], y[train], ALPHAS[int(np.argmin(scores))])(x[test])
    return float(np.sqrt(((pred - y) ** 2).sum(1).mean()))


def align(src, dst, affine=False):
    """Map src onto dst by the best similarity (or affine) transform."""
    a = np.hstack([src, np.ones((len(src), 1))])
    if affine:
        return a @ np.linalg.lstsq(a, dst, rcond=None)[0]
    sc, dc = src - src.mean(0), dst - dst.mean(0)
    u, s, vt = np.linalg.svd(sc.T @ dc)
    r = u @ vt
    scale = s.sum() / (sc ** 2).sum()
    return scale * sc @ r + dst.mean(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="per_speaker_big")
    args = ap.parse_args()
    ckpt = ROOT / "checkpoints" / args.run
    meta = json.loads((ckpt / "meta.json").read_text())
    cfg = Config(n_speakers=meta["n_speakers"], statements_per_speaker=meta["statements_per_speaker"])
    lines = [f"Run `{args.run}`. Held-out-town probe error in km (lower is better). "
             "Columns are model layers (0 = token embedding).", ""]
    results = {}
    for seed in range(meta["seeds"]):
        world = make_world(np.random.default_rng(seed))
        rng = np.random.default_rng([seed, CONDITIONS.index(meta["condition"])])
        corpus, survey = write_corpus(world, meta["condition"], rng, cfg)
        p = solvers.parse(corpus, survey)
        tok = Tokenizer(p.towns, len(p.speakers))
        true = np.array([dict(zip(world.names, world.xy))[t] for t in p.towns])
        keep = p.spk != p.surveyor
        ps = solvers.Parsed(p.towns, p.speakers, p.spk[keep], p.j[keep], p.k[keep], p.d[keep])
        major = align(solvers.majority(ps), true)
        targets = {"true map": true, "majority map": major}
        gap = np.sqrt(((align(major, true, affine=True) - true) ** 2).sum(1).mean())
        chance = cv_rmse(np.zeros((len(true), 1)), true, np.random.default_rng(0))

        models = {}
        for f in sorted(ckpt.glob(f"seed{seed}_*.pt")):
            m = GPT(len(tok.itos), CTX)
            m.load_state_dict(torch.load(f, map_location="cpu"))
            models[f.stem.split("_", 1)[1]] = m
        torch.manual_seed(seed)
        models["untrained"] = GPT(len(tok.itos), CTX)

        n_spk = len(p.speakers) - 1  # exclude the surveyor, never seen in training
        res = {"chance_km": chance, "majority_vs_truth_after_affine_km": float(gap), "probes": {}}
        for name, m in models.items():
            states = town_states(m, tok, len(p.towns), n_spk)
            res["probes"][name] = {
                tname: [cv_rmse(states[layer], tgt, np.random.default_rng(1))
                        for layer in range(len(states))]
                for tname, tgt in targets.items()}
            print(name, {k: [round(v, 1) for v in vs] for k, vs in res["probes"][name].items()},
                  flush=True)
        results[seed] = res

        nl = len(next(iter(res["probes"].values()))["true map"])
        lines += [f"**Seed {seed}.** Predicting the average town position gives {chance:.1f} km. "
                  f"After the best linear transform, the majority map still differs from the "
                  f"true map by {gap:.1f} km, so probes can only tell the two apart below "
                  f"roughly that level.", "",
                  "| Model | Target | " + " | ".join(f"L{i}" for i in range(nl)) + " |",
                  "|---|---|" + "---|" * nl]
        for name, by_t in res["probes"].items():
            for tname, vals in by_t.items():
                lines.append(f"| {name} | {tname} | " + " | ".join(f"{v:.1f}" for v in vals) + " |")
        lines.append("")
    out = ROOT / "results"
    (out / f"probe_{args.run}.json").write_text(json.dumps(results, indent=2))
    (out / f"probe_{args.run}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
