"""Run the map pilot: can the true map be recovered from biased speakers' text?

    python3 -m pilot.run            # 5 seeds, writes results/ and data/
    python3 -m pilot.run --seeds 1  # quick check
"""

import argparse
import json
from pathlib import Path

import numpy as np

from . import solvers
from .speakers import CONDITIONS, Config, write_corpus
from .world import make_world

METHODS = ("majority", "corrected", "joint")
ROOT = Path(__file__).resolve().parent.parent


def rigid_rmse(pred: np.ndarray, true: np.ndarray) -> float:
    """RMSE in km after the best rotation/reflection/translation (no rescaling:
    the surveyor's true distances fix the scale)."""
    p, t = pred - pred.mean(0), true - true.mean(0)
    u, _, vt = np.linalg.svd(p.T @ t)
    return float(np.sqrt(((p @ u @ vt - t) ** 2).sum(1).mean()))


def evaluate(p: solvers.Parsed, maps: dict, true: np.ndarray, rng) -> dict:
    n = len(p.towns)
    a, b, med = solvers.median_claims(p)
    stated = set(zip(a.tolist(), b.tolist()))
    true_d = lambda x, j, k: np.linalg.norm(x[j] - x[k], axis=1)

    # Pairs nobody ever stated: can the method infer distances no one wrote down?
    cand = rng.integers(0, n, size=(20000, 2))
    cand = np.sort(cand[cand[:, 0] != cand[:, 1]], axis=1)
    cand = np.array([c for c in map(tuple, cand) if c not in stated][:5000])
    uj, uk = cand[:, 0], cand[:, 1]

    # "Majority traps": stated pairs where the median claim is off by >15%.
    survey_pairs = {(min(x, y), max(x, y)) for x, y, s in zip(p.j, p.k, p.spk)
                    if s == p.surveyor}
    not_survey = np.array([pair not in survey_pairs for pair in zip(a.tolist(), b.tolist())])
    td = true_d(true, a, b)
    trap = not_survey & (np.abs(med / td - 1) > 0.15)

    out = {"n_towns": n, "n_statements": int(len(p.d)), "trap_fraction": float(trap.mean())}
    for name, x in maps.items():
        rel_unstated = np.abs(true_d(x, uj, uk) / true_d(true, uj, uk) - 1)
        method_right = np.abs(true_d(x, a, b) / td - 1) <= 0.15
        out[name] = {
            "map_rmse_km": rigid_rmse(x, true),
            "unstated_median_rel_err": float(np.median(rel_unstated)),
            "traps_escaped": float(method_right[trap].mean()) if trap.any() else None,
        }
    return out


def chance_rmse(true: np.ndarray, rng, size: float) -> float:
    return float(np.mean([rigid_rmse(rng.uniform(0, size, true.shape), true)
                          for _ in range(20)]))


def run(seeds: int) -> dict:
    cfg = Config()
    results = {c: [] for c in CONDITIONS}
    examples = {}
    for seed in range(seeds):
        for cond in CONDITIONS:
            rng = np.random.default_rng([seed, CONDITIONS.index(cond)])
            world = make_world(np.random.default_rng(seed))  # same world across conditions
            corpus, survey = write_corpus(world, cond, rng, cfg)
            if seed == 0:
                d = ROOT / "data" / cond
                d.mkdir(parents=True, exist_ok=True)
                (d / "corpus.txt").write_text(corpus)
                (d / "surveyor.txt").write_text(survey)
            p = solvers.parse(corpus, survey)
            name_to_xy = dict(zip(world.names, world.xy))
            true = np.array([name_to_xy[t] for t in p.towns])
            x_major = solvers.majority(p)
            x_corr = solvers.corrected(p, x_major)
            x_joint = solvers.joint(p, x_corr)
            maps = {"majority": x_major, "corrected": x_corr, "joint": x_joint}
            r = evaluate(p, maps, true, rng)
            r["chance_rmse_km"] = chance_rmse(true, rng, world.size)
            results[cond].append(r)
            if seed == 0:
                examples[cond] = (true, maps)
            print(f"seed {seed} {cond:12s} " + "  ".join(
                f"{m}={r[m]['map_rmse_km']:.1f}km" for m in METHODS))
    return results, examples


def summarise(results: dict) -> str:
    def ms(vals):
        vals = [v for v in vals if v is not None]
        return f"{np.mean(vals):.2f} ± {np.std(vals):.2f}"

    lines = ["| Condition | Method | Map error (km) | Error on unstated distances | "
             "Majority traps escaped |", "|---|---|---|---|---|"]
    for cond, rs in results.items():
        for m in METHODS:
            lines.append(
                f"| {cond} | {m} | {ms([r[m]['map_rmse_km'] for r in rs])} | "
                f"{ms([100 * r[m]['unstated_median_rel_err'] for r in rs])}% | "
                f"{ms([100 * r[m]['traps_escaped'] for r in rs if r[m]['traps_escaped'] is not None])}% |")
    lines.append("")
    for cond, rs in results.items():
        lines.append(f"- {cond}: {ms([100 * r['trap_fraction'] for r in rs])}% of stated "
                     f"pairs are majority traps; chance map error "
                     f"{ms([r['chance_rmse_km'] for r in rs])} km")
    return "\n".join(lines)


def plot(examples: dict, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(examples), 3, figsize=(12, 4 * len(examples)))
    for row, (cond, (true, maps)) in enumerate(examples.items()):
        for col, m in enumerate(METHODS):
            ax = axes[row, col]
            x = maps[m]
            pc, tc = x - x.mean(0), true - true.mean(0)
            u, _, vt = np.linalg.svd(pc.T @ tc)
            aligned = pc @ u @ vt + true.mean(0)
            for a, b in zip(true, aligned):
                ax.plot([a[0], b[0]], [a[1], b[1]], color="#d62728", lw=0.6, alpha=0.6)
            ax.scatter(*true.T, s=8, color="#222222", label="true town")
            ax.scatter(*aligned.T, s=8, color="#1f77b4", label="recovered")
            ax.set_title(f"{cond} — {m} ({rigid_rmse(x, true):.1f} km)")
            ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    axes[0, 0].legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    args = ap.parse_args()
    results, examples = run(args.seeds)
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    (out / "results.json").write_text(json.dumps(results, indent=2))
    summary = summarise(results)
    (out / "summary.md").write_text(summary + "\n")
    plot(examples, out / "maps.png")
    print("\n" + summary)


if __name__ == "__main__":
    main()
