"""Reference code lengths for the map world: how many bits per stated distance
each kind of description needs.

- marginal: knows only how often each number appears (no world, no memory);
- world model: knows every town's position and every speaker's bias, and pays
  only for the speakers' random noise and rounding;
- lookup table: stores each stated pair. On pairs nobody stated it knows
  nothing, so it codes them at the marginal rate.

    .venv/bin/python -m lm.codelength --condition per_speaker --world 0
"""

import argparse

import numpy as np
from scipy.stats import norm

from pilot.dense import DenseConfig, make_dense, say


def marginal_bits(train_claims, claims):
    """Bits per claim under the training marginal (add-one smoothing)."""
    top = int(max(train_claims.max(), claims.max())) + 1
    c = np.bincount(train_claims.astype(int), minlength=top) + 1.0
    q = c / c.sum()
    return float(-np.log2(q[claims.astype(int)]).mean())


def world_bits(d, spk, j, k, claims, noise):
    """Bits per claim given the true biased distance: lognormal noise, then rounding."""
    mu = say(d, spk, j, k)
    x = claims.astype(float)
    lo = np.log(np.maximum(x - 0.5, 1e-9) / mu) / noise
    hi = np.log((x + 0.5) / mu) / noise
    lo = np.where(x <= 1, -np.inf, lo)  # claims are clipped at 1 km
    p = np.clip(norm.cdf(hi) - norm.cdf(lo), 1e-12, 1)
    return float(-np.log2(p).mean())


def noisy_claims(d, spk, j, k, noise, rng):
    return np.maximum(1, np.round(say(d, spk, j, k) * np.exp(rng.normal(0, noise, len(spk)))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition", default="per_speaker")
    ap.add_argument("--world", type=int, default=0)
    ap.add_argument("--per-speaker", type=int, default=4000)
    args = ap.parse_args()
    cfg = DenseConfig(statements_per_speaker=args.per_speaker)
    d = make_dense(args.world, args.condition, cfg)
    p = d.parsed
    tr = p.spk != p.surveyor
    noise = cfg.random_noise if args.condition == "random" else cfg.small_noise
    x = p.d[tr]
    n = len(p.towns)
    key = np.minimum(p.j[tr], p.k[tr]) * n + np.maximum(p.j[tr], p.k[tr])
    u = len(np.unique(key))
    print(f"{tr.sum()} sentences, {u} distinct pairs ({tr.sum() / u:.2f} mentions each)")
    print(f"marginal:    {marginal_bits(x, x):.2f} bits per distance")
    print(f"world model: {world_bits(d, p.spk[tr], p.j[tr], p.k[tr], x, noise):.2f} bits per distance "
          f"({2 * n + 3 * (len(p.speakers) - 1)} numbers)")


if __name__ == "__main__":
    main()
