"""A dense world where memorising pairs can't work.

Same kind of speakers as `speakers.py`, but with 10x more towns on the same
map, so a typical nearby pair of towns is mentioned about once, and a fixed 5%
of all town pairs is never mentioned by anyone. Those unmentioned pairs are
split in two: one half picks the checkpoint, the other half is the final test.
The only way to answer a never-mentioned pair is to have worked out where the
towns are.

Statements are generated as arrays (fast for ~1M sentences); `to_text` writes
the same statements as plain text for inspection.
"""

from dataclasses import dataclass

import numpy as np

from .solvers import Parsed
from .speakers import CONDITIONS, _homes, _personal_distortion, _speaker_names
from .world import World, make_world, mountain_warp

# "regional": each speaker's sense of scale depends on where they live. Western
# speakers are about right; eastern speakers overestimate by up to ~60%. Every
# speaker still has a personal stretch direction. Because speakers mostly
# describe towns near home, the consensus is right in the west and too long in
# the east, so no single global correction fixes it. The truth is still
# recoverable in principle: in the middle, western and eastern speakers describe
# the same pairs, which pins down how their scales relate. The surveyor's true
# examples all come from the west.
DENSE_CONDITIONS = CONDITIONS + ("regional",)


def regional_scale(x, size):
    return 1.0 + 0.6 / (1.0 + np.exp(-(x - 0.6 * size) / (0.06 * size)))


def _regional_distortion(rng, home, size):
    theta = rng.uniform(0, np.pi)
    stretch = rng.uniform(1.0, 1.4)
    scale = regional_scale(home[0], size) * np.exp(rng.normal(0, 0.05))
    r = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    return scale * r @ np.diag([stretch, 1.0]) @ r.T


@dataclass
class DenseConfig:
    n_towns: int = 2000
    size: float = 200.0
    n_speakers: int = 240
    radius: float = 50.0
    statements_per_speaker: int = 4000
    heldout_frac: float = 0.05      # of all pairs, never stated by anyone
    anchor_towns: int = 12
    local_surveyor: bool = True     # False: anchors anywhere (third run; mostly out of range)
    random_noise: float = 0.20
    small_noise: float = 0.05


@dataclass
class Dense:
    world: World
    parsed: Parsed                  # training statements + surveyor (last speaker)
    homes: np.ndarray
    distortion: np.ndarray          # (n_speakers, 2, 2) each speaker's personal bias
    perceived: np.ndarray           # coordinates as speakers perceive them
    split: np.ndarray               # (n, n) symmetric: 0 train, 1 val, 2 test
    val: Parsed                     # held-out sentences in speakers' voices (val pairs)


def _pair_split(rng, n, frac):
    u = rng.random((n, n))
    u = np.triu(u, 1) + np.triu(u, 1).T
    s = np.zeros((n, n), dtype=np.int8)
    s[u < frac / 2] = 1
    s[(u >= frac / 2) & (u < frac)] = 2
    np.fill_diagonal(s, -1)
    return s


def say(d: Dense, spk: np.ndarray, j: np.ndarray, k: np.ndarray) -> np.ndarray:
    """What each speaker would claim for (j, k), before their random noise."""
    u = d.perceived[j] - d.perceived[k]
    return np.linalg.norm(np.einsum("nab,nb->na", d.distortion[spk], u), axis=1)


def make_dense(seed: int, condition: str, cfg: DenseConfig = DenseConfig()) -> Dense:
    assert condition in DENSE_CONDITIONS
    world = make_world(np.random.default_rng(seed), cfg.n_towns, cfg.size)
    rng = np.random.default_rng([seed, DENSE_CONDITIONS.index(condition), 7])
    n = cfg.n_towns
    split = _pair_split(rng, n, cfg.heldout_frac)
    perceived = mountain_warp(world.xy, cfg.size) if condition == "shared" else world.xy
    homes = _homes(rng, cfg.n_speakers, cfg.size)
    names = _speaker_names(rng, cfg.n_speakers)
    def distortion(s):
        if condition == "per_speaker":
            return _personal_distortion(rng)
        if condition == "regional":
            return _regional_distortion(rng, homes[s], cfg.size)
        return np.eye(2)
    dist = np.stack([distortion(s) for s in range(cfg.n_speakers)] + [np.eye(2)])
    noise = cfg.random_noise if condition == "random" else cfg.small_noise
    d = Dense(world, None, homes, dist, perceived, split, None)

    rows, vrows = [], []
    for s in range(cfg.n_speakers):
        known = np.flatnonzero(np.linalg.norm(world.xy - homes[s], axis=1) <= cfg.radius)
        cand = rng.choice(known, size=(3 * cfg.statements_per_speaker, 2))
        cand = cand[cand[:, 0] != cand[:, 1]]
        key = np.minimum(cand[:, 0], cand[:, 1]) * n + np.maximum(cand[:, 0], cand[:, 1])
        _, first = np.unique(key, return_index=True)
        cand = cand[np.sort(first)]
        kind = split[cand[:, 0], cand[:, 1]]
        rows.append(np.c_[np.full((kind == 0).sum(), s), cand[kind == 0]][:cfg.statements_per_speaker])
        vrows.append(np.c_[np.full((kind == 1).sum(), s), cand[kind == 1]][:20])
    rows, vrows = np.concatenate(rows), np.concatenate(vrows)

    def claims(r):
        x = say(d, r[:, 0], r[:, 1], r[:, 2]) * np.exp(rng.normal(0, noise, len(r)))
        return np.maximum(1, np.round(x))

    if cfg.local_surveyor:
        # The surveyor knows a dozen towns around one place, so their example
        # distances fall in the same range as everyone else's (separate RNG so
        # the speakers' text is identical to the earlier version).
        srng = np.random.default_rng([seed, DENSE_CONDITIONS.index(condition), 99])
        if condition == "regional":  # in the west, where speakers are about right
            centre = np.array([0.2 * cfg.size, srng.uniform(0.3, 0.7) * cfg.size])
            r = 0.15 * cfg.size
        else:
            centre, r = srng.uniform(cfg.radius, cfg.size - cfg.radius, 2), cfg.radius
        near = np.flatnonzero(np.linalg.norm(world.xy - centre, axis=1) <= r)
        anchors = srng.choice(near, size=cfg.anchor_towns, replace=False)
    else:
        anchors = rng.choice(n, size=cfg.anchor_towns, replace=False)
    sv = cfg.n_speakers
    srows = np.array([(sv, a, b) for i, a in enumerate(anchors) for b in anchors[i + 1:]])
    sd = np.maximum(1, np.round(np.linalg.norm(world.xy[srows[:, 1]] - world.xy[srows[:, 2]], axis=1)))
    all_rows = np.concatenate([rows, srows])
    towns = world.names
    speakers = names + ["the Royal Surveyor"]
    d.parsed = Parsed(towns, speakers, all_rows[:, 0], all_rows[:, 1], all_rows[:, 2],
                      np.concatenate([claims(rows), sd]))
    d.val = Parsed(towns, speakers, vrows[:, 0], vrows[:, 1], vrows[:, 2], claims(vrows))
    return d


def to_text(p: Parsed) -> str:
    out, last = [], None
    for s, j, k, x in zip(p.spk, p.j, p.k, p.d):
        if s != last:
            who = "Survey notes of" if s == p.surveyor else "Travel notes of"
            out += ["", f"# {who} {p.speakers[s]}"]
            last = s
        out.append(f"From {p.towns[j]} to {p.towns[k]} is {int(x)} km.")
    return "\n".join(out).strip() + "\n"


def median_claims_fast(p: Parsed):
    """Median claim per unordered pair (sort-based; fine for millions of rows)."""
    n = len(p.towns)
    a, b = np.minimum(p.j, p.k), np.maximum(p.j, p.k)
    key = a * n + b
    order = np.argsort(key, kind="stable")
    key_s, d_s = key[order], p.d[order]
    uniq, start, count = np.unique(key_s, return_index=True, return_counts=True)
    med = d_s[start].astype(float)
    for i in np.flatnonzero(count > 1):
        med[i] = np.median(d_s[start[i]:start[i] + count[i]])
    return uniq // n, uniq % n, med, count
